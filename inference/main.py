import os
import io
import base64
import tempfile
from contextlib import asynccontextmanager
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — must be set before pyplot import
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
from torchvision import transforms

from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware



# ─────────────────────────────────────────────
# CONFIGURATION  (unchanged from original)
# ─────────────────────────────────────────────

SEG_CLASSES = {
    0: {'name': 'Background',       'color': (0,   0,   0)},
    1: {'name': 'Bareland',         'color': (128, 0,   0)},
    2: {'name': 'Rangeland',        'color': (0,   255, 36)},
    3: {'name': 'Developed space',  'color': (148, 148, 148)},
    4: {'name': 'Road',             'color': (255, 255, 255)},
    5: {'name': 'Tree',             'color': (34,  97,  38)},
    6: {'name': 'Water',            'color': (0,   69,  255)},
    7: {'name': 'Agriculture land', 'color': (167, 181, 73)},
    8: {'name': 'Building',         'color': (222, 31,  7)},
}

CONTEXT_RULES = {
    'Small Car':       ['Road', 'Developed space', 'Bareland', 'Parking Lot'],
    'Bus':             ['Road', 'Developed space'],
    'Truck':           ['Road', 'Developed space', 'Agriculture land'],
    'Maritime Vessel': ['Water'],
    'Boat':            ['Water'],
    'Building':        ['Building', 'Developed space', 'Bareland', 'Agriculture land'],
}

seg_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

COLOR_MAP = {
    'Swimming Pool':                  (255, 0,   255),
    'Pool/Pond':                      (255, 128, 0),
    'Water Body':                     (0,   128, 255),
    'Probable Water':                 (100, 180, 255),
    'Low-Confidence Water':           (180, 180, 255),
    'Irrigation Reservoir':           (0,   200, 150),
    'Uncertain Water':                (200, 150, 100),
    'Parking Lot':                    (255, 220, 0),
    'Industrial Zone':                (180, 60,  60),
    'HIGH Flood Risk':                (0,   0,   220),
    'MODERATE Flood Risk':            (0,   100, 200),
    'LOW Flood Risk':                 (0,   160, 220),
    'Vegetation-Encroached Building': (0,   200, 80),
    '__yolo__':                       (0,   255, 0),
}

# ─────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────

DEVICE    = os.getenv("DEVICE", "cpu")
YOLO_PATH = os.getenv("YOLO_MODEL_PATH", "satellite_object_detection_ver2.pt")
SEG_PATH  = os.getenv("SEG_MODEL_PATH",  "openearth_final.pth")


class SegmentationModelWrapper:
    def __init__(self, model_path, num_classes=9, device="cpu"):
        self.model_path  = model_path
        self.num_classes = num_classes
        self.device      = device
        self.model_type  = self._detect_model_type()
        self.model       = None
        self._load_model()

    def _detect_model_type(self):
        ext = os.path.splitext(self.model_path)[1].lower()
        if ext in (".h5", ".keras"): return "keras"
        if ext in (".pth", ".pt"):   return "pytorch"
        raise ValueError(f"Unsupported model format: {ext}")

    def _load_model(self):
        if self.model_type == "keras":   self._load_keras()
        elif self.model_type == "pytorch": self._load_pytorch()

    def _load_keras(self):
        try:
            import tensorflow as tf
            from tensorflow import keras
            self.model = keras.models.load_model(self.model_path, compile=False)
        except ImportError:
            raise RuntimeError("Install TensorFlow: pip install tensorflow")

    def _load_pytorch(self):
        try:
            import segmentation_models_pytorch as smp
            ckpt = torch.load(self.model_path, map_location=self.device)
            state_dict = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt
            self.model = smp.UnetPlusPlus(
                encoder_name="efficientnet-b2", encoder_weights=None,
                in_channels=3, classes=self.num_classes, activation=None,
                decoder_channels=(256, 128, 64, 32, 16),
            )
            self.model.load_state_dict(state_dict)
            self.model.to(self.device).eval()
        except ImportError:
            raise RuntimeError("Install smp: pip install segmentation-models-pytorch")

    def predict(self, image_pil):
        if self.model_type == "keras":   return self._predict_keras(image_pil)
        if self.model_type == "pytorch": return self._predict_pytorch(image_pil)

    def _predict_keras(self, image_pil):
        img = np.array(image_pil).astype(np.float32) / 255.0
        img = (img - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        pred = self.model.predict(np.expand_dims(img, 0), verbose=0)
        return np.argmax(pred[0], axis=-1).astype(np.uint8)

    def _predict_pytorch(self, image_pil):
        w, h = image_pil.size
        t = seg_transform(image_pil).unsqueeze(0).to(self.device)
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32
        if pad_h or pad_w:
            t = F.pad(t, (0, pad_w, 0, pad_h), mode="reflect")
        with torch.no_grad():
            out = self.model(t)[..., :h, :w]
        return out[0].argmax(0).cpu().numpy().astype(np.uint8)


# Shared model handles (populated at startup)
_models: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models once at startup; release on shutdown."""
    print(f"Loading models on device={DEVICE} …")
    _models["sahi"] = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=YOLO_PATH,
        confidence_threshold=0.35, device=DEVICE,
    )
    _models["seg"] = SegmentationModelWrapper(SEG_PATH, num_classes=9, device=DEVICE)
    print("✅ Models ready.")
    yield
    _models.clear()


app = FastAPI(
    title="Hybrid Satellite Inference API",
    description="YOLO + Segmentation inference for satellite imagery.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# ─────────────────────────────────────────────
# GEOMETRY & CONTEXT HELPERS  (unchanged)
# ─────────────────────────────────────────────

def get_terrain_stats(mask_np, box):
    x1,y1,x2,y2 = map(int, box)
    h,w = mask_np.shape
    patch = mask_np[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
    if patch.size == 0: return {}
    u,c = np.unique(patch, return_counts=True)
    return {SEG_CLASSES.get(k,{'name':'Unknown'})['name']: v/patch.size for k,v in zip(u,c)}

def get_surrounding_context(mask_np, box, expansion_pixels=20):
    x1,y1,x2,y2 = map(int, box)
    h,w = mask_np.shape
    xe1,ye1 = max(0,x1-expansion_pixels), max(0,y1-expansion_pixels)
    xe2,ye2 = min(w,x2+expansion_pixels), min(h,y2+expansion_pixels)
    exp = mask_np[ye1:ye2, xe1:xe2]
    m = np.ones_like(exp, dtype=bool)
    m[y1-ye1:y1-ye1+(y2-y1), x1-xe1:x1-xe1+(x2-x1)] = False
    sur = exp[m]
    if sur.size == 0: return {}
    u,c = np.unique(sur, return_counts=True)
    return {SEG_CLASSES.get(k,{'name':'Unknown'})['name']: v/sur.size for k,v in zip(u,c)}

def box_iou(b1, b2):
    xi1,yi1 = max(b1[0],b2[0]), max(b1[1],b2[1])
    xi2,yi2 = min(b1[2],b2[2]), min(b1[3],b2[3])
    inter = max(0,xi2-xi1)*max(0,yi2-yi1)
    u = (b1[2]-b1[0])*(b1[3]-b1[1]) + (b2[2]-b2[0])*(b2[3]-b2[1]) - inter
    return inter/u if u else 0

def propose_missing_objects(mask_np, existing_boxes, target_class_id, min_area=500, max_area=None):
    cls_mask = (mask_np == target_class_id).astype(np.uint8) * 255
    n,labels,stats,_ = cv2.connectedComponentsWithStats(cls_mask, connectivity=8)
    proposals = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area or (max_area and area > max_area): continue
        x,y,bw,bh = (stats[i,cv2.CC_STAT_LEFT], stats[i,cv2.CC_STAT_TOP],
                     stats[i,cv2.CC_STAT_WIDTH], stats[i,cv2.CC_STAT_HEIGHT])
        pb = [x, y, x+bw, y+bh]
        if any(box_iou(pb, eb) > 0.1 for eb in existing_boxes): continue
        proposals.append({'bbox': pb, 'class': SEG_CLASSES[target_class_id]['name'],
                          'confidence': 0.99, 'source': 'Seg-Proposed', 'area': area})
    return proposals

# ─────────────────────────────────────────────
# WATER FEATURE HELPERS  (unchanged)
# ─────────────────────────────────────────────

def get_shape_regularity(mask_np, box, class_id=6):
    x1,y1,x2,y2 = map(int, box); h,w = mask_np.shape
    patch = (mask_np[max(0,y1):min(h,y2), max(0,x1):min(w,x2)] == class_id).astype(np.uint8)*255
    if patch.size == 0 or patch.sum() == 0: return 0.0
    cnts,_ = cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return 0.0
    c = max(cnts, key=cv2.contourArea); ca = cv2.contourArea(c)
    if ca == 0: return 0.0
    ha = cv2.contourArea(cv2.convexHull(c))
    if ha == 0: return 0.0
    br = cv2.boundingRect(c)
    extent = ca / (br[2]*br[3]) if br[2]*br[3] > 0 else 0
    return (ca/ha + extent) / 2.0

def get_water_pixel_density(mask_np, box, class_id=6):
    x1,y1,x2,y2 = map(int, box); h,w = mask_np.shape
    patch = mask_np[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
    return float(np.sum(patch == class_id)) / patch.size if patch.size else 0.0

def get_road_contamination(mask_np, box, road_class_id=4, expansion_pixels=15):
    x1,y1,x2,y2 = map(int, box); h,w = mask_np.shape
    region = mask_np[max(0,y1-expansion_pixels):min(h,y2+expansion_pixels),
                     max(0,x1-expansion_pixels):min(w,x2+expansion_pixels)]
    return float(np.sum(region == road_class_id)) / region.size if region.size else 0.0

def get_elongation(mask_np, box, class_id=6):
    x1,y1,x2,y2 = map(int, box); h,w = mask_np.shape
    patch = (mask_np[max(0,y1):min(h,y2), max(0,x1):min(w,x2)] == class_id).astype(np.uint8)*255
    if patch.size == 0 or patch.sum() == 0: return 1.0
    cnts,_ = cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return 1.0
    _,(cw,ch),_ = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
    return max(cw,ch)/min(cw,ch) if min(cw,ch) > 0 else 1.0

def get_spectral_water_score(image_np_rgb, box):
    x1,y1,x2,y2 = map(int, box); h,w = image_np_rgb.shape[:2]
    patch = image_np_rgb[max(0,y1):min(h,y2), max(0,x1):min(w,x2)].astype(float)
    if patch.size == 0: return 0.0
    R,G,B = patch[:,:,0].mean(), patch[:,:,1].mean(), patch[:,:,2].mean()
    brightness = (R+G+B)/3.0
    br_ratio = B/(R+1e-6); darkness = 1.0-(brightness/255.0); bg_diff = (B-G)/255.0
    return float(np.clip((br_ratio-1.0)*0.3+darkness*0.5+bg_diff*0.2, 0, 1))

def get_texture_uniformity(image_np_rgb, box):
    x1,y1,x2,y2 = map(int, box); h,w = image_np_rgb.shape[:2]
    patch = image_np_rgb[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
    if patch.size == 0: return 0.0
    std = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(float).std()
    return float(np.clip(1.0-std/80.0, 0.0, 1.0))

def get_connectivity_to_confirmed_water(mask_np, box, dilation_steps=15):
    x1,y1,x2,y2 = map(int, box); h,w = mask_np.shape
    external_water = (mask_np == 6).astype(np.uint8)
    external_water[max(0,y1):min(h,y2), max(0,x1):min(w,x2)] = 0
    kernel = np.ones((dilation_steps*2+1, dilation_steps*2+1), np.uint8)
    dilated = cv2.dilate(external_water, kernel, iterations=1)
    return bool(dilated[max(0,y1):min(h,y2), max(0,x1):min(w,x2)].sum() > 0)

def get_edge_density(image_np_rgb, box):
    x1,y1,x2,y2 = map(int, box); h,w = image_np_rgb.shape[:2]
    patch = image_np_rgb[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
    if patch.size == 0: return 0.0
    edges = cv2.Canny(cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY), 50, 150)
    return float(edges.sum()/255) / edges.size

# ─────────────────────────────────────────────
# WATER CLASSIFICATION  (unchanged logic)
# ─────────────────────────────────────────────

def classify_water_infrastructure(mask_np, water_proposals):
    classified = []
    for proposal in water_proposals:
        box = proposal['bbox']; area = proposal['area']
        surrounding   = get_surrounding_context(mask_np, box, expansion_pixels=30)
        water_density = get_water_pixel_density(mask_np, box)
        regularity    = get_shape_regularity(mask_np, box)
        road_nearby   = get_road_contamination(mask_np, box)
        elongation    = get_elongation(mask_np, box)
        building_pct  = surrounding.get('Building', 0)
        developed_pct = surrounding.get('Developed space', 0)
        road_surround = surrounding.get('Road', 0)
        urban_context = building_pct + developed_pct
        combined_road = max(road_nearby, road_surround * 0.7)
        is_regular    = regularity >= 0.60; is_high_urban = urban_context >= 0.40
        is_soft_urban = urban_context >= 0.30; has_water = water_density >= 0.60
        is_road_like  = combined_road >= 0.12 and elongation >= 4.5
        road_penalty  = combined_road >= 0.12 or is_road_like
        if combined_road >= 0.25 and elongation >= 4.5:
            label, subtype, discard = 'Road (False Water)', 'Filtered', True
        elif area < 5000 and (is_high_urban or (is_soft_urban and is_regular)) and elongation < 3.0:
            label, subtype, discard = 'Swimming Pool', 'Water Infrastructure', False
        elif area < 10000 and is_soft_urban and is_regular and elongation < 3.0:
            label, subtype, discard = 'Pool/Pond', 'Water Infrastructure', False
        elif has_water and not road_penalty and elongation < 5.0:
            label, subtype, discard = 'Water Body', 'Natural Water', False
        elif has_water and road_penalty:
            label, subtype, discard = 'Uncertain Water', 'Road/Water Ambiguity', False
        else:
            label, subtype, discard = 'Ambiguous Water', 'Low Confidence', False
        proposal.update({'class': label, 'subtype': subtype, 'discard': discard,
                         'regularity': round(regularity,3), 'water_density': round(water_density,3),
                         'elongation': round(elongation,3), 'road_signal': round(combined_road,3),
                         'context_info': (f"Urban={urban_context*100:.1f}% | Road={combined_road*100:.1f}% | "
                                          f"Elongation={elongation:.1f} | Regularity={regularity:.2f} | "
                                          f"WaterDensity={water_density:.2f}")})
        classified.append(proposal)
    return classified

def reevaluate_ambiguous_water(mask_np, image_np_rgb, proposals):
    AMBIGUOUS = {'Ambiguous Water', 'Uncertain Water'}
    reevaluated = []
    for det in proposals:
        if det.get('class') not in AMBIGUOUS:
            reevaluated.append(det); continue
        box = det['bbox']
        spectral     = get_spectral_water_score(image_np_rgb, box)
        uniformity   = get_texture_uniformity(image_np_rgb, box)
        connected    = get_connectivity_to_confirmed_water(mask_np, box)
        edge_density = get_edge_density(image_np_rgb, box)
        water_density = det.get('water_density', get_water_pixel_density(mask_np, box))
        elongation    = det.get('elongation',    get_elongation(mask_np, box))
        road_signal   = det.get('road_signal',   get_road_contamination(mask_np, box))
        regularity    = det.get('regularity',    get_shape_regularity(mask_np, box))
        area          = det.get('area', 0)
        surrounding   = get_surrounding_context(mask_np, box, expansion_pixels=30)
        urban_ctx     = surrounding.get('Building',0)+surrounding.get('Developed space',0)
        tree_ctx      = surrounding.get('Tree', 0)
        agri_ctx      = surrounding.get('Agriculture land', 0)
        score = 0; reasons = []
        if spectral >= 0.60:   score+=2; reasons.append(f"Spectral={spectral:.2f}↑↑")
        elif spectral >= 0.40: score+=1; reasons.append(f"Spectral={spectral:.2f}↑")
        elif spectral <= 0.20: score-=2; reasons.append(f"Spectral={spectral:.2f}↓↓")
        elif spectral <= 0.30: score-=1; reasons.append(f"Spectral={spectral:.2f}↓")
        if uniformity >= 0.70:   score+=2
        elif uniformity >= 0.50: score+=1
        elif uniformity <= 0.25: score-=2
        elif uniformity <= 0.40: score-=1
        if connected: score+=2
        else:         score-=1
        if edge_density <= 0.04:  score+=1
        elif edge_density >= 0.15: score-=2
        if water_density >= 0.70:   score+=2
        elif water_density >= 0.45: score+=1
        elif water_density <= 0.20: score-=2
        if elongation >= 5.0:   score-=2
        elif elongation >= 3.5: score-=1
        if road_signal >= 0.25:  score-=2
        elif road_signal >= 0.12: score-=1
        if area < 5000 and urban_ctx >= 0.35 and regularity >= 0.55: score+=2
        if agri_ctx >= 0.30 or tree_ctx >= 0.30: score+=1
        if score >= 4:
            new_label = 'Water Body' if area >= 5000 else 'Pool/Pond'
            subtype   = 'Natural Water' if area >= 5000 else 'Water Infrastructure'
            discard   = False
        elif score >= 2:
            if area < 5000 and urban_ctx >= 0.25 and regularity >= 0.50:
                new_label = 'Swimming Pool'; subtype = 'Water Infrastructure'
            else:
                new_label = 'Probable Water'; subtype = 'Reevaluated – Moderate Confidence'
            discard = False
        elif score >= 0:
            new_label = 'Low-Confidence Water'; subtype = 'Reevaluated – Low Confidence'; discard = False
        else:
            new_label = 'Road (False Water)' if road_signal >= 0.20 else 'Non-Water False Positive'
            subtype   = 'Filtered'; discard = True
        updated = det.copy()
        updated.update({'class': new_label, 'subtype': subtype, 'discard': discard,
                        'reeval_score': score, 'spectral': round(spectral,3),
                        'uniformity': round(uniformity,3), 'connected': connected,
                        'edge_density': round(edge_density,3),
                        'context_info': f"REEVALUATED(score={score:+d}) | " + " | ".join(reasons)})
        reevaluated.append(updated)
    return reevaluated

# ─────────────────────────────────────────────
# SCENE-LEVEL INFERENCE  (unchanged logic)
# ─────────────────────────────────────────────

def infer_parking_lots(mask_np, yolo_detections, min_cars=3, cluster_radius=120, min_developed_pct=0.25):
    car_boxes = [d['bbox'] for d in yolo_detections if d['class'] == 'Small Car']
    if len(car_boxes) < min_cars: return []
    centers = np.array([[(b[0]+b[2])/2,(b[1]+b[3])/2] for b in car_boxes])
    used = [False]*len(car_boxes); parking_lots = []
    for i,c in enumerate(centers):
        if used[i]: continue
        dists = np.linalg.norm(centers-c, axis=1)
        cluster_idx = [j for j,d in enumerate(dists) if d < cluster_radius and not used[j]]
        if len(cluster_idx) < min_cars: continue
        for j in cluster_idx: used[j] = True
        cb = [car_boxes[j] for j in cluster_idx]
        x1,y1,x2,y2 = min(b[0] for b in cb),min(b[1] for b in cb),max(b[2] for b in cb),max(b[3] for b in cb)
        stats = get_terrain_stats(mask_np, [x1,y1,x2,y2])
        dev_pct = stats.get('Developed space',0)+stats.get('Road',0)+stats.get('Bareland',0)
        if dev_pct < min_developed_pct: continue
        parking_lots.append({'bbox':[x1,y1,x2,y2],'class':'Parking Lot','subtype':'Inferred – Vehicle Cluster',
                              'confidence':round(0.7+0.05*min(len(cluster_idx),6),2),'source':'Scene-Inferred',
                              'car_count':len(cluster_idx),'context_info':f"Cars={len(cluster_idx)} | Dev+Road={dev_pct*100:.1f}%",
                              'discard':False})
    return parking_lots

def infer_industrial_zones(mask_np, yolo_detections, min_trucks=2, cluster_radius=200, min_developed_pct=0.30):
    truck_boxes = [d['bbox'] for d in yolo_detections if d['class'] == 'Truck']
    if len(truck_boxes) < min_trucks: return []
    centers = np.array([[(b[0]+b[2])/2,(b[1]+b[3])/2] for b in truck_boxes])
    used=[False]*len(truck_boxes); zones=[]
    for i,c in enumerate(centers):
        if used[i]: continue
        dists=np.linalg.norm(centers-c,axis=1)
        cluster_idx=[j for j,d in enumerate(dists) if d < cluster_radius and not used[j]]
        if len(cluster_idx)<min_trucks: continue
        for j in cluster_idx: used[j]=True
        cb=[truck_boxes[j] for j in cluster_idx]
        x1,y1,x2,y2=min(b[0] for b in cb),min(b[1] for b in cb),max(b[2] for b in cb),max(b[3] for b in cb)
        stats=get_terrain_stats(mask_np,[x1,y1,x2,y2])
        dev_pct=stats.get('Developed space',0)+stats.get('Bareland',0); bldg_pct=stats.get('Building',0)
        if dev_pct+bldg_pct<min_developed_pct: continue
        zones.append({'bbox':[x1,y1,x2,y2],'class':'Industrial Zone','subtype':'Inferred – Truck Cluster',
                      'confidence':round(0.65+0.05*len(cluster_idx),2),'source':'Scene-Inferred',
                      'truck_count':len(cluster_idx),'context_info':f"Trucks={len(cluster_idx)} | Dev={dev_pct*100:.1f}%",
                      'discard':False})
    return zones

def infer_road_network_density(mask_np):
    from skimage.morphology import skeletonize
    road_mask = (mask_np == 4).astype(np.uint8)
    road_fraction = road_mask.sum() / mask_np.size
    skeleton = skeletonize(road_mask > 0).astype(np.uint8)
    kernel_large = np.ones((15,15), np.uint8)
    major_corridors = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, kernel_large)
    n_corridors,_,_,_ = cv2.connectedComponentsWithStats(major_corridors, connectivity=8)
    return {'road_coverage_pct':round(road_fraction*100,2),
            'est_road_length_px':int(skeleton.sum()),
            'major_corridor_count':max(0, n_corridors-1)}

def infer_urban_density_zones(mask_np, cell_size=256):
    h,w = mask_np.shape; building_mask = (mask_np==8).astype(np.float32); zones=[]
    for y in range(0,h,cell_size):
        for x in range(0,w,cell_size):
            cell = building_mask[y:min(h,y+cell_size), x:min(w,x+cell_size)]
            if cell.size == 0: continue
            density = cell.mean()
            if density>=0.30:   level='High Density Urban'
            elif density>=0.15: level='Medium Density Urban'
            elif density>=0.05: level='Low Density Urban'
            else: continue
            zones.append({'bbox':[x,y,min(w,x+cell_size),min(h,y+cell_size)],'class':level,
                          'subtype':'Urban Density Zone','confidence':round(density,3),
                          'source':'Scene-Inferred','context_info':f"BuildingDensity={density*100:.1f}%",'discard':False})
    return zones

def infer_flood_risk_areas(mask_np, water_detections):
    risk_areas=[]
    WATER_CLASSES={'Water Body','Pool/Pond','Probable Water','Low-Confidence Water','Maritime Vessel'}
    for det in water_detections:
        if det.get('discard') or det.get('class') not in WATER_CLASSES: continue
        surrounding = get_surrounding_context(mask_np, det['bbox'], expansion_pixels=50)
        road_pct=surrounding.get('Road',0); bldg_pct=surrounding.get('Building',0); dev_pct=surrounding.get('Developed space',0)
        risk_score=road_pct*0.4+bldg_pct*0.4+dev_pct*0.2
        if risk_score<0.15: continue
        risk_level='HIGH Flood Risk' if risk_score>=0.40 else 'MODERATE Flood Risk' if risk_score>=0.25 else 'LOW Flood Risk'
        risk_areas.append({'bbox':det['bbox'],'class':risk_level,'subtype':'Flood Risk Assessment',
                           'confidence':round(risk_score,3),'source':'Scene-Inferred',
                           'context_info':f"RiskScore={risk_score:.2f} | Road={road_pct*100:.1f}% | Bldg={bldg_pct*100:.1f}%",
                           'discard':False})
    return risk_areas

def infer_vegetation_encroachment(mask_np, building_detections):
    encroachments=[]
    for det in building_detections:
        if det.get('discard') or 'Building' not in det.get('class',''): continue
        surrounding = get_surrounding_context(mask_np, det['bbox'], expansion_pixels=25)
        veg_pct = surrounding.get('Tree',0)+surrounding.get('Rangeland',0)
        if veg_pct<0.35: continue
        encroachments.append({'bbox':det['bbox'],'class':'Vegetation-Encroached Building',
                              'subtype':'Structural Concern','confidence':round(veg_pct,3),
                              'source':'Scene-Inferred','context_info':f"Vegetation={veg_pct*100:.1f}%",'discard':False})
    return encroachments

def infer_agricultural_irrigation(mask_np, water_detections):
    irrigation=[]
    for det in water_detections:
        if det.get('discard') or det.get('class') not in {'Water Body','Probable Water','Pool/Pond'}: continue
        surrounding = get_surrounding_context(mask_np, det['bbox'], expansion_pixels=60)
        agri_pct = surrounding.get('Agriculture land',0)
        if agri_pct<0.40: continue
        irrigation.append({'bbox':det['bbox'],'class':'Irrigation Reservoir','subtype':'Agricultural Water',
                           'confidence':round(agri_pct,3),'source':'Scene-Inferred',
                           'context_info':f"AgriContext={agri_pct*100:.1f}%",'discard':False})
    return irrigation

# ─────────────────────────────────────────────
# SCENE SUMMARY  — returns dict instead of printing
# ─────────────────────────────────────────────

def build_scene_summary(mask_np, final_detections, road_stats):
    h,w = mask_np.shape
    total_px = h*w
    land_use = {SEG_CLASSES[cid]['name']: round(float(np.sum(mask_np==cid))/total_px*100,2)
                for cid in SEG_CLASSES if float(np.sum(mask_np==cid))/total_px > 0.001}
    active = [d for d in final_detections if not d.get('discard')]
    class_counts = dict(Counter(d['class'] for d in active))
    vehicles_on_road = sum(1 for d in active if d.get('class') in {'Small Car','Bus','Truck'}
                           and d.get('context') in {'Road','Developed space'})
    dominant = sorted(land_use.items(), key=lambda x: -x[1])[:3]
    WATER_CLASSES = {'Water Body','Pool/Pond','Swimming Pool','Probable Water','Irrigation Reservoir'}
    return {
        'image_size':         {'width': w, 'height': h},
        'land_use_pct':       land_use,
        'dominant_land_use':  [{'name':n,'pct':p} for n,p in dominant],
        'object_counts':      class_counts,
        'total_detections':   len(active),
        'vehicles_on_road':   vehicles_on_road,
        'road_network':       road_stats,
        'water_features':     sum(v for k,v in class_counts.items() if k in WATER_CLASSES),
        'flood_risk_areas':   sum(1 for d in active if 'Flood Risk' in d.get('class','')),
        'parking_lots':       class_counts.get('Parking Lot', 0),
        'industrial_zones':   class_counts.get('Industrial Zone', 0),
    }

# ─────────────────────────────────────────────
# VISUALIZATION  — returns PNG bytes
# ─────────────────────────────────────────────

def render_visualization(image_np_rgb, final_detections, seg_model_type):
    viz = cv2.cvtColor(image_np_rgb.copy(), cv2.COLOR_RGB2BGR)
    for det in final_detections:
        if det.get('discard'): continue
        x1,y1,x2,y2 = map(int, det['bbox'])
        cls = det.get('class',''); src = det.get('source','')
        color = COLOR_MAP.get(cls, COLOR_MAP['__yolo__'] if src=='YOLO' else (128,128,128))
        thickness = 2 if src != 'YOLO' else 1
        cv2.rectangle(viz, (x1,y1),(x2,y2), color, thickness)
        label_text = cls if src != 'YOLO' else f"{cls} ({det.get('confidence',0):.2f})"
        cv2.putText(viz, label_text, (x1, y1-5), 0, 0.45, color, 1)

    n_active = len([d for d in final_detections if not d.get('discard')])
    fig, ax = plt.subplots(figsize=(16,12))
    ax.imshow(cv2.cvtColor(viz, cv2.COLOR_BGR2RGB))
    ax.set_title(f"Hybrid Intelligence Results | Model: {seg_model_type.upper()} | Objects: {n_active}",
                 fontsize=13, fontweight='bold')
    legend_items = ([mpatches.Patch(color=np.array(c)/255, label=lbl)
                     for lbl,c in COLOR_MAP.items() if lbl != '__yolo__']
                    + [mpatches.Patch(color=np.array([0,255,0])/255, label='YOLO Detection')])
    ax.legend(handles=legend_items, loc='lower right', fontsize=7, framealpha=0.8, ncol=2)
    ax.axis('off')
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf.read()

def _render_seg_mask(mask_np: np.ndarray, image_np_rgb: np.ndarray, alpha: float = 0.45) -> bytes:
    """Original image blended with a semi-transparent segmentation colour overlay."""
    h, w = mask_np.shape
    colour = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id, meta in SEG_CLASSES.items():
        colour[mask_np == class_id] = meta['color']
    blended = cv2.addWeighted(image_np_rgb, 1 - alpha, colour, alpha, 0)
    buf = io.BytesIO()
    Image.fromarray(blended).save(buf, format='PNG')
    buf.seek(0)
    return buf.read()

# ─────────────────────────────────────────────
# CORE PIPELINE
# ─────────────────────────────────────────────

def run_inference(image_pil: Image.Image, sahi_model, seg_model_wrapper):
    image_np_rgb = np.array(image_pil)
    w_orig, h_orig = image_pil.size

    # A — Segmentation
    seg_mask_np = seg_model_wrapper.predict(image_pil)
    kernel = np.ones((5,5), np.uint8)
    seg_mask_np = cv2.morphologyEx(seg_mask_np, cv2.MORPH_CLOSE, kernel)

    # B — Object detection via SAHI (needs a temp file path)
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        image_pil.save(tmp.name, format="JPEG")
        tmp_path = tmp.name
    try:
        sahi_result = get_sliced_prediction(
            tmp_path, sahi_model,
            slice_height=640, slice_width=640,
            overlap_height_ratio=0.2, verbose=0)
    finally:
        os.unlink(tmp_path)

    # C — YOLO filtering
    final_detections = []; existing_boxes = []
    for obj in sahi_result.object_prediction_list:
        box = [obj.bbox.minx, obj.bbox.miny, obj.bbox.maxx, obj.bbox.maxy]
        cls_name = obj.category.name
        stats = get_terrain_stats(seg_mask_np, box)
        dominant = max(stats, key=stats.get) if stats else "Unknown"
        allowed = CONTEXT_RULES.get(cls_name)
        if allowed and dominant not in allowed and stats.get(dominant,0) > 0.6:
            if cls_name == 'Boat' and dominant == 'Road': continue
        existing_boxes.append(box)
        final_detections.append({'bbox':box,'class':cls_name,'context':dominant,
                                  'source':'YOLO','confidence':obj.score.value,'color':(0,255,0)})

    # D — Segmentation proposals
    final_detections.extend(propose_missing_objects(seg_mask_np, existing_boxes, 8, min_area=1000))
    missed_water = propose_missing_objects(seg_mask_np, existing_boxes, 6, min_area=200, max_area=50000)
    classified_water = reevaluate_ambiguous_water(
        seg_mask_np, image_np_rgb,
        classify_water_infrastructure(seg_mask_np, missed_water))
    final_detections.extend([w for w in classified_water if not w.get('discard', False)])

    # E — Scene-level inference
    final_detections.extend(infer_parking_lots(seg_mask_np, final_detections))
    final_detections.extend(infer_industrial_zones(seg_mask_np, final_detections))
    final_detections.extend(infer_flood_risk_areas(seg_mask_np, final_detections))
    final_detections.extend(infer_vegetation_encroachment(seg_mask_np, final_detections))
    final_detections.extend(infer_agricultural_irrigation(seg_mask_np, final_detections))
    road_stats = infer_road_network_density(seg_mask_np)
    _ = infer_urban_density_zones(seg_mask_np)  # computed but not drawn as boxes

    # F — Summary & visualization
    scene_summary = build_scene_summary(seg_mask_np, final_detections, road_stats)
    viz_bytes     = render_visualization(image_np_rgb, final_detections, seg_model_wrapper.model_type)

    return final_detections, scene_summary, viz_bytes, seg_mask_np, image_np_rgb

# ─────────────────────────────────────────────
# FASTAPI ENDPOINT
# ─────────────────────────────────────────────

def _serialise_detection(det: dict) -> dict:
    """Make a detection dict JSON-safe (convert numpy scalars, drop internal color tuples)."""
    out = {}
    for k, v in det.items():
        if k == 'color': continue  # internal CV2 color tuple — not useful in JSON
        if isinstance(v, (np.integer,)):   out[k] = int(v)
        elif isinstance(v, (np.floating,)): out[k] = float(v)
        elif isinstance(v, (np.bool_,)):    out[k] = bool(v)
        elif isinstance(v, list):
            out[k] = [int(x) if isinstance(x, np.integer) else
                      float(x) if isinstance(x, np.floating) else x for x in v]
        else:
            out[k] = v
    return out


@app.post("/infer", summary="Run hybrid inference on a satellite image")
async def infer(file: UploadFile = File(..., description="Satellite image (JPEG / PNG / TIFF)")):
    """
    Upload a satellite image and receive:
    - **report**: structured scene-level intelligence report
    - **detections**: per-object detection list
    - **image_b64**: annotated result image (PNG, base64-encoded)
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="File must be an image (image/*).")

    contents = await file.read()
    try:
        image_pil = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot decode image: {e}")

    try:
        detections, scene_summary, viz_bytes, seg_mask_np, image_np_rgb = run_inference(image_pil, _models["sahi"], _models["seg"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

    return JSONResponse({
        "report":       scene_summary,
        "detections":   [_serialise_detection(d) for d in detections if not d.get("discard")],
        "image_b64":    base64.b64encode(viz_bytes).decode("utf-8"),
        "seg_mask_b64": base64.b64encode(_render_seg_mask(seg_mask_np, image_np_rgb)).decode("utf-8"),
    })


@app.get("/health", summary="Health check")
async def health():
    return {"status": "ok", "models_loaded": bool(_models)}
