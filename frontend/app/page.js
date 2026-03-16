'use client'

import { useEffect, useRef, useState } from "react"
import { motion, AnimatePresence, animate } from "framer-motion"

// ─── Shared layout transition used everywhere ───────────────────────────────
const LAYOUT_TRANSITION = {
  type: "spring",
  stiffness: 180,
  damping: 26,
  mass: 1,
}

// ─── Segmentation mask legend ───────────────────────────────────────────────
const SEG_CLASSES = [
  { hex: '#800000', label: 'Bareland' },
  { hex: '#00FF24', label: 'Rangeland' },
  { hex: '#949494', label: 'Developed space' },
  { hex: '#FFFFFF', label: 'Road' },
  { hex: '#226126', label: 'Tree' },
  { hex: '#0045FF', label: 'Water' },
  { hex: '#4BB549', label: 'Agriculture' },
  { hex: '#DE1F07', label: 'Building' },
]

// ─── Hybrid-inference result legend ─────────────────────────────────────────
const RESULT_CLASSES = [
  { hex: '#FF00FF', label: 'Swimming Pool' },
  { hex: '#FF8000', label: 'Pool / Pond' },
  { hex: '#0080FF', label: 'Water Body' },
  { hex: '#64B4FF', label: 'Probable Water' },
  { hex: '#B4B4FF', label: 'Low-Confidence Water' },
  { hex: '#00C896', label: 'Irrigation Reservoir' },
  { hex: '#C89664', label: 'Uncertain Water' },
  { hex: '#FFDC00', label: 'Parking Lot' },
  { hex: '#B43C3C', label: 'Industrial Zone' },
  { hex: '#0000DC', label: 'HIGH Flood Risk' },
  { hex: '#0064C8', label: 'MODERATE Flood Risk' },
  { hex: '#00A0DC', label: 'LOW Flood Risk' },
  { hex: '#00C850', label: 'Vegetation-Encroached Building' },
  { hex: '#00FF00', label: 'Detected Object' },
]

export default function Home() {
  const [status, setStatus] = useState({ status: false, models: false });
  const [fileName, setFileName] = useState('')
  const [selectedFile, setSelectedFile] = useState(null)
  const [previewSrc, setPreviewSrc] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [report, setReport] = useState(null)
  const [segMaskSrc, setSegMaskSrc] = useState(null)
  const [activeTab, setActiveTab] = useState('original')
  const [hasResult, setHasResult] = useState(false)
  // 1 → slide left (original→mask),  -1 → slide right (mask→original)
  const slideDir = useRef(1)

  function switchTab(tab) {
    if (tab === activeTab) return
    slideDir.current = tab === 'mask' ? 1 : -1
    setActiveTab(tab)
  }

  function handleFileSelect(file) {
    if (!file) return;
    if (file.size > 10 * 1024 * 1024) {
      setError("File exceeds the 10MB limit. Please choose a smaller image.");
      return;
    }
    setSelectedFile(file);
    setFileName(file.name || '');
    setPreviewSrc(URL.createObjectURL(file));
    setSegMaskSrc(null);
    setActiveTab('original');
    setHasResult(false);
    setReport(null);
    setError('');
  }

  async function runInference() {
    if (!selectedFile) return;
    setLoading(true)
    setError('')
    try {
      const form = new FormData()
      form.append('file', selectedFile, selectedFile.name || 'upload')
      const res = await fetch('/api/infer', { method: 'POST', body: form })
      if (!res.ok) {
        const txt = await res.text().catch(() => '')
        throw new Error(`Server returned ${res.status}: ${txt}`)
      }
      const data = await res.json()
      if (data.image_b64) setPreviewSrc(`data:image/png;base64,${data.image_b64}`)
      if (data.seg_mask_b64) {
        setSegMaskSrc(`data:image/png;base64,${data.seg_mask_b64}`)
      }
      // Land on the inference result, coming from mask (dir = -1) if mask was active
      slideDir.current = -1
      setActiveTab('original')
      setHasResult(true)
      if (data.report) setReport(data.report)
    } catch (e) {
      setError(e?.message || String(e))
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    let mounted = true
    const getHealth = async () => {
      try {
        const res = await fetch('/api/health')
        if (!mounted) return
        if (!res.ok) { setStatus({ status: false, models: false }); return }
        const data = await res.json()
        if (!mounted) return
        setStatus({ status: data?.status === 'ok', models: data?.models_loaded === true })
      } catch (e) {
        if (mounted) setStatus({ status: false, models: false })
      }
    }
    getHealth()
    const interval = setInterval(getHealth, 60000)
    return () => { mounted = false; clearInterval(interval) }
  }, []);

  const dropRef = useRef(null);
  const handleDragOver = (e) => {
    e.preventDefault();
    if (!dropRef?.current) return;
    animate(dropRef.current, { borderColor: 'var(--color-purple-600)' })
  }
  const handleDragLeave = (e) => {
    e.preventDefault();
    if (!dropRef?.current) return;
    animate(dropRef.current, { borderColor: 'color-mix(in oklab, var(--color-white) 20%, transparent)' })
  }

  // ─── Stagger container: waits ~0.1 s so the panel finishes expanding first ─
  const containerVariants = {
    hidden: { opacity: 0 },
    show: {
      opacity: 1,
      transition: {
        // small delay lets the layout spring settle before items fly in
        delayChildren: 0.12,
        staggerChildren: 0.1,
      },
    },
    exit: {
      opacity: 0,
      transition: { duration: 0.15 },
    },
  };

  // ─── Directional slide variants for the image tab switcher ─────────────
  const tabSlideVariants = {
    enter: (dir) => ({ x: dir * 80, opacity: 0, filter: "blur(6px)" }),
    center: { x: 0, opacity: 1, filter: "blur(0px)" },
    exit: (dir) => ({ x: dir * -80, opacity: 0, filter: "blur(6px)" }),
  }
  const tabTransition = { type: "spring", stiffness: 300, damping: 28 }

  // ─── Each report section fades + slides up gently ───────────────────────
  const itemVariants = {
    hidden: { opacity: 0, y: 14, filter: "blur(3px)" },
    show: {
      opacity: 1,
      y: 0,
      filter: "blur(0px)",
      transition: { type: "spring", stiffness: 260, damping: 22 },
    },
    exit: { opacity: 0, y: 8, transition: { duration: 0.12 } },
  };

  return (
    <main className="min-h-screen flex flex-col overflow-x-hidden font-mono">
      <header className="flex justify-between items-center px-4 py-3 w-full border-b border-white/20">
        <span>
          <h1 className="text-xl md:text-2xl font-medium border-b-2 border-purple-600">Hybrid-Inference</h1>
        </span>
        <div className="flex items-center justify-around">
          <span
            className="rounded-full overflow-hidden flex items-center justify-center p-1 cursor-pointer hover:bg-white/10 transition-colors"
            onClick={() => window.open('https://github.com/Sandblaze05/hybrid-inference', '_blank')}
          >
            <img src="/github.svg" alt="github icon" className="h-8 w-8 md:h-9 md:w-9 rounded-full" />
          </span>
        </div>
      </header>

      <section className="flex-1 py-6 md:py-8 min-h-screen text-white" style={{ background: 'var(--background)' }}>
        <div className="w-full max-w-7xl mx-auto px-4 md:px-8 flex flex-col md:flex-row gap-6 items-start justify-between">

          {/* ── Right: Preview & Dropzone ── */}
          <div className="w-full md:flex-2 flex flex-col gap-0 order-1 md:order-2">

            {/* ── Tab bar – slides in when seg mask is ready ── */}
            <AnimatePresence>
              {segMaskSrc && (
                <motion.div
                  key="tab-bar"
                  initial={{ opacity: 0, y: -8 }}
                  animate={{ opacity: 1, y: 0, transition: { type: "spring", stiffness: 300, damping: 26 } }}
                  exit={{ opacity: 0, y: -8, transition: { duration: 0.15 } }}
                  className="flex items-center self-start mb-2 bg-white/5 border border-white/10 rounded-lg p-1 gap-1"
                  // prevent tab clicks from bubbling to the dropzone onClick
                  onClick={(e) => e.stopPropagation()}
                >
                  {(["original", "mask"]).map((tab) => (
                    <button
                      key={tab}
                      onClick={() => switchTab(tab)}
                      className="relative px-4 py-1.5 text-xs uppercase tracking-widest font-medium transition-colors rounded-md"
                      style={{ color: activeTab === tab ? '#fff' : 'rgba(255,255,255,0.4)' }}
                    >
                      {/* sliding pill background */}
                      {activeTab === tab && (
                        <motion.span
                          layoutId="tab-pill"
                          transition={LAYOUT_TRANSITION}
                          className="absolute inset-0 rounded-md bg-purple-600/50 border border-purple-500/60"
                        />
                      )}
                      <span className="relative z-10">
                        {tab === 'original' ? 'Result' : 'Seg Mask'}
                      </span>
                    </button>
                  ))}
                </motion.div>
              )}
            </AnimatePresence>

            {/* ── Dropzone ── */}
            <div
              id="dropzone"
              ref={dropRef}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={(e) => { handleDragLeave(e); const f = e.dataTransfer.files?.[0]; if (f) handleFileSelect(f); }}
              // Only trigger file picker when viewing original (or no image yet)
              onClick={() => activeTab === 'original' && document.getElementById('file-input')?.click()}
              className={`p-3 min-h-87.5 md:min-h-150 w-full border-dashed border-2 rounded-md shadow-md transition-colors flex flex-col items-center justify-center relative overflow-hidden border-white/20 ${previewSrc ? 'bg-black/20' : 'bg-black hover:bg-gray-800/20'} ${activeTab === 'original' ? 'cursor-pointer' : 'cursor-default'}`}
            >
              <input id="file-input" type="file" accept="image/*" className="hidden" onChange={(e) => e.target.files && handleFileSelect(e.target.files[0])} />

              <AnimatePresence mode="wait" custom={slideDir.current}>
                {!previewSrc ? (
                  <motion.div
                    key="placeholder"
                    custom={slideDir.current}
                    variants={tabSlideVariants}
                    initial="enter"
                    animate="center"
                    exit="exit"
                    transition={tabTransition}
                    className="flex flex-col items-center justify-center h-full text-gray-400 z-10 text-center px-4"
                  >
                    <svg className="w-10 h-10 md:w-12 md:h-12 mb-3 text-gray-500" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12" /></svg>
                    <p className="m-0 text-base md:text-lg font-semibold text-white">Tap or drop an image here</p>
                    <p className="mt-1 text-xs md:text-sm">PNG, JPG up to 10MB</p>
                  </motion.div>
                ) : activeTab === 'original' ? (
                  <motion.img
                    key="tab-original"
                    custom={slideDir.current}
                    variants={tabSlideVariants}
                    initial="enter"
                    animate="center"
                    exit="exit"
                    transition={tabTransition}
                    src={previewSrc}
                    alt="original"
                    className="w-full h-auto max-h-[60vh] md:max-h-[85vh] object-contain rounded-md block z-10"
                  />
                ) : (
                  <motion.img
                    key="tab-mask"
                    custom={slideDir.current}
                    variants={tabSlideVariants}
                    initial="enter"
                    animate="center"
                    exit="exit"
                    transition={tabTransition}
                    src={segMaskSrc}
                    alt="segmentation mask"
                    className="w-full h-auto max-h-[60vh] md:max-h-[85vh] object-contain rounded-md block z-10"
                  />
                )}
              </AnimatePresence>

              {/* Replace hint */}
              {previewSrc && activeTab === 'original' && (
                <div className="absolute inset-0 bg-black/60 opacity-0 md:hover:opacity-100 flex items-center justify-center transition-opacity duration-300 z-20">
                  <p className="text-white font-medium bg-black/80 border border-white/20 px-4 md:px-6 py-2 md:py-3 rounded-md uppercase tracking-widest text-xs md:text-sm">Click/Drop new image</p>
                </div>
              )}
            </div>

            {/* ── Result Legend ── */}
            <AnimatePresence>
              {activeTab === 'original' && hasResult && (
                <motion.div
                  key="result-legend"
                  initial={{ opacity: 0, height: 0 }}
                  animate={{
                    opacity: 1,
                    height: 'auto',
                    transition: { height: LAYOUT_TRANSITION, opacity: { duration: 0.2, delay: 0.05 } },
                  }}
                  exit={{
                    opacity: 0,
                    height: 0,
                    transition: { height: { ...LAYOUT_TRANSITION, duration: 0.25 }, opacity: { duration: 0.12 } },
                  }}
                  style={{ overflow: 'hidden' }}
                  className="mt-2"
                >
                  <div className="border border-white/10 rounded-md bg-black/30 px-4 py-3">
                    <p className="text-[10px] uppercase tracking-widest text-purple-400 mb-2.5">Class Legend</p>
                    <div className="grid grid-cols-2 sm:grid-cols-2 gap-x-6 gap-y-2">
                      {RESULT_CLASSES.map(({ hex, label }, i) => (
                        <motion.div
                          key={label}
                          initial={{ opacity: 0, x: -6 }}
                          animate={{ opacity: 1, x: 0 }}
                          transition={{ type: 'spring', stiffness: 280, damping: 24, delay: 0.1 + i * 0.03 }}
                          className="flex items-center gap-2 min-w-0"
                        >
                          <span
                            className="shrink-0 w-3 h-3 rounded-sm border border-white/15"
                            style={{ backgroundColor: hex }}
                          />
                          <span className="text-[11px] text-gray-300 truncate">{label}</span>
                        </motion.div>
                      ))}
                    </div>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>

            {/* ── Seg Mask Legend ── */}
            <AnimatePresence>
              {activeTab === 'mask' && segMaskSrc && (
                <motion.div
                  key="legend"
                  initial={{ opacity: 0, height: 0 }}
                  animate={{
                    opacity: 1,
                    height: 'auto',
                    transition: { height: LAYOUT_TRANSITION, opacity: { duration: 0.2, delay: 0.05 } },
                  }}
                  exit={{
                    opacity: 0,
                    height: 0,
                    transition: { height: { ...LAYOUT_TRANSITION, duration: 0.25 }, opacity: { duration: 0.12 } },
                  }}
                  style={{ overflow: 'hidden' }}
                  className="mt-2"
                >
                  <div className="border border-white/10 rounded-md bg-black/30 px-4 py-3">
                    <p className="text-[10px] uppercase tracking-widest text-purple-400 mb-2.5">Class Legend</p>
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-x-4 gap-y-2">
                      {SEG_CLASSES.map(({ hex, label }, i) => (
                        <motion.div
                          key={label}
                          initial={{ opacity: 0, x: -6 }}
                          animate={{ opacity: 1, x: 0 }}
                          transition={{ type: 'spring', stiffness: 280, damping: 24, delay: 0.1 + i * 0.04 }}
                          className="flex items-center gap-2 min-w-0"
                        >
                          <span
                            className="shrink-0 w-3 h-3 rounded-sm border border-white/15"
                            style={{ backgroundColor: hex }}
                          />
                          <span className="text-[11px] text-gray-300 truncate">{label}</span>
                        </motion.div>
                      ))}
                    </div>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          {/* ── Left: Controls & Generated Report ── */}
          <motion.div
            layout
            transition={LAYOUT_TRANSITION}
            className="w-full md:flex-1 border border-white/20 flex flex-col bg-black/20 rounded-md overflow-hidden order-2 md:order-1"
          >
            <motion.div
              layout="position"
              transition={LAYOUT_TRANSITION}
              className="w-full px-4 py-3 border-b border-white/20 flex justify-between items-center bg-black/40"
            >
              <h2 className="text-lg md:text-xl">Generate Report</h2>
              <div className="flex items-center gap-2">
                <div className={`w-2 h-2 rounded-full ${status.status ? 'bg-green-500' : 'bg-red-500'}`}></div>
                <span className="text-xs text-gray-400">API {status.status ? 'Online' : 'Offline'}</span>
              </div>
            </motion.div>

            <motion.div
              layout="position"
              transition={LAYOUT_TRANSITION}
              className="p-4 flex flex-col gap-4"
            >
              {/* Controls */}
              <div className="flex flex-col gap-3">
                <div className="text-xs md:text-sm text-gray-400 bg-white/5 p-3 rounded border border-white/10 break-all">
                  {fileName ? (
                    <p><span className="text-white font-semibold">Ready:</span> {fileName}</p>
                  ) : (
                    <p>No file selected.</p>
                  )}
                </div>

                <button
                  onClick={runInference}
                  disabled={!selectedFile || loading}
                  className="w-full py-3 md:py-2.5 rounded border border-purple-600 bg-purple-600/20 hover:bg-purple-600/40 text-purple-100 font-medium disabled:opacity-50 disabled:cursor-not-allowed transition-colors uppercase tracking-wider text-sm"
                >
                  {loading ? 'Processing...' : 'Run Inference'}
                </button>

                <AnimatePresence>
                  {error && (
                    <motion.div
                      initial={{ opacity: 0, height: 0 }}
                      animate={{ opacity: 1, height: 'auto' }}
                      exit={{ opacity: 0, height: 0 }}
                      className="text-red-400 text-xs mt-1"
                    >
                      {error}
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>

              {/* ── Report Display ── */}
              <AnimatePresence>
                {report && (
                  <motion.div
                    key="report-shell"
                    initial={{ opacity: 0, height: 0 }}
                    animate={{
                      opacity: 1,
                      height: "auto",
                      transition: {
                        height: LAYOUT_TRANSITION,
                        opacity: { duration: 0.2, delay: 0.05 },
                      },
                    }}
                    exit={{
                      opacity: 0,
                      height: 0,
                      transition: {
                        height: { ...LAYOUT_TRANSITION, duration: 0.3 },
                        opacity: { duration: 0.15 },
                      },
                    }}
                    style={{ overflow: "hidden" }}
                  >
                    {/* Inner stagger wrapper – starts after shell finishes opening */}
                    <motion.div
                      variants={containerVariants}
                      initial="hidden"
                      animate="show"
                      exit="exit"
                      className="mt-4 flex flex-col gap-6"
                    >

                      {/* General Overview */}
                      <motion.div variants={itemVariants} layout="position" transition={LAYOUT_TRANSITION}>
                        <h3 className="text-xs md:text-sm text-purple-400 uppercase tracking-wider mb-2 border-b border-white/10 pb-1">Overview</h3>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-4 gap-y-2 text-xs md:text-sm">
                          <div className="flex justify-between"><span className="text-gray-400">Size</span><span>{report.image_size?.width}x{report.image_size?.height}</span></div>
                          <div className="flex justify-between"><span className="text-gray-400">Total Detections</span><span>{report.total_detections}</span></div>
                          <div className="flex justify-between"><span className="text-gray-400">Vehicles</span><span>{report.vehicles_on_road}</span></div>
                          <div className="flex justify-between"><span className="text-gray-400">Water Features</span><span>{report.water_features}</span></div>
                          <div className="flex justify-between"><span className="text-gray-400">Parking Lots</span><span>{report.parking_lots}</span></div>
                          <div className="flex justify-between"><span className="text-gray-400">Flood Risk Areas</span><span>{report.flood_risk_areas}</span></div>
                        </div>
                      </motion.div>

                      {/* Dominant Land Use */}
                      {report.dominant_land_use && (
                        <motion.div variants={itemVariants} layout="position" transition={LAYOUT_TRANSITION}>
                          <h3 className="text-xs md:text-sm text-purple-400 uppercase tracking-wider mb-3 border-b border-white/10 pb-1">Dominant Land Use</h3>
                          <div className="flex flex-col gap-3">
                            {report.dominant_land_use.map((item, i) => (
                              <div key={i}>
                                <div className="flex justify-between text-[10px] md:text-xs mb-1">
                                  <span className="text-gray-300">{item.name}</span>
                                  <span>{item.pct}%</span>
                                </div>
                                <div className="w-full bg-white/5 h-1.5 rounded-full overflow-hidden border border-white/10 relative">
                                  <motion.div
                                    initial={{ width: 0 }}
                                    animate={{ width: `${item.pct}%` }}
                                    transition={{ type: "spring", stiffness: 160, damping: 22, delay: 0.35 + i * 0.08 }}
                                    className="bg-purple-500 h-full absolute left-0 top-0"
                                  />
                                </div>
                              </div>
                            ))}
                          </div>
                        </motion.div>
                      )}

                      {/* Object Counts */}
                      {report.object_counts && Object.keys(report.object_counts).length > 0 && (
                        <motion.div variants={itemVariants} layout="position" transition={LAYOUT_TRANSITION}>
                          <h3 className="text-xs md:text-sm text-purple-400 uppercase tracking-wider mb-2 border-b border-white/10 pb-1">Object Counts</h3>
                          <div className="grid grid-cols-2 gap-2 text-[10px] md:text-xs">
                            {Object.entries(report.object_counts).map(([key, val]) => (
                              <div key={key} className="flex justify-between items-center bg-white/5 p-2 border border-white/5 rounded">
                                <span className="text-gray-400 truncate pr-2">{key}</span>
                                <span className="text-white font-medium">{val}</span>
                              </div>
                            ))}
                          </div>
                        </motion.div>
                      )}

                      {/* Road Network */}
                      {report.road_network && (
                        <motion.div variants={itemVariants} layout="position" transition={LAYOUT_TRANSITION}>
                          <h3 className="text-xs md:text-sm text-purple-400 uppercase tracking-wider mb-2 border-b border-white/10 pb-1">Road Network</h3>
                          <div className="space-y-1 text-xs md:text-sm">
                            <div className="flex justify-between"><span className="text-gray-400">Coverage</span><span>{report.road_network.road_coverage_pct}%</span></div>
                            <div className="flex justify-between"><span className="text-gray-400">Est. Length</span><span>{report.road_network.est_road_length_px} px</span></div>
                            <div className="flex justify-between"><span className="text-gray-400">Major Corridors</span><span>{report.road_network.major_corridor_count}</span></div>
                          </div>
                        </motion.div>
                      )}

                    </motion.div>
                  </motion.div>
                )}
              </AnimatePresence>

            </motion.div>
          </motion.div>

        </div>
      </section>
    </main>
  )
}