'use client'

import { useEffect, useState } from "react"
import { motion, AnimatePresence } from "framer-motion"

export default function Home() {
  const [status, setStatus] = useState({ status: false, models: false });
  const [fileName, setFileName] = useState('')
  const [selectedFile, setSelectedFile] = useState(null)
  const [previewSrc, setPreviewSrc] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [report, setReport] = useState(null)

  function handleFileSelect(file) {
    if (!file) return;

    // 10MB File Size Limit Check
    if (file.size > 10 * 1024 * 1024) {
      setError("File exceeds the 10MB limit. Please choose a smaller image.");
      return;
    }

    setSelectedFile(file);
    setFileName(file.name || '');
    setPreviewSrc(URL.createObjectURL(file)); 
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
        if (!res.ok) {
          console.warn("can't get health")
          setStatus({ status: false, models: false })
          return
        }
        const data = await res.json()
        if (!mounted) return
        setStatus({ status: data?.status === 'ok', models: data?.models_loaded === true })
      } catch (e) {
        console.error(e)
        if (mounted) setStatus({ status: false, models: false })
      }
    }

    getHealth()
    const interval = setInterval(getHealth, 60000)

    return () => { mounted = false; clearInterval(interval) }
  }, []);

  // Framer Motion Variants for Staggered Animations
  const containerVariants = {
    hidden: { opacity: 0 },
    show: {
      opacity: 1,
      transition: {
        staggerChildren: 0.15
      }
    }
  };

  const itemVariants = {
    hidden: { opacity: 0, y: 20 },
    show: { opacity: 1, y: 0, transition: { type: "spring", stiffness: 300, damping: 24 } }
  };

  return (
    <main className="min-h-screen flex flex-col overflow-x-hidden font-mono">
      {/* Changed w-screen to w-full to prevent mobile horizontal scrolling */}
      <header className="flex justify-between items-center px-4 py-3 w-full border-b border-white/20">
        <span>
          <h1 className="text-xl md:text-2xl font-medium border-b-2 border-purple-600">Hybrid-Inference</h1>
        </span>

        <div className="flex items-center justify-around">
          <span className="rounded-full overflow-hidden flex items-center justify-center p-1 cursor-pointer hover:bg-white/10 transition-colors" onClick={() => window.open('https://github.com/Sandblaze05/hybrid-inference', '_blank')}>
            <img src="/github.svg" alt="github icon" className="h-8 w-8 md:h-9 md:w-9 rounded-full" />
          </span>
        </div>
      </header>

      <section className="flex-1 py-6 md:py-8 min-h-screen text-white" style={{ background: 'var(--background)' }}>
        {/* Switched to flex-col for mobile, flex-row for desktop (md) */}
        <div className="w-full max-w-7xl mx-auto px-4 md:px-8 flex flex-col md:flex-row gap-6 items-start justify-between">
          
          {/* Right: Preview & Dropzone (Moved to top on mobile using order-1) */}
          <div className="w-full md:flex-[2] flex flex-col gap-3 order-1 md:order-2">
            <div 
              id="dropzone"
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => { e.preventDefault(); const f = e.dataTransfer.files?.[0]; if (f) handleFileSelect(f); }}
              onClick={() => document.getElementById('file-input')?.click()}
              /* Adjusted min-height for mobile */
              className={`p-3 min-h-[350px] md:min-h-[600px] w-full border-dashed border-2 rounded-md shadow-md cursor-pointer transition-colors flex flex-col items-center justify-center relative overflow-hidden ${previewSrc ? 'border-white/20 bg-black/20' : 'border-white/20 bg-black hover:bg-gray-800/20'}`}
            >
              <input id="file-input" type="file" accept="image/*" className="hidden" onChange={(e) => e.target.files && handleFileSelect(e.target.files[0])} />
              
              <AnimatePresence mode="wait">
                {previewSrc ? (
                  <motion.img 
                    key="image"
                    initial={{ opacity: 0, scale: 0.95 }}
                    animate={{ opacity: 1, scale: 1 }}
                    exit={{ opacity: 0, scale: 0.95 }}
                    src={previewSrc} 
                    alt="inference preview" 
                    className="w-full h-auto max-h-[60vh] md:max-h-[85vh] object-contain rounded-md block z-10" 
                  />
                ) : (
                  <motion.div 
                    key="placeholder"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                    className="flex flex-col items-center justify-center h-full text-gray-400 z-10 text-center px-4"
                  >
                    <svg className="w-10 h-10 md:w-12 md:h-12 mb-3 text-gray-500" fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12"></path></svg>
                    <p className="m-0 text-base md:text-lg font-semibold text-white">Tap or drop an image here</p>
                    <p className="mt-1 text-xs md:text-sm">PNG, JPG up to 10MB</p>
                  </motion.div>
                )}
              </AnimatePresence>

              {/* Hover overlay hint */}
              {previewSrc && (
                 <div className="absolute inset-0 bg-black/60 opacity-0 md:hover:opacity-100 flex items-center justify-center transition-opacity duration-300 z-20">
                    <p className="text-white font-medium bg-black/80 border border-white/20 px-4 md:px-6 py-2 md:py-3 rounded-md uppercase tracking-widest text-xs md:text-sm">Click/Drop to replace</p>
                 </div>
              )}
            </div>
          </div>

          {/* Left: Controls & Generated Report (Moved below image on mobile using order-2) */}
          <motion.div layout className="w-full md:flex-1 border border-white/20 flex flex-col bg-black/20 rounded-md overflow-hidden order-2 md:order-1">
            <motion.div layout="position" className="w-full px-4 py-3 border-b border-white/20 flex justify-between items-center bg-black/40">
              <h2 className="text-lg md:text-xl">Generate Report</h2>
              <div className="flex items-center gap-2">
                 <div className={`w-2 h-2 rounded-full ${status.status ? 'bg-green-500' : 'bg-red-500'}`}></div>
                 <span className="text-xs text-gray-400">API {status.status ? 'Online' : 'Offline'}</span>
              </div>
            </motion.div>

            <motion.div layout="position" className="p-4 flex flex-col gap-4">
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

              {/* Report Display */}
              <AnimatePresence>
                {report && (
                  <motion.div 
                    variants={containerVariants}
                    initial="hidden"
                    animate="show"
                    exit="hidden"
                    className="mt-4 flex flex-col gap-6"
                  >
                    
                    {/* General Overview */}
                    <motion.div variants={itemVariants} layout="position">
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
                      <motion.div variants={itemVariants} layout="position">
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
                                  transition={{ duration: 1, ease: "easeOut", delay: 0.3 + (i * 0.1) }}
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
                      <motion.div variants={itemVariants} layout="position">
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
                      <motion.div variants={itemVariants} layout="position">
                        <h3 className="text-xs md:text-sm text-purple-400 uppercase tracking-wider mb-2 border-b border-white/10 pb-1">Road Network</h3>
                        <div className="space-y-1 text-xs md:text-sm">
                          <div className="flex justify-between"><span className="text-gray-400">Coverage</span><span>{report.road_network.road_coverage_pct}%</span></div>
                          <div className="flex justify-between"><span className="text-gray-400">Est. Length</span><span>{report.road_network.est_road_length_px} px</span></div>
                          <div className="flex justify-between"><span className="text-gray-400">Major Corridors</span><span>{report.road_network.major_corridor_count}</span></div>
                        </div>
                      </motion.div>
                    )}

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