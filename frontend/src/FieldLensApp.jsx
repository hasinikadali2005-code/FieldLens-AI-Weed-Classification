import { useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertCircle, ArrowLeft, ArrowUpRight, BookOpen, Camera, Check, ChevronRight, CircleHelp,
  CloudUpload, Clock3, FileImage, History, Home, Info, Leaf, LoaderCircle, Menu,
  Microscope, MoreHorizontal, RefreshCcw, ScanLine, Search, ShieldCheck, Sparkles,
  Trash2, Upload, X,
} from 'lucide-react'
import { WEED_INFO, WEED_ORDER } from './weedData'

const API_URL = 'http://127.0.0.1:8000/predict'
const HISTORY_KEY = 'fieldlens.prediction-history.v1'
const MAX_FILE_SIZE = 10 * 1024 * 1024
const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp', 'image/tiff']

const navItems = [
  { id: 'dashboard', label: 'Dashboard', icon: Home },
  { id: 'identify', label: 'Identify weed', icon: ScanLine },
  { id: 'history', label: 'Prediction history', icon: History },
  { id: 'guide', label: 'Weed guide', icon: BookOpen },
  { id: 'about', label: 'About FieldLens', icon: Info },
]

function formatFileSize(bytes) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function formatDate(value) {
  return new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(value))
}

function readAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(reader.result)
    reader.onerror = reject
    reader.readAsDataURL(file)
  })
}

function App() {
  const inputRef = useRef(null)
  const cameraRef = useRef(null)
  const [view, setView] = useState('dashboard')
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [isDragging, setIsDragging] = useState(false)
  const [isLoading, setIsLoading] = useState(false)
  const [historyItems, setHistoryItems] = useState(() => {
    try { return JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]') } catch { return [] }
  })
  const [selectedHistory, setSelectedHistory] = useState(null)
  const [mobileNavOpen, setMobileNavOpen] = useState(false)

  useEffect(() => {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(historyItems))
  }, [historyItems])

  useEffect(() => () => { if (previewUrl) URL.revokeObjectURL(previewUrl) }, [previewUrl])

  const stats = useMemo(() => {
    const counts = historyItems.reduce((accumulator, item) => {
      accumulator[item.predicted_species] = (accumulator[item.predicted_species] || 0) + 1
      return accumulator
    }, {})
    const mostFrequent = Object.entries(counts).sort((a, b) => b[1] - a[1])[0]
    return { total: historyItems.length, mostFrequent: mostFrequent?.[0] || 'No detections yet', frequency: mostFrequent?.[1] || 0 }
  }, [historyItems])

  function navigate(nextView) {
    setView(nextView)
    setMobileNavOpen(false)
    setSelectedHistory(null)
  }

  function validateAndSetFile(nextFile) {
    setError('')
    setResult(null)
    if (!nextFile) return
    if (!ACCEPTED_TYPES.includes(nextFile.type)) {
      setError('Please choose a JPG, JPEG, PNG, WebP, BMP, or TIFF image.')
      return
    }
    if (nextFile.size > MAX_FILE_SIZE) {
      setError('This image is larger than the 10 MB limit.')
      return
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setFile(nextFile)
    setPreviewUrl(URL.createObjectURL(nextFile))
  }

  function handleDrop(event) {
    event.preventDefault()
    setIsDragging(false)
    validateAndSetFile(event.dataTransfer.files?.[0])
  }

  function clearSelection() {
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setFile(null)
    setPreviewUrl('')
    setResult(null)
    setError('')
    if (inputRef.current) inputRef.current.value = ''
    if (cameraRef.current) cameraRef.current.value = ''
  }

  async function classifyImage() {
    if (!file || isLoading) return
    setIsLoading(true)
    setError('')
    try {
      const formData = new FormData()
      formData.append('image', file)
      const response = await fetch(API_URL, { method: 'POST', body: formData })
      const payload = await response.json().catch(() => ({}))
      if (!response.ok) throw new Error(payload.detail || 'The classifier could not process this image.')
      const imageData = await readAsDataUrl(file)
      const savedItem = { ...payload, id: crypto.randomUUID(), image_data: imageData, created_at: new Date().toISOString() }
      setResult(savedItem)
      setHistoryItems((items) => [savedItem, ...items])
    } catch (requestError) {
      setError(requestError.message || 'Could not reach the classification API.')
    } finally {
      setIsLoading(false)
    }
  }

  function deleteHistoryItem(id) {
    if (!window.confirm('Delete this prediction from history?')) return
    setHistoryItems((items) => items.filter((item) => item.id !== id))
    if (selectedHistory?.id === id) setSelectedHistory(null)
  }

  function clearHistory() {
    if (!historyItems.length || !window.confirm('Clear all saved prediction history?')) return
    setHistoryItems([])
    setSelectedHistory(null)
  }

  const activeResult = selectedHistory || result
  const info = activeResult ? WEED_INFO[activeResult.predicted_species] : null

  return (
    <div className="lf-app">
      <div className="lf-contours lf-contours-one" />
      <div className="lf-contours lf-contours-two" />
      <aside className={`lf-sidebar ${mobileNavOpen ? 'is-open' : ''}`}>
        <div className="lf-brand"><span className="lf-brand-mark"><Leaf size={17} /></span><span>field<span>lens</span></span></div>
        <div className="lf-sidebar-label">Workspace</div>
        <nav className="lf-nav" aria-label="Primary navigation">
          {navItems.map(({ id, label, icon: Icon }) => <button key={id} className={view === id ? 'active' : ''} onClick={() => navigate(id)}><Icon size={17} /><span>{label}</span>{view === id && <ChevronRight className="lf-nav-arrow" size={15} />}</button>)}
        </nav>
        <div className="lf-sidebar-footer"><div className="lf-model-status"><span className="lf-live-dot" /><div><strong>Model online</strong><small>ViT-B/16 · 9 classes</small></div></div><div className="lf-sidebar-caption">FieldLens lab<br />Precision agriculture toolkit</div></div>
      </aside>
      <div className="lf-main">
        <header className="lf-topbar"><button className="lf-menu-button" onClick={() => setMobileNavOpen((open) => !open)} aria-label="Toggle navigation"><Menu size={20} /></button><div className="lf-breadcrumb"><span>FieldLens</span><ChevronRight size={14} /><strong>{navItems.find((item) => item.id === view)?.label}</strong></div><div className="lf-top-actions"><span className="lf-api-pill"><span className="lf-live-dot" /> API connected</span><button aria-label="Help" title="Help"><CircleHelp size={18} /></button><button aria-label="More options" title="More options"><MoreHorizontal size={19} /></button></div></header>
        <main className="lf-content">
          {view === 'dashboard' && <Dashboard stats={stats} historyItems={historyItems} onNavigate={navigate} onOpen={(item) => { setSelectedHistory(item); setView('history') }} />}
          {view === 'identify' && <Identify file={file} previewUrl={previewUrl} isDragging={isDragging} isLoading={isLoading} error={error} result={result} inputRef={inputRef} cameraRef={cameraRef} onFile={validateAndSetFile} onDrop={handleDrop} onDragOver={(event) => { event.preventDefault(); setIsDragging(true) }} onDragLeave={() => setIsDragging(false)} onClear={clearSelection} onClassify={classifyImage} onOpenHistory={() => result ? setSelectedHistory(result) : navigate('history')} onOpenManagement={() => setSelectedHistory(result)} />}
          {view === 'history' && <HistoryView items={historyItems} selected={selectedHistory} onSelect={setSelectedHistory} onDelete={deleteHistoryItem} onClear={clearHistory} />}
          {view === 'guide' && <WeedGuide />}
          {view === 'about' && <About />}
        </main>
      </div>
      {selectedHistory && info && view !== 'history' && <DetailDrawer item={selectedHistory} info={info} onClose={() => setSelectedHistory(null)} onDelete={() => deleteHistoryItem(selectedHistory.id)} />}
    </div>
  )
}

function PageHeading({ eyebrow, title, copy, action }) {
  return <div className="lf-page-heading"><div><div className="lf-eyebrow"><span />{eyebrow}</div><h1>{title}</h1>{copy && <p>{copy}</p>}</div>{action}</div>
}

function Dashboard({ stats, historyItems, onNavigate, onOpen }) {
  const recent = historyItems.slice(0, 3)
  return <>
    <PageHeading eyebrow="Field intelligence / overview" title="Good morning, field team." copy="A clear view of your weed identification work, ready for the next sample." action={<button className="lf-primary-button" onClick={() => onNavigate('identify')}><ScanLine size={17} /> Identify a weed <ArrowUpRight size={16} /></button>} />
    <section className="lf-stat-grid"><StatCard label="Total predictions" value={stats.total} detail="Saved in this browser" icon={Microscope} /><StatCard label="Most detected" value={stats.mostFrequent} detail={stats.frequency ? `${stats.frequency} detection${stats.frequency === 1 ? '' : 's'}` : 'Awaiting your first sample'} icon={Leaf} accent="green" /><StatCard label="Latest activity" value={recent[0] ? formatDate(recent[0].created_at).split(',')[0] : 'No activity'} detail={recent[0] ? recent[0].predicted_species : 'Classify an image to begin'} icon={Clock3} accent="rust" /></section>
    <section className="lf-dashboard-grid"><div className="lf-section-card"><div className="lf-card-heading"><div><span className="lf-card-kicker">Recent activity</span><h2>Latest classifications</h2></div><button className="lf-text-button" onClick={() => onNavigate('history')}>View history <ArrowUpRight size={14} /></button></div>{recent.length ? <div className="lf-recent-list">{recent.map((item) => <button className="lf-recent-item" key={item.id} onClick={() => onOpen(item)}><img src={item.image_data} alt="" /><div><strong>{item.predicted_species}</strong><span>{formatDate(item.created_at)}</span></div><div className="lf-recent-confidence">{item.confidence_percent.toFixed(1)}%</div><ChevronRight size={16} /></button>)}</div> : <EmptyState icon={History} title="No predictions yet" copy="Your saved classifications will appear here." action="Start identifying" onClick={() => onNavigate('identify')} />}</div><div className="lf-insight-card"><div className="lf-insight-icon"><ShieldCheck size={19} /></div><span className="lf-card-kicker">Operator note</span><h2>Confidence is a signal, not a guarantee.</h2><p>Use the model to prioritise inspection. Confirm uncertain results with local agronomy or biosecurity guidance before applying control.</p><button className="lf-text-button" onClick={() => onNavigate('about')}>About the model <ArrowUpRight size={14} /></button></div></section>
  </>
}

function StatCard({ label, value, detail, icon: Icon, accent = '' }) { return <article className={`lf-stat-card ${accent}`}><div className="lf-stat-icon"><Icon size={18} /></div><span>{label}</span><strong>{value}</strong><small>{detail}</small></article> }

function Identify({ file, previewUrl, isDragging, isLoading, error, result, inputRef, cameraRef, onFile, onDrop, onDragOver, onDragLeave, onClear, onClassify, onOpenHistory, onOpenManagement }) {
  const sorted = result ? [...result.probabilities].sort((a, b) => b.probability_percent - a.probability_percent) : []
  const resultInfo = result ? WEED_INFO[result.predicted_species] : null
  return <>
    <PageHeading eyebrow="Field intelligence / identify" title="Identify a weed." copy="Upload a clear plant image and get a nine-class visual readout in seconds." action={<button className="lf-quiet-button" onClick={onOpenHistory}><History size={16} /> View history</button>} />
    <section className="lf-identify-grid"><div className="lf-section-card lf-upload-card"><div className="lf-card-heading"><div><span className="lf-card-kicker">01 / image input</span><h2>Bring in a sample</h2></div><span className="lf-input-note">JPG · JPEG · PNG</span></div>{!file ? <button className={`lf-dropzone ${isDragging ? 'dragging' : ''}`} onClick={() => inputRef.current?.click()} onDragOver={onDragOver} onDragLeave={onDragLeave} onDrop={onDrop}><span className="lf-upload-orb"><CloudUpload size={27} /></span><strong>Drop a field image here</strong><span>or browse from your device</span><small>Maximum file size 10 MB</small></button> : <div className="lf-preview"><img src={previewUrl} alt="Selected weed sample" /><div className="lf-preview-footer"><span><FileImage size={14} /> {file.name}</span><button onClick={onClear} aria-label="Remove image"><X size={15} /> Remove</button></div></div>}<input ref={inputRef} className="lf-hidden" type="file" accept="image/jpeg,image/png,image/webp,image/bmp,image/tiff" onChange={(event) => onFile(event.target.files?.[0])} /><input ref={cameraRef} className="lf-hidden" type="file" accept="image/jpeg,image/png" capture="environment" onChange={(event) => onFile(event.target.files?.[0])} /><div className="lf-upload-tools"><button className="lf-secondary-button" onClick={() => inputRef.current?.click()}><Upload size={16} /> Browse image</button><button className="lf-secondary-button" onClick={() => cameraRef.current?.click()}><Camera size={16} /> Take a photo</button></div><div className="lf-classify-row"><span><ShieldCheck size={14} /> Image stays within your local workflow</span><button className="lf-primary-button" disabled={!file || isLoading} onClick={onClassify}>{isLoading ? <><LoaderCircle className="lf-spin" size={17} /> Reading sample</> : <><Sparkles size={17} /> Classify weed</>}</button></div>{error && <div className="lf-error" role="alert"><AlertCircle size={16} />{error}</div>}</div><div className="lf-section-card lf-result-card"><div className="lf-card-heading"><div><span className="lf-card-kicker">02 / model output</span><h2>Classification readout</h2></div><span className="lf-input-note">ViT-B/16</span></div>{!result ? <EmptyState icon={ScanLine} title="Awaiting a sample" copy="Your prediction, confidence and class breakdown will appear here." /> : <><div className="lf-result-summary"><div><span className="lf-card-kicker">Most likely species</span><h3>{result.predicted_species}</h3><p>Model confidence <strong>{result.confidence_percent.toFixed(2)}%</strong></p></div><div className="lf-confidence-ring" style={{ '--confidence': `${result.confidence_percent}%` }}><strong>{result.confidence_percent.toFixed(2)}%</strong><span>confidence</span></div></div><div className="lf-caveat"><CircleHelp size={15} /><span>Confidence describes the model's probability distribution. It is not a guarantee of field-level identification accuracy.</span></div><div className="lf-probability-heading"><span>All class probabilities</span><span>9 classes</span></div><div className="lf-probabilities">{sorted.map((item, index) => <div className={`lf-probability ${index === 0 ? 'top' : ''}`} key={item.class_id}><div className="lf-probability-top"><span>{item.species}</span><strong>{item.probability_percent.toFixed(2)}%</strong></div><div className="lf-bar"><i style={{ width: `${Math.max(item.probability_percent, 0.6)}%` }} /></div></div>)}</div>{resultInfo && <div className="lf-result-link"><span><Leaf size={15} /> {resultInfo.scientificName}</span><button className="lf-text-button" onClick={onOpenManagement}>Open management notes <ArrowUpRight size={14} /></button></div>}</>}</div></section>
  </>
}

function HistoryView({ items, selected, onSelect, onDelete, onClear }) { return <><PageHeading eyebrow="Field intelligence / records" title="Prediction history." copy="Every successful classification is saved locally in this browser for quick review." action={<button className="lf-danger-button" onClick={onClear} disabled={!items.length}><Trash2 size={16} /> Clear history</button>} />{selected ? <DetailPanel item={selected} onClose={() => onSelect(null)} onDelete={() => onDelete(selected.id)} /> : items.length ? <div className="lf-history-grid">{items.map((item) => <HistoryCard key={item.id} item={item} onOpen={() => onSelect(item)} onDelete={() => onDelete(item.id)} />)}</div> : <div className="lf-section-card"><EmptyState icon={History} title="Your history is empty" copy="Classify an image to create your first saved record." /></div>}</> }

function HistoryCard({ item, onOpen, onDelete }) { return <article className="lf-history-card"><button className="lf-history-main" onClick={onOpen}><img src={item.image_data} alt="" /><div><span>{formatDate(item.created_at)}</span><h2>{item.predicted_species}</h2><p>{item.filename}</p></div><div className="lf-history-score"><strong>{item.confidence_percent.toFixed(1)}%</strong><small>confidence</small></div><ChevronRight size={18} /></button><button className="lf-icon-button" onClick={onDelete} aria-label={`Delete ${item.predicted_species} prediction`}><Trash2 size={15} /></button></article> }

function DetailPanel({ item, onClose, onDelete }) { const info = WEED_INFO[item.predicted_species]; return <div className="lf-detail-panel"><div className="lf-detail-header"><button className="lf-text-button" onClick={onClose}><ArrowLeft size={15} /> Back to history</button><button className="lf-danger-button" onClick={onDelete}><Trash2 size={15} /> Delete record</button></div><div className="lf-detail-grid"><img src={item.image_data} alt={item.predicted_species} /><div><span className="lf-card-kicker">Prediction detail</span><h2>{item.predicted_species}</h2><p className="lf-scientific">{info?.scientificName}</p><p className="lf-detail-date">{formatDate(item.created_at)} · {item.filename}</p><div className="lf-detail-confidence"><strong>{item.confidence_percent.toFixed(2)}%</strong><span>model confidence</span></div><ProbabilityList probabilities={item.probabilities} /></div></div><ManagementInfo info={info} /></div> }

function DetailDrawer({ item, info, onClose, onDelete }) { return <div className="lf-drawer-backdrop" onClick={onClose}><aside className="lf-drawer" onClick={(event) => event.stopPropagation()}><div className="lf-drawer-top"><span className="lf-card-kicker">Management notes</span><button className="lf-icon-button" onClick={onClose} aria-label="Close management notes"><X size={18} /></button></div><img src={item.image_data} alt={item.predicted_species} /><h2>{item.predicted_species}</h2><p className="lf-scientific">{info.scientificName}</p><ManagementInfo info={info} /><button className="lf-danger-button" onClick={onDelete}><Trash2 size={15} /> Delete record</button></aside></div> }

function ProbabilityList({ probabilities }) { return <div className="lf-detail-probs">{[...probabilities].sort((a, b) => b.probability_percent - a.probability_percent).map((item) => <div key={item.class_id}><span>{item.species}</span><strong>{item.probability_percent.toFixed(2)}%</strong></div>)}</div> }

function ManagementInfo({ info }) {
  if (!info) return null
  if (info.scientificName === 'Not a target class') {
    return <div className="lf-management"><div><span className="lf-card-kicker">Identification status</span><h3>Not identified as a target weed</h3><p>{info.description}</p></div><div className="lf-management-callout"><strong>Next step: expert identification</strong><p>Do not apply a weed-management recommendation from this result alone. Capture clearer images from multiple angles and consult a local agronomist, weed officer or biosecurity service.</p><small>This class may represent a non-target plant, an unclear image or conditions outside the model's training distribution.</small></div></div>
  }
  return <div className="lf-management"><div><span className="lf-card-kicker">Field guide</span><h3>About this species</h3><p>{info.description}</p></div><InfoList title="Identifying characteristics" items={info.characteristics} /><InfoList title="Common field problems" items={info.problems} /><InfoList title="Prevention" items={info.prevention} /><InfoList title="Physical and mechanical removal" items={info.control.slice(0, 1)} /><InfoList title="Control and management practices" items={info.control.slice(1)} /><InfoList title="Safety precautions" items={info.safety} /><div className="lf-management-callout"><strong>Recommended field management</strong><p>{info.management}</p><small>General guidance only. Confirm legal products, timing, safety and local biosecurity requirements with your local agricultural adviser.</small></div></div>
}

function InfoList({ title, items }) { return <div className="lf-info-list"><h4>{title}</h4><ul>{items.map((item) => <li key={item}>{item}</li>)}</ul></div> }

function EmptyState({ icon: Icon, title, copy, action, onClick }) { return <div className="lf-empty"><div className="lf-empty-icon"><Icon size={24} /></div><strong>{title}</strong><p>{copy}</p>{action && <button className="lf-text-button" onClick={onClick}>{action} <ArrowUpRight size={14} /></button>}</div> }

function WeedGuide() {
  const [selectedSpecies, setSelectedSpecies] = useState(WEED_ORDER[0])
  const info = WEED_INFO[selectedSpecies]

  return <>
    <PageHeading eyebrow="Field intelligence / field guide" title="Know what you are looking at." copy="Browse the eight target weed species covered by the model. Guidance is general and should be confirmed locally before action." />
    <div className="lf-guide-layout">
      <section className="lf-guide-index lf-section-card" aria-label="Target weed species">
        <div className="lf-card-heading"><div><span className="lf-card-kicker">Target classes</span><h2>Species index</h2></div><span className="lf-input-note">8 species</span></div>
        <div className="lf-guide-list">{WEED_ORDER.filter((species) => species !== 'Negative').map((species) => <button key={species} className={selectedSpecies === species ? 'active' : ''} onClick={() => setSelectedSpecies(species)}><span className="lf-guide-swatch" data-accent={WEED_INFO[species].accent} /><span><strong>{species}</strong><small>{WEED_INFO[species].scientificName}</small></span><ChevronRight size={16} /></button>)}</div>
      </section>
      <section className="lf-guide-detail lf-section-card"><div className="lf-guide-detail-heading"><div><span className="lf-card-kicker">Species profile</span><h2>{selectedSpecies}</h2><p>{info.scientificName}</p></div><span className="lf-guide-number">{String(WEED_ORDER.indexOf(selectedSpecies) + 1).padStart(2, '0')} / 08</span></div><ManagementInfo info={info} /></section>
    </div>
  </>
}

function About() { return <><PageHeading eyebrow="Field intelligence / about" title="A careful read, not a shortcut." copy="FieldLens helps turn a plant image into a structured next question for the person managing the land." /><div className="lf-about-grid"><section className="lf-section-card"><span className="lf-card-kicker">The model</span><h2>ViT-B/16, trained for nine classes.</h2><p>The existing DeepWeeds model receives a 224 px image with the same evaluation preprocessing used during training. It returns a probability distribution across eight target weed species and a Negative class.</p><div className="lf-about-points"><div><strong>9</strong><span>output classes</span></div><div><strong>224</strong><span>pixel input</span></div><div><strong>Local</strong><span>history storage</span></div></div></section><section className="lf-section-card"><span className="lf-card-kicker">Use responsibly</span><h2>Identification supports decisions.</h2><p>Confidence is not guaranteed accuracy. Image quality, growth stage, lighting and plants outside the training distribution can affect results.</p><p>For uncertain, regulated or high-consequence cases, confirm the species with local agronomy, biosecurity or extension services before treatment.</p><div className="lf-about-note"><ShieldCheck size={18} /><span>Management notes in this app are general guidance, not a substitute for local recommendations.</span></div></section></div></> }

export default App
