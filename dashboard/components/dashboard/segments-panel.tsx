'use client'

// Logo segments of one match (design/18): every short piece of the video with a
// detected logo, as a stored clip with detection boxes.

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { getSegments, renderAllSegments, renderSegment, segmentClipUrl, segmentThumbUrl } from '@/lib/api'
import type { LogoSegment, SegmentList } from '@/lib/types'

const PAGE = 8
const box: React.CSSProperties = { background: 'var(--c-panel)', border: '1px solid var(--c-wire)', borderRadius: 10 }
const button: React.CSSProperties = {
  fontSize: 13, fontWeight: 600, padding: '7px 14px', borderRadius: 7, textDecoration: 'none',
  border: '1px solid var(--c-wire)', background: 'transparent', color: 'var(--c-ink)',
}
const dim: React.CSSProperties = { fontSize: 12.5, color: 'var(--c-dim)' }

function clock(t: number): string {
  const s = Math.floor(t)
  const mmss = `${String(Math.floor(s / 60) % 60).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`
  return s >= 3600 ? `${Math.floor(s / 3600)}:${mmss}` : mmss
}

/** When each brand is on screen in this clip; click to jump there. */
function Timeline({ seg, at, onSeek }: { seg: LogoSegment; at: number; onSeek: (t: number) => void }) {
  const length = Math.max(0.1, seg.duration)
  return (
    <div style={{ marginTop: 12 }}>
      {seg.brands.map(b => (
        <div key={b.class} style={{ display: 'grid', gridTemplateColumns: '150px 1fr 48px', gap: 10, alignItems: 'center', height: 24 }}>
          <span style={{ ...dim, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', textAlign: 'right' }}>
            <span style={{ display: 'inline-block', width: 9, height: 9, borderRadius: 2, background: b.color, marginRight: 7 }} />
            {b.name}
          </span>
          <div onClick={e => { const r = e.currentTarget.getBoundingClientRect(); onSeek((length * (e.clientX - r.left)) / r.width) }}
            style={{ position: 'relative', height: '100%', cursor: 'pointer' }}>
            <div style={{ position: 'absolute', left: 0, right: 0, top: 11, height: 1, background: 'var(--c-wire)' }} />
            {(b.intervals ?? []).map(([from, to]) => (
              <div key={from} title={`${b.name}: ${from}s to ${to}s`}
                style={{ position: 'absolute', top: 7, height: 10, borderRadius: 3, background: b.color, left: `${(100 * from) / length}%`, width: `${Math.max(0.6, (100 * (to - from)) / length)}%` }} />
            ))}
            <div style={{ position: 'absolute', top: 0, bottom: 0, width: 2, background: '#FF3B3B', left: `${Math.min(100, (100 * at) / length)}%`, pointerEvents: 'none' }} />
          </div>
          <span className="num" style={dim}>{b.screenSeconds}s</span>
        </div>
      ))}
    </div>
  )
}

function Player({ analysisId, seg, onStep, hasPrev, hasNext }: {
  analysisId: string; seg: LogoSegment; onStep: (by: number) => void; hasPrev: boolean; hasNext: boolean
}) {
  const video = useRef<HTMLVideoElement>(null)
  const [at, setAt] = useState(0)
  useEffect(() => setAt(0), [seg.id])
  const seek = (t: number) => { if (video.current) { video.current.currentTime = t; setAt(t) } }
  return (
    <div style={{ ...box, padding: 14, marginBottom: 18 }}>
      {seg.status === 'stored' ? (
        <video ref={video} key={seg.id} src={segmentClipUrl(analysisId, seg.id)} controls autoPlay playsInline
          onTimeUpdate={e => setAt(e.currentTarget.currentTime)}
          style={{ width: '100%', maxHeight: 620, borderRadius: 8, display: 'block', background: '#000' }} />
      ) : (
        <div role="status" style={{ aspectRatio: '16 / 9', maxHeight: 620, width: '100%', borderRadius: 8, background: '#000', display: 'grid', placeItems: 'center', ...dim }}>
          {seg.status === 'failed' ? 'This clip could not be made. The backend log has the reason.'
            : seg.status === 'missing' ? 'This clip is not stored and the uploaded video is gone.'
              : 'Drawing the detection boxes. The clip starts by itself when it is ready.'}
        </div>
      )}
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 10, marginTop: 12 }}>
        <button style={{ ...button, opacity: hasPrev ? 1 : 0.4 }} disabled={!hasPrev} onClick={() => onStep(-1)}>Previous</button>
        <button style={{ ...button, opacity: hasNext ? 1 : 0.4 }} disabled={!hasNext} onClick={() => onStep(1)}>Next</button>
        <b className="num">{clock(seg.start)} to {clock(seg.end)}</b>
        <span style={dim}>{seg.detections} counted detections</span>
        {seg.status === 'stored' && <a style={{ ...button, marginLeft: 'auto' }} href={segmentClipUrl(analysisId, seg.id, true)}>Download clip</a>}
      </div>
      <Timeline seg={seg} at={at} onSeek={seek} />
    </div>
  )
}

function Card({ analysisId, seg, active, thumbs, onOpen }: {
  analysisId: string; seg: LogoSegment; active: boolean; thumbs: boolean; onOpen: () => void
}) {
  const names = seg.brands.slice(0, 3).map(b => b.name).join(', ')
  return (
    <button onClick={onOpen} aria-pressed={active} aria-label={`Clip ${clock(seg.start)} to ${clock(seg.end)}: ${names}`}
      style={{ ...box, padding: 0, overflow: 'hidden', textAlign: 'left', color: 'var(--c-ink)', borderColor: active ? 'var(--c-spark)' : 'var(--c-wire)' }}>
      <div style={{ aspectRatio: '16 / 9', background: '#000' }}>
        {/* eslint-disable-next-line @next/next/no-img-element */}
        {thumbs && <img src={segmentThumbUrl(analysisId, seg.id)} alt="" loading="lazy" style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }} />}
      </div>
      <div style={{ padding: '9px 11px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13 }}>
          <b className="num">{clock(seg.start)}</b>
          <span style={dim}>{{ stored: `${Math.round(seg.duration)}s`, rendering: 'rendering', queued: 'queued', failed: 'failed', missing: 'not stored' }[seg.status]}</span>
        </div>
        <div style={{ ...dim, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
          {names}{seg.brands.length > 3 ? ` +${seg.brands.length - 3}` : ''}
        </div>
      </div>
    </button>
  )
}

export default function SegmentsPanel({ analysisId, enabled }: { analysisId: string; enabled: boolean }) {
  const [data, setData] = useState<SegmentList | null>(null)
  const [openId, setOpenId] = useState<string | null>(null)
  const [brand, setBrand] = useState('')
  const [clearOnly, setClearOnly] = useState(false)
  const [order, setOrder] = useState<'time' | 'logo'>('time')
  const [page, setPage] = useState(0)
  const [error, setError] = useState('')

  const load = useCallback(async () => {
    try { setData(await getSegments(analysisId)); setError('') }
    catch (e) { setError(e instanceof Error ? e.message : 'Could not load the clips') }
  }, [analysisId])

  useEffect(() => { if (enabled) load() }, [enabled, load])

  // Follow the rendering; faster while somebody is waiting for the open clip.
  const open = data?.segments.find(s => s.id === openId) ?? null
  const waiting = open?.status === 'queued' || open?.status === 'rendering'
  const pending = data?.pending ?? 0
  useEffect(() => {
    if (!enabled || pending === 0) return
    const timer = setInterval(load, waiting ? 1500 : 10000)
    return () => clearInterval(timer)
  }, [enabled, pending, waiting, load])

  const brands = useMemo(() => {
    const names = new Map<string, string>()
    data?.segments.forEach(s => s.brands.forEach(b => names.set(b.class, b.name)))
    return Array.from(names).sort((a, b) => a[1].localeCompare(b[1]))
  }, [data])

  const shown = useMemo(() => {
    const secs = (s: LogoSegment) => s.brands.filter(b => !brand || b.class === brand)
      .reduce((t, b) => t + (clearOnly ? b.clearSeconds ?? 0 : b.screenSeconds), 0)
    const list = (data?.segments ?? []).filter(s => secs(s) > 0)
    return order === 'time' ? list : [...list].sort((a, b) => secs(b) - secs(a))
  }, [data, brand, clearOnly, order])

  if (!enabled) return <div style={{ ...box, ...dim, padding: 20 }}>Clips need the analysis backend (demo data shown).</div>
  if (error && !data) return <div role="alert" style={{ ...box, padding: 20 }}>{error}</div>
  if (!data) return <div style={{ ...box, ...dim, padding: 20 }}>Loading clips…</div>
  if (!data.segments.length) {
    return <div style={{ ...box, ...dim, padding: 20 }}>{data.hasFacts ? 'No logo was detected in this video.' : 'This analysis is too old to have clips. Run the video again.'}</div>
  }

  const openSegment = async (s: LogoSegment) => {
    setOpenId(s.id)
    if (s.status === 'stored' || !data.videoStored) return
    try { await renderSegment(analysisId, s.id); await load() }
    catch (e) { setError(e instanceof Error ? e.message : 'Could not render the clip') }
  }
  const storeAll = async () => {
    try { await renderAllSegments(analysisId); await load() }
    catch (e) { setError(e instanceof Error ? e.message : 'Could not queue the clips') }
  }
  const at = open ? shown.findIndex(s => s.id === open.id) : -1
  const pages = Math.max(1, Math.ceil(shown.length / PAGE))
  const current = Math.min(page, pages - 1)
  const left = data.segments.length - data.stored
  const filter = (change: () => void) => { change(); setPage(0) }

  return (
    <div>
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 12, marginBottom: 14 }}>
        <select aria-label="Brand" value={brand} onChange={e => filter(() => setBrand(e.target.value))} style={{ width: 210 }}>
          <option value="">All brands</option>
          {brands.map(([key, name]) => <option key={key} value={key}>{name}</option>)}
        </select>
        <select aria-label="Order" value={order} onChange={e => filter(() => setOrder(e.target.value as 'time' | 'logo'))} style={{ width: 190 }}>
          <option value="time">Match order</option>
          <option value="logo">Most logo time first</option>
        </select>
        {data.segments.some(s => s.clear != null) && (
          <label style={{ ...dim, display: 'flex', alignItems: 'center', gap: 8 }}>
            <input type="checkbox" checked={clearOnly} onChange={e => filter(() => setClearOnly(e.target.checked))} style={{ width: 16, height: 16 }} />
            Only clips with a clearly visible logo
          </label>
        )}
        <span style={{ ...dim, marginLeft: 'auto' }}>
          {data.stored} of {data.segments.length} clips stored{pending > 0 ? `, ${pending} being made` : ''}
        </span>
        {left > pending && data.videoStored && <button style={button} onClick={storeAll}>Store the rest</button>}
      </div>
      {error && <div role="alert" style={{ ...box, padding: '10px 14px', marginBottom: 14 }}>{error}</div>}
      {!data.videoStored && left > 0 && (
        <p style={{ ...dim, margin: '0 0 14px' }}>The uploaded video is no longer stored, so missing clips cannot be made.</p>
      )}

      {open && <Player analysisId={analysisId} seg={open} hasPrev={at > 0} hasNext={at >= 0 && at < shown.length - 1}
        onStep={by => openSegment(shown[at + by])} />}

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))', gap: 14 }}>
        {shown.slice(current * PAGE, (current + 1) * PAGE).map(s => (
          <Card key={s.id} analysisId={analysisId} seg={s} active={s.id === openId} thumbs={data.videoStored} onOpen={() => openSegment(s)} />
        ))}
      </div>
      {!shown.length && <div style={{ ...box, ...dim, padding: 20 }}>No clip matches these filters.</div>}
      {pages > 1 && (
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 14, marginTop: 16 }}>
          <button style={{ ...button, opacity: current ? 1 : 0.4 }} disabled={!current} onClick={() => setPage(current - 1)}>Earlier clips</button>
          <span style={dim}>Page {current + 1} of {pages}</span>
          <button style={{ ...button, opacity: current < pages - 1 ? 1 : 0.4 }} disabled={current >= pages - 1} onClick={() => setPage(current + 1)}>Later clips</button>
        </div>
      )}
      <p style={{ ...dim, marginTop: 14 }}>
        Boxes show everything the detector finds, including logos on opponents. The brands and seconds listed count only
        what the analysis kept for the target team.
      </p>
    </div>
  )
}
