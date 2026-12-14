'use client'

// Hidden page to clear test uploads: nothing on the site links here.

import { useCallback, useEffect, useMemo, useState } from 'react'
import Nav from '@/components/nav'
import { button, dim, panel, td, th } from '@/components/dashboard/controls'
import { deleteVideos, getStoredVideos } from '@/lib/api'
import { formatNumber, formatSeconds } from '@/lib/utils'
import type { StoredVideo } from '@/lib/types'

const FULL_MATCH_SECONDS = 3600
const RED = '#ff6b6b'

const size = (bytes: number) => bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB`
  : bytes >= 1e6 ? `${(bytes / 1e6).toFixed(0)} MB` : bytes ? `${Math.ceil(bytes / 1e3)} KB` : '0'

type Show = 'all' | 'short' | 'repeat' | 'empty'

/** Older runs of a file that was analysed again (the newest run is not one). */
function repeats(videos: StoredVideo[]): Set<string> {
  const seen = new Set<string>()
  const older = new Set<string>()
  for (const v of [...videos].sort((a, b) => b.analyzedAt.localeCompare(a.analyzedAt))) {
    if (seen.has(v.videoName)) older.add(v.id)
    seen.add(v.videoName)
  }
  return older
}

export default function EditVideosPage() {
  const [videos, setVideos] = useState<StoredVideo[] | null>(null)
  const [chosen, setChosen] = useState<Set<string>>(new Set())
  const [query, setQuery] = useState('')
  const [show, setShow] = useState<Show>('all')
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')

  const load = useCallback(async () => {
    try { setVideos(await getStoredVideos()) }
    catch (e) { setError(e instanceof Error ? e.message : 'Could not load the videos') }
  }, [])
  useEffect(() => { load() }, [load])

  const older = useMemo(() => repeats(videos ?? []), [videos])
  const shown = useMemo(() => (videos ?? []).filter(v => {
    if (show === 'short' && v.durationSeconds >= FULL_MATCH_SECONDS) return false
    if (show === 'repeat' && !older.has(v.id)) return false
    if (show === 'empty' && v.detections !== 0 && v.detections !== null) return false
    return `${v.eventName} ${v.videoName}`.toLowerCase().includes(query.trim().toLowerCase())
  }), [videos, older, show, query])

  // Only what is on screen can be deleted: a filter never hides a chosen video.
  const selected = shown.filter(v => chosen.has(v.id))
  const bytes = selected.reduce((s, v) => s + v.bytes, 0)
  const allShown = shown.length > 0 && selected.length === shown.length
  const toggle = (id: string) => setChosen(prev => {
    const next = new Set(prev)
    if (next.has(id)) next.delete(id); else next.add(id)
    return next
  })

  const remove = async () => {
    const names = selected.slice(0, 8).map(v => `• ${v.eventName}`).join('\n')
    const more = selected.length > 8 ? `\n…and ${selected.length - 8} more` : ''
    if (!window.confirm(`Delete ${selected.length} video(s) for good (${size(bytes)})?\n\n${names}${more}\n\nResults, uploaded video and clips are removed. This cannot be undone.`)) return
    setBusy(true); setError(''); setMessage('')
    try {
      const r = await deleteVideos(selected.map(v => v.id))
      setMessage(`Deleted ${r.deleted.length} video(s), freed ${size(r.freedBytes)}.`)
      setError(r.problems.map(p => `${videos?.find(v => v.id === p.id)?.eventName ?? p.id}: ${p.reason}`).join(' '))
      setChosen(new Set())
      await load()
    } catch (e) { setError(e instanceof Error ? e.message : 'Delete failed') }
    finally { setBusy(false) }
  }

  return (
    <div style={{ minHeight: '100vh' }}>
      <Nav />
      <div style={{ maxWidth: 1180, margin: '0 auto', padding: '32px 24px 64px' }}>
        <h1 style={{ fontSize: 24, fontWeight: 700, margin: '0 0 6px' }}>Delete videos</h1>
        <p style={{ ...dim, margin: '0 0 20px' }}>Removes the results and every stored file of a video. There is no undo.</p>

        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 12, marginBottom: 14 }}>
          <input type="text" aria-label="Search" placeholder="Search name or file" value={query} onChange={e => setQuery(e.target.value)} style={{ width: 300 }} />
          <select aria-label="Show" value={show} onChange={e => setShow(e.target.value as Show)} style={{ width: 250 }}>
            <option value="all">All videos</option>
            <option value="short">Shorter than a full match</option>
            <option value="repeat">Older runs of the same file</option>
            <option value="empty">No detections recorded</option>
          </select>
          <span style={{ ...dim, marginLeft: 'auto' }}>
            {selected.length} of {shown.length} selected{selected.length ? `, ${size(bytes)}` : ''}
          </span>
          <button style={{ ...button, borderColor: RED, color: RED, opacity: selected.length && !busy ? 1 : 0.4 }}
            disabled={!selected.length || busy} onClick={remove}>
            {busy ? 'Deleting…' : 'Delete selected'}
          </button>
        </div>

        {message && <div role="status" style={{ ...panel, padding: '10px 14px', marginBottom: 12, fontSize: 13 }}>{message}</div>}
        {error && <div role="alert" style={{ ...panel, padding: '10px 14px', marginBottom: 12, fontSize: 13, borderColor: RED }}>{error}</div>}

        <div style={{ ...panel, overflowX: 'auto' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse' }}>
            <thead><tr>
              <th style={{ ...th, width: 36 }}>
                <input type="checkbox" aria-label="Select all shown" checked={allShown} style={{ width: 16, height: 16 }}
                  onChange={() => setChosen(allShown ? new Set() : new Set(shown.map(v => v.id)))} />
              </th>
              {['Video', 'Analysed', 'Length', 'Detections', 'Disk space'].map(h => <th key={h} style={th}>{h}</th>)}
            </tr></thead>
            <tbody>
              {shown.map(v => (
                <tr key={v.id} onClick={() => toggle(v.id)} style={{ cursor: 'pointer', background: chosen.has(v.id) ? 'var(--c-hover)' : 'transparent' }}>
                  <td style={td}>
                    <input type="checkbox" aria-label={`Select ${v.eventName}`} checked={chosen.has(v.id)} style={{ width: 16, height: 16 }}
                      onClick={e => e.stopPropagation()} onChange={() => toggle(v.id)} />
                  </td>
                  <td style={{ ...td, maxWidth: 460 }}>
                    <div style={{ fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{v.eventName}</div>
                    <div style={{ ...dim, fontSize: 11.5, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{v.videoName}</div>
                  </td>
                  <td className="num" style={td}>{v.analyzedAt.slice(0, 10)}</td>
                  <td className="num" style={td}>{formatSeconds(v.durationSeconds)}</td>
                  <td className="num" style={td}>{v.detections != null ? formatNumber(v.detections) : '—'}</td>
                  <td className="num" style={td}>{size(v.bytes)}{!v.hasVideo && <div style={{ ...dim, fontSize: 11 }}>video already gone</div>}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {!videos && !error && <div style={{ ...dim, padding: 20 }}>Loading…</div>}
          {videos && !shown.length && <div style={{ ...dim, padding: 20 }}>No video matches.</div>}
        </div>
      </div>
    </div>
  )
}
