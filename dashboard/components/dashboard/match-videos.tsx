'use client'

// Match Videos tab: find a match (search with suggestions), see its headline
// figures, and open the full analytics only when asked.

import { useEffect, useMemo, useRef, useState } from 'react'
import MatchAnalytics from '@/components/dashboard/match-analytics'
import { KpiCard } from '@/components/dashboard/ui'
import { Pick, button, dim, panel, primary } from '@/components/dashboard/controls'
import { reportUrl } from '@/lib/api'
import { matchDay } from '@/lib/portfolio'
import { useShareOnly } from '@/lib/prefs'
import { filterMatches, formatCurrency, formatDate, formatNumber, formatSeconds, currencyOf } from '@/lib/utils'
import type { MatchEntry } from '@/lib/types'

export type VideoSort = 'date' | 'emv' | 'duration'
const SUGGEST = 8
const SORTS: Record<VideoSort, (a: MatchEntry, b: MatchEntry) => number> = {
  date: (a, b) => matchDay(b).localeCompare(matchDay(a)) || b.date.localeCompare(a.date),
  emv: (a, b) => b.totalEmv - a.totalEmv,
  duration: (a, b) => b.durationSeconds - a.durationSeconds,
}
const label: React.CSSProperties = { display: 'block', fontSize: 10, fontWeight: 600, letterSpacing: '0.08em', textTransform: 'uppercase', color: 'var(--c-dim)', marginBottom: 5 }

function Finder({ matches, onPick }: { matches: MatchEntry[]; onPick: (id: string) => void }) {
  const share = useShareOnly()
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const [from, setFrom] = useState('')
  const [to, setTo] = useState('')
  const [sort, setSort] = useState<VideoSort>('date')
  const [limit, setLimit] = useState(SUGGEST)
  const root = useRef<HTMLDivElement>(null)
  const found = useMemo(() => [...filterMatches(matches, query, from, to)].sort(SORTS[sort]), [matches, query, from, to, sort])

  useEffect(() => {
    if (!open) return
    const away = (e: MouseEvent) => { if (!root.current?.contains(e.target as Node)) setOpen(false) }
    const escape = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    document.addEventListener('mousedown', away); document.addEventListener('keydown', escape)
    return () => { document.removeEventListener('mousedown', away); document.removeEventListener('keydown', escape) }
  }, [open])

  const pick = (id: string) => { onPick(id); setOpen(false); setQuery('') }
  return (
    <div ref={root} style={{ ...panel, padding: '14px 16px', marginBottom: 22 }}>
      <div style={{ display: 'flex', gap: 14, alignItems: 'flex-end', flexWrap: 'wrap' }}>
        <div style={{ flex: 1, minWidth: 240 }}>
          <span style={label}>Match</span>
          {open
            ? <input autoFocus type="text" aria-label="Search matches" placeholder="Type a match or file name, or pick one below"
                value={query} onChange={e => { setQuery(e.target.value); setLimit(SUGGEST) }}
                onKeyDown={e => { if (e.key === 'Enter' && found[0]) pick(found[0].id) }} />
            : <button onClick={() => { setOpen(true); setLimit(SUGGEST) }} style={{ ...button, width: '100%', textAlign: 'left', color: 'var(--c-dim)' }}>Search for a match…</button>}
        </div>
        <div><span style={label}>From</span><input type="date" aria-label="From" value={from} onChange={e => setFrom(e.target.value)} onFocus={() => setOpen(true)} /></div>
        <div><span style={label}>To</span><input type="date" aria-label="To" value={to} onChange={e => setTo(e.target.value)} onFocus={() => setOpen(true)} /></div>
        <div>
          <span style={label}>Sort by</span>
          <Pick label="Sort by" value={sort} onChange={setSort} options={[['date', 'Newest first'], ['emv', 'Highest EMV'], ['duration', 'Longest']]} />
        </div>
      </div>
      {open && (
        <div style={{ marginTop: 12, borderTop: '1px solid var(--c-wire)' }}>
          <div style={{ ...dim, fontSize: 11.5, padding: '10px 4px 4px' }}>
            {query || from || to ? `${found.length} found` : 'Suggestions'}
          </div>
          <div style={{ maxHeight: 380, overflowY: 'auto' }}>
            {found.slice(0, limit).map(m => (
              <button key={m.id} onClick={() => pick(m.id)}
                style={{ display: 'flex', gap: 14, alignItems: 'center', width: '100%', textAlign: 'left', padding: '9px 10px', borderRadius: 7, border: 'none', background: 'transparent', color: 'var(--c-ink)', cursor: 'pointer' }}
                onMouseEnter={e => { e.currentTarget.style.background = 'var(--c-hover)' }}
                onMouseLeave={e => { e.currentTarget.style.background = 'transparent' }}>
                <span style={{ flex: 1, minWidth: 0, fontSize: 13, fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{m.eventName}</span>
                <span className="num" style={{ ...dim, width: 90 }}>{matchDay(m)}</span>
                <span className="num" style={{ ...dim, width: 76, textAlign: 'right' }}>{formatSeconds(m.durationSeconds)}</span>
                {!share && <span className="num" style={{ ...dim, width: 84, textAlign: 'right' }}>{formatCurrency(m.totalEmv, currencyOf([m.result]))}</span>}
              </button>
            ))}
            {!found.length && <div style={{ ...dim, padding: '10px' }}>No match found.</div>}
          </div>
          {found.length > limit && <button style={{ ...button, marginTop: 8 }} onClick={() => setLimit(limit + 20)}>Show more ({found.length - limit} left)</button>}
        </div>
      )}
    </div>
  )
}

function Title({ match, onRename }: { match: MatchEntry; onRename: (id: string, name: string) => Promise<void> }) {
  const [draft, setDraft] = useState<string | null>(null)
  const [error, setError] = useState('')
  const save = async () => {
    try {
      if (draft?.trim()) await onRename(match.id, draft)
      setDraft(null); setError('')
    } catch (e) { setError(e instanceof Error ? e.message : 'Could not save') }
  }
  if (draft != null) {
    return (
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 10, marginBottom: 6 }}>
        <input autoFocus aria-label="Match name" value={draft} onChange={e => setDraft(e.target.value)} style={{ width: 360 }}
          onKeyDown={e => { if (e.key === 'Enter') save(); if (e.key === 'Escape') setDraft(null) }} />
        <button style={primary} onClick={save}>Save</button>
        <button style={button} onClick={() => setDraft(null)}>Cancel</button>
        {error && <span role="alert" style={{ ...dim, color: '#e08585' }}>{error}</span>}
      </div>
    )
  }
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 6 }}>
      <h2 style={{ fontSize: 19, fontWeight: 700, margin: 0 }}>{match.eventName}</h2>
      <button style={{ ...button, fontSize: 11.5, padding: '3px 10px' }} onClick={() => setDraft(match.eventName)}>Rename</button>
    </div>
  )
}

function Summary({ match }: { match: MatchEntry }) {
  const share = useShareOnly()
  const r = match.result
  const exposure = r.logos.reduce((s, l) => s + l.totalExposureSeconds, 0)
  const top = [...r.logos].sort((a, b) => b.qualityExposureSeconds - a.qualityExposureSeconds)[0]
  const emv = formatCurrency(r.totalEmvUsd, currencyOf([r]))
  return (
    <div style={{ display: 'grid', gridTemplateColumns: `repeat(auto-fit, minmax(${r.metadata.qiPct != null ? 250 : 190}px, 1fr))`, gap: 12, marginBottom: 16 }}>
      <KpiCard label="Total detections" value={match.detections != null ? formatNumber(match.detections) : '—'}
        sub={match.detections != null ? 'Logo boxes on the sampled frames' : 'Not recorded for this analysis'} />
      <KpiCard label="Unique logos" value={String(r.logos.length)} sub="Brands seen" />
      <KpiCard label="Total exposure time" value={formatSeconds(exposure)} sub="All brands added up" />
      <KpiCard label="Top logo" value={top?.name ?? '—'} sub={top ? `${formatSeconds(top.totalExposureSeconds)} on screen` : undefined} />
      {r.metadata.qiPct != null && r.metadata.fullMediaValue != null && (
        <>
          {!share && <KpiCard label="100% media value" value={formatCurrency(r.metadata.fullMediaValue, currencyOf([r]))} sub="All time on screen, faint logos included" />}
          <KpiCard label="QI score" value={`${r.metadata.qiPct}%`} sub="Average quality of the logo time" />
        </>
      )}
      {!share && <KpiCard label={r.metadata.valuationMethod === 'qi' ? 'EMV (QI)' : 'EMV'} value={r.metadata.valuationUnavailable ? '—' : emv} accent
        sub={r.metadata.valuationUnavailable ? 'Too old to score with QI' : `${formatNumber(r.metadata.audienceSize)} viewers, CPM ${r.metadata.cpmBase}`} />}
    </div>
  )
}

export default function MatchVideos({ matches, selectedId, onSelect, onRename, usingBackend }: {
  matches: MatchEntry[]; selectedId: string | null; usingBackend: boolean
  onSelect: (id: string) => void; onRename: (id: string, name: string) => Promise<void>
}) {
  const match = matches.find(m => m.id === selectedId) ?? null
  const [full, setFull] = useState<string | null>(null)     // the match whose analytics are open
  return (
    <div>
      <Finder matches={matches} onPick={onSelect} />
      {!match && <div style={{ ...panel, ...dim, padding: '40px 20px', textAlign: 'center' }}>Search and choose a match to see its figures.</div>}
      {match && (
        <>
          <div style={{ marginBottom: 14 }}>
            <Title key={match.id} match={match} onRename={onRename} />
            <div style={dim}>
              {formatDate(matchDay(match))}, {formatSeconds(match.durationSeconds)} of video, {match.videoName}
            </div>
            {(match.result.health ?? []).filter(f => f.level === 'red').map(f => (
              <div key={f.code} role="alert" style={{ ...panel, padding: '8px 12px', marginTop: 10, fontSize: 12.5 }}>Check before use: {f.message}</div>
            ))}
          </div>
          <Summary match={match} />
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, marginBottom: 18 }}>
            <button style={full === match.id ? button : primary} onClick={() => setFull(full === match.id ? null : match.id)}>
              {full === match.id ? 'Hide full analytics' : 'View Full Analytics'}
            </button>
            {usingBackend
              ? <a style={{ ...button, textDecoration: 'none' }} href={reportUrl(match.result.id)} download>Export report (Excel)</a>
              : <button style={{ ...button, opacity: 0.4 }} disabled title="Needs the analysis backend">Export report (Excel)</button>}
          </div>
          {full === match.id && <MatchAnalytics key={match.id} match={match} usingBackend={usingBackend} />}
        </>
      )}
    </div>
  )
}
