'use client'

// Small controls shared by the dashboard tabs: a chart card with its own filters,
// the period filter, ranked bars and a pager.

import { periodOptions } from '@/lib/portfolio'
import type { MatchEntry } from '@/lib/types'

export const panel: React.CSSProperties = { background: 'var(--c-panel)', border: '1px solid var(--c-wire)', borderRadius: 10 }
export const button: React.CSSProperties = {
  fontSize: 12.5, fontWeight: 600, padding: '8px 14px', borderRadius: 7, cursor: 'pointer',
  border: '1px solid var(--c-wire)', background: 'transparent', color: 'var(--c-ink)',
}
export const primary: React.CSSProperties = { ...button, background: 'var(--c-spark)', borderColor: 'var(--c-spark)', color: '#000', fontWeight: 700 }
export const dim: React.CSSProperties = { fontSize: 12.5, color: 'var(--c-dim)' }
export const th: React.CSSProperties = {
  textAlign: 'left', padding: '10px 14px', fontSize: 10.5, fontWeight: 600, letterSpacing: '0.07em',
  textTransform: 'uppercase', color: 'var(--c-dim)', whiteSpace: 'nowrap',
}
export const td: React.CSSProperties = { padding: '10px 14px', fontSize: 13, borderTop: '1px solid var(--c-wire)' }

export function ChartCard({ title, note, controls, children }: {
  title: string; note?: string; controls?: React.ReactNode; children: React.ReactNode
}) {
  return (
    <section style={{ ...panel, padding: '16px 18px', marginBottom: 20 }}>
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 10, marginBottom: 14 }}>
        <div style={{ marginRight: 'auto' }}>
          <h3 style={{ fontSize: 14.5, fontWeight: 700, margin: 0 }}>{title}</h3>
          {note && <div style={{ ...dim, fontSize: 12, marginTop: 3 }}>{note}</div>}
        </div>
        {controls}
      </div>
      {children}
    </section>
  )
}

export function Pick<T extends string>({ label, value, onChange, options, width = 160 }: {
  label: string; value: T; onChange: (v: T) => void; options: [T, string][]; width?: number
}) {
  return (
    <select aria-label={label} title={label} value={value} onChange={e => onChange(e.target.value as T)}
      style={{ width, maxWidth: '100%', fontSize: 12.5, padding: '6px 28px 6px 10px' }}>
      {options.map(([id, text]) => <option key={id} value={id}>{text}</option>)}
    </select>
  )
}

export function PeriodSelect({ matches, value, onChange }: { matches: MatchEntry[]; value: string; onChange: (v: string) => void }) {
  return (
    <select aria-label="Period" title="Period" value={value} onChange={e => onChange(e.target.value)}
      style={{ width: 170, maxWidth: '100%', fontSize: 12.5, padding: '6px 28px 6px 10px' }}>
      <option value="all">All time</option>
      {periodOptions(matches).map(g => (
        <optgroup key={g.label} label={g.label}>
          {g.options.map(o => <option key={o.value} value={o.value}>{o.label}</option>)}
        </optgroup>
      ))}
    </select>
  )
}

export interface Bar { key: string; label: string; value: number; text: string; sub?: string }

/** Horizontal bars of one measure, longest first, in one hue. */
export function RankBars({ bars, onClick }: { bars: Bar[]; onClick?: (key: string) => void }) {
  const max = Math.max(1e-9, ...bars.map(b => b.value))
  if (!bars.length) return <div style={dim}>Nothing in this period.</div>
  return (
    <div>
      {bars.map(b => (
        <div key={b.key} onClick={onClick && (() => onClick(b.key))} title={`${b.label}: ${b.text}`}
          style={{ display: 'grid', gridTemplateColumns: 'minmax(90px, 190px) 1fr auto', alignItems: 'center', gap: 12, padding: '6px 0', cursor: onClick ? 'pointer' : 'default' }}>
          <div style={{ minWidth: 0 }}>
            <div style={{ fontSize: 12.5, fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{b.label}</div>
            {b.sub && <div style={{ fontSize: 11, color: 'var(--c-dim)' }}>{b.sub}</div>}
          </div>
          <div style={{ height: 9 }}>
            <div style={{ width: `${(100 * b.value) / max}%`, minWidth: b.value > 0 ? 3 : 0, height: '100%', background: 'var(--c-spark)', borderRadius: '0 4px 4px 0' }} />
          </div>
          <div className="num" style={{ fontSize: 12.5, fontWeight: 600, minWidth: 84, textAlign: 'right' }}>{b.text}</div>
        </div>
      ))}
    </div>
  )
}

export function Pager({ page, pages, onPage }: { page: number; pages: number; onPage: (p: number) => void }) {
  if (pages < 2) return null
  return (
    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 14, marginTop: 14 }}>
      <button style={{ ...button, opacity: page ? 1 : 0.4 }} disabled={!page} onClick={() => onPage(page - 1)}>Previous page</button>
      <span style={dim}>Page {page + 1} of {pages}</span>
      <button style={{ ...button, opacity: page < pages - 1 ? 1 : 0.4 }} disabled={page >= pages - 1} onClick={() => onPage(page + 1)}>Next page</button>
    </div>
  )
}
