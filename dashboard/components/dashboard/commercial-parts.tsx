'use client'

// Charts and tables of the Commercial Insights tab (design/17). One colour rule:
// the accent is this club / this season, grey is the average / last season.

import { useState } from 'react'
import { formatNumber } from '@/lib/utils'
import { Arrow, changeOf, pct, share, type Compare } from '@/components/kit/kit-map'
import type { KitMapSection, SeasonGroup, SeasonMatch } from '@/lib/types'

const US = 'var(--c-spark)'
const THEM = '#787878'
const SOFT = '#A8A8A8'                              // text on panels; --c-dim is too faint for figures
const figures: React.CSSProperties = { fontVariantNumeric: 'tabular-nums' }

export const panel: React.CSSProperties = {
  background: 'var(--c-panel)', border: '1px solid var(--c-wire)', borderRadius: 10, padding: '18px 20px',
}
export const note: React.CSSProperties = { fontSize: 12, color: SOFT, lineHeight: 1.6, margin: '10px 0 0' }
const th: React.CSSProperties = {
  padding: '8px 10px', textAlign: 'right', fontSize: 12, fontWeight: 600, color: SOFT,
  whiteSpace: 'nowrap', borderBottom: '1px solid var(--c-wire)',
}
const td: React.CSSProperties = { padding: '10px 10px', fontSize: 13, textAlign: 'right', whiteSpace: 'nowrap' }
const left: React.CSSProperties = { textAlign: 'left' }

export function signed(v: number | null | undefined): string {
  return v == null ? '—' : `${v > 0 ? '+' : ''}${v}%`
}

export function Bullets({ items, empty }: { items: string[]; empty: string }) {
  if (!items.length) return <p style={{ ...note, margin: 0 }}>{empty}</p>
  return (
    <ul style={{ margin: 0, paddingLeft: 18, listStyle: 'disc', fontSize: 13.5, lineHeight: 1.55 }}>
      {items.map(t => <li key={t} style={{ marginBottom: 6 }}>{t}</li>)}
    </ul>
  )
}

function Key({ color, shape, children }: { color: string; shape: 'bar' | 'tick' | 'dot'; children: React.ReactNode }) {
  const size = shape === 'bar' ? { width: 14, height: 8, borderRadius: 2 }
    : shape === 'tick' ? { width: 2, height: 14 } : { width: 8, height: 8, borderRadius: 4 }
  return (
    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7, fontSize: 12, color: SOFT }}>
      <span style={{ ...size, background: color }} />{children}
    </span>
  )
}

const legendRow: React.CSSProperties = { display: 'flex', flexWrap: 'wrap', gap: 18, marginBottom: 12 }

/** The same figures as the kit map, ranked. */
export function SectionTable({ sections, compare, season }: {
  sections: KitMapSection[]; compare: Compare | null; season: boolean
}) {
  const rows = [...sections].sort((a, b) => (b.sharePct ?? -1) - (a.sharePct ?? -1))
  const hasSpread = rows.some(r => r.averagePct != null)
  const average = !season && hasSpread          // in a season the share itself is the average
  const top = Math.max(1, ...rows.map(r => Math.max(r.sharePct ?? 0, r.averagePct ?? 0)))
  return (
    <div style={{ ...panel, padding: '12px 8px', overflowX: 'auto' }}>
      <table style={{ width: '100%', borderCollapse: 'collapse' }}>
        <thead>
          <tr>
            <th style={{ ...th, ...left }}>Section</th>
            <th style={{ ...th, ...left }}>Sponsor</th>
            <th style={{ ...th, ...left, width: '32%', minWidth: 190 }}>Share of kit exposure</th>
            {average && <th style={th}>Other matches: average</th>}
            {hasSpread && <th style={th}>{season ? 'Best match' : 'Max'}</th>}
            {compare && <th style={th}>{compare === 'league' ? 'Against league' : season ? 'Against last season' : 'Against average'}</th>}
            <th style={th} title="Share of the video in which a logo of this section is visible">On screen</th>
            <th style={th} title="Share of its screen time with no other kit sponsor visible">Alone on screen</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(r => {
            const change = compare ? changeOf(r, compare) : null
            return (
              <tr key={r.name} style={{ borderTop: '1px solid var(--c-wire)' }}>
                <td style={{ ...td, ...left, fontWeight: 600 }}>{r.name}</td>
                <td style={{ ...td, ...left, color: SOFT }}>{r.brands.map(b => b.name).join(', ') || 'none'}</td>
                <td style={{ ...td, ...left }}>
                  {r.seen ? (
                    <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                      <div style={{ position: 'relative', flex: 1, height: 10 }}>
                        <div style={{ height: 10, width: `${100 * (r.sharePct ?? 0) / top}%`, background: US, borderRadius: '0 4px 4px 0' }} />
                        {average && r.averagePct != null && <div title={`Average of other matches ${pct(r.averagePct)}`} style={{ position: 'absolute', top: -3, height: 16, width: 2, left: `calc(${100 * r.averagePct / top}% - 1px)`, background: 'var(--c-ink)' }} />}
                      </div>
                      <b style={{ ...figures, width: 50, textAlign: 'right' }}>{share(r)}</b>
                    </div>
                  ) : <span style={{ color: SOFT }}>{r.brands.length ? 'not seen' : 'no sponsor linked'}</span>}
                </td>
                {average && <td style={{ ...td, ...figures }}>{pct(r.averagePct)}</td>}
                {hasSpread && <td style={{ ...td, ...figures }}>{pct(r.maxPct)}</td>}
                {compare && <td style={{ ...td, padding: '4px 10px' }}>{change != null ? <span style={{ display: 'inline-block', verticalAlign: 'middle', lineHeight: 0 }}><Arrow change={change} /></span> : '—'}</td>}
                <td style={{ ...td, ...figures }}>{pct(r.onScreenPct)}</td>
                <td style={{ ...td, ...figures }}>{pct(r.soloPct)}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

function niceTop(max: number): number {
  const p = 10 ** Math.floor(Math.log10(max))
  return [1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10].map(k => k * p).find(v => v >= max) ?? 10 * p
}

/** Audience per match: this season in the accent, last season's same round in grey beside it. */
export function AudienceChart({ current, previous, average, season, previousSeason }: {
  current: SeasonMatch[]; previous: SeasonMatch[]; average: number; season: string; previousSeason: string | null
}) {
  const [hover, setHover] = useState<number | null>(null)
  const shown = current.filter(m => m.audience != null)
  const before = (m: SeasonMatch) => (m.round ? previous.find(p => p.round === m.round && p.audience != null) : undefined)
  const paired = shown.some(before)
  const top = niceTop(Math.max(average, ...shown.map(m => Math.max(m.audience!, before(m)?.audience ?? 0))))
  const W = 1000, H = 230, L = 56, R = 110, B = 28, T = 10
  const y = (v: number) => T + (H - T - B) * (1 - v / top)
  const band = (W - L - R) / shown.length
  const w = Math.min(24, band * (paired ? 0.36 : 0.6))
  const col = (x: number, v: number, fill: string) => {
    const h = y(0) - y(v), r = Math.min(4, h)
    return <path d={`M${x},${y(0)}v${-(h - r)}q0,${-r} ${r},${-r}h${w - 2 * r}q${r},0 ${r},${r}v${h - r}z`} fill={fill} />
  }
  const compact = (v: number) => new Intl.NumberFormat('en-GB', { notation: 'compact', maximumFractionDigits: 1 }).format(v)
  const h = hover != null ? shown[hover] : null
  return (
    <div style={{ ...panel, position: 'relative' }}>
      {paired && (
        <div style={legendRow}>
          <Key color={US} shape="bar">{season}</Key><Key color={THEM} shape="bar">{previousSeason}, same round</Key>
        </div>
      )}
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', display: 'block' }} role="img" aria-label="Audience by match">
        {[0, 0.5, 1].map(f => (
          <g key={f}>
            <line x1={L} x2={W - R} y1={y(top * f)} y2={y(top * f)} stroke="var(--c-wire)" />
            <text x={L - 8} y={y(top * f) + 4} textAnchor="end" fontSize={12} fill="var(--c-dim)">{compact(top * f)}</text>
          </g>
        ))}
        {shown.map((m, i) => {
          const cx = L + band * (i + 0.5), prev = before(m)
          return (
            <g key={m.analysisId} tabIndex={0} aria-label={`${m.label}: ${m.audience}`} style={{ outline: 'none' }}
              onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} onFocus={() => setHover(i)} onBlur={() => setHover(null)}>
              <rect x={cx - band / 2} y={T} width={band} height={H - T} fill={hover === i ? 'var(--c-hover)' : 'transparent'} />
              {col(paired ? cx + 1 : cx - w / 2, m.audience!, US)}
              {prev && col(cx - 1 - w, prev.audience!, THEM)}
              {(shown.length <= 30 || i % 2 === 0) && (
                <text x={cx} y={H - 8} textAnchor="middle" fontSize={12} fill="var(--c-dim)">{m.round ? `R${m.round}` : m.date.slice(5) || i + 1}</text>
              )}
            </g>
          )
        })}
        <line x1={L} x2={W - R} y1={y(average)} y2={y(average)} stroke="var(--c-ink)" strokeWidth={1.5} strokeDasharray="6 4" pointerEvents="none" />
        <text x={W - R + 8} y={y(average) + 4} fontSize={12} fill="var(--c-ink)">Average {compact(average)}</text>
      </svg>
      <div style={{ minHeight: 20, fontSize: 12.5, color: SOFT }}>
        {h ? <><b style={{ color: 'var(--c-ink)' }}>{formatNumber(h.audience!)}</b> {[h.label, h.opponent && `v ${h.opponent}`, h.date, h.channel, h.result].filter(Boolean).join(' · ')}
          {before(h) && <> · {previousSeason}: {formatNumber(before(h)!.audience!)}</>}</> : 'Hover or focus a bar for the match.'}
      </div>
    </div>
  )
}

export function GroupTable({ title, groups }: { title: string; groups: SeasonGroup[] }) {
  const n = (v: number | null) => (v == null ? '—' : formatNumber(Math.round(v)))
  const name = (g: SeasonGroup) => ({ W: 'Win', L: 'Loss', D: 'Draw' } as Record<string, string>)[g.name] ?? g.name
  return (
    <div style={{ ...panel, padding: '12px 8px', overflowX: 'auto' }}>
      <table style={{ width: '100%', borderCollapse: 'collapse' }}>
        <thead>
          <tr>
            <th style={{ ...th, ...left }}>{title}</th><th style={th}>Matches</th>
            <th style={th}>Average audience</th><th style={th}>Cumulative</th>
          </tr>
        </thead>
        <tbody>
          {groups.map(g => (
            <tr key={g.name}>
              <td style={{ ...td, ...left }}>{name(g)}</td><td style={td}>{g.matches}</td>
              <td style={td}>{n(g.averageAudience)}</td><td style={td}>{n(g.cumulativeAudience)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
