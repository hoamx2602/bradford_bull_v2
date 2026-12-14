'use client'

// The kit picture with a card per section (design/19): share of kit exposure, and
// an arrow against the other matches or the league. Boxes come from Kit Setup.

import { useEffect, useRef, useState } from 'react'
import { kitPictureUrl } from '@/lib/api'
import type { KitMap as KitMapData, KitMapSection } from '@/lib/types'

export type Compare = 'matches' | 'league'

export const MARK = '#FF4FD8'                       // readable on every colour of the kits
const CARD = { w: 208, h: 76, gap: 8 }
const GUTTER = 26
const UP = '#35C9A5', DOWN = '#FF7A85'

export const pct = (v: number | null | undefined) => (v == null ? '—' : `${v.toFixed(1)}%`)
/** A section that was seen never has a share of nothing, only too little to print. */
export const share = (s: KitMapSection) => (!s.seen ? '—' : s.sharePct === 0 ? '<0.1%' : pct(s.sharePct))
export const changeOf = (s: KitMapSection, by: Compare) => (by === 'matches' ? s.changePct : s.leagueChangePct)

/** Block arrow with the change inside, as in the industry reports. */
export function Arrow({ change }: { change: number }) {
  const up = change >= 0
  return (
    <svg width={66} height={34} viewBox="0 0 66 34" role="img" aria-label={`${up ? 'up' : 'down'} ${Math.abs(change)}%`} style={{ flexShrink: 0 }}>
      <path d={up ? 'M33 0 66 12H60V34H6V12H0Z' : 'M33 34 66 22H60V0H6V22H0Z'} fill={up ? UP : DOWN} />
      <text x={33} y={up ? 25 : 17} textAnchor="middle" fontSize={13} fontWeight={700} fill="#06110E">{up ? '+' : ''}{change}%</text>
    </svg>
  )
}

function Card({ s, compare, season, active, style, onHover }: {
  s: KitMapSection; compare: Compare; season: boolean; active: boolean; style: React.CSSProperties; onHover: (on: boolean) => void
}) {
  const change = changeOf(s, compare)
  const detail = !s.brands.length ? 'no sponsor linked' : !s.seen ? 'not seen in this footage'
    : season ? `Best match ${pct(s.maxPct)}` : s.averagePct != null ? `Avg ${pct(s.averagePct)}, max ${pct(s.maxPct)}` : `On screen ${pct(s.onScreenPct)}`
  return (
    <div tabIndex={0} onMouseEnter={() => onHover(true)} onMouseLeave={() => onHover(false)} onFocus={() => onHover(true)} onBlur={() => onHover(false)}
      title={s.brands.map(b => b.name).join(', ')}
      style={{
        boxSizing: 'border-box', height: CARD.h, padding: '7px 10px', borderRadius: 4, outline: 'none', color: '#fff', lineHeight: 1.25,
        background: active ? '#1B4FC4' : '#123A94', border: `2px solid ${active ? '#fff' : '#35B9B3'}`, ...style,
      }}>
      <div style={{ fontSize: 13, fontWeight: 700, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>{s.name}</div>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
        <div style={{ minWidth: 0 }}>
          <div style={{ fontSize: 20, fontWeight: 700, fontVariantNumeric: 'tabular-nums' }}>{share(s)}</div>
          <div style={{ fontSize: 11, color: '#D3E0FF', whiteSpace: 'nowrap' }}>{detail}</div>
        </div>
        {change != null && <div style={{ lineHeight: 0, marginRight: -4 }}><Arrow change={change} /></div>}
      </div>
    </div>
  )
}

interface Placed { s: KitMapSection; i: number; x: number; y: number; bx: number; by: number; bw: number; bh: number; side: 'left' | 'right' | 'top' | 'bottom' }

/** Stack cards next to their boxes without overlap. */
function stack(items: Placed[], height: number) {
  items.sort((a, b) => (a.by + a.bh / 2) - (b.by + b.bh / 2))
  let floor = 0
  for (const p of items) { p.y = Math.max(floor, p.by + p.bh / 2 - CARD.h / 2); floor = p.y + CARD.h + CARD.gap }
  let ceil = height
  for (const p of [...items].reverse()) { p.y = Math.min(p.y, ceil - CARD.h); ceil = p.y - CARD.gap }
}

function leader(p: Placed) {
  const cx = p.bx + p.bw / 2, cy = p.by + p.bh / 2
  if (p.side === 'left') return [p.x + CARD.w, p.y + CARD.h / 2, p.bx, cy]
  if (p.side === 'right') return [p.x, p.y + CARD.h / 2, p.bx + p.bw, cy]
  return p.side === 'top' ? [p.x + CARD.w / 2, p.y + CARD.h, cx, p.by] : [p.x + CARD.w / 2, p.y, cx, p.by + p.bh]
}

export default function KitMap({ map, compare, season }: { map: KitMapData; compare: Compare; season: boolean }) {
  const box = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(0)
  const [ratio, setRatio] = useState(3508 / 2481)     // of the whole picture, until it has loaded
  const [missing, setMissing] = useState(false)
  const [hover, setHover] = useState<number | null>(null)

  useEffect(() => {
    if (!box.current) return
    const watch = new ResizeObserver(([e]) => setWidth(e.contentRect.width))
    watch.observe(box.current)
    return () => watch.disconnect()
  }, [])

  const narrow = width < 860
  const [vx, vy, vw, vh] = map.view
  const iw = narrow ? width : width - 2 * (CARD.w + GUTTER)
  const ih = iw * vh / (vw * ratio)
  const ix = narrow ? 0 : CARD.w + GUTTER

  // Sections in the middle of the sheet (socks) get their card above or below the picture.
  const sideOf = (s: KitMapSection): Placed['side'] => {
    const cx = (s.box[0] + s.box[2] / 2 - vx) / vw, cy = (s.box[1] + s.box[3] / 2 - vy) / vh
    return cx < 0.42 ? 'left' : cx > 0.58 ? 'right' : cy < 0.5 ? 'top' : 'bottom'
  }
  const sides = map.sections.map(sideOf)
  const count = (side: Placed['side']) => sides.filter(x => x === side).length
  const column = Math.max(count('left'), count('right')) * (CARD.h + CARD.gap)
  const below = count('bottom') ? 34 : 0              // the bottom cards may cover the boots a little
  const height = narrow ? ih : Math.max(ih + below, column)
  const iy = narrow ? 0 : (height - below - ih) / 2

  const placed: Placed[] = map.sections.map((s, i) => ({
    s, i, side: sides[i], x: 0, y: 0,
    bx: ix + iw * (s.box[0] - vx) / vw, by: iy + ih * (s.box[1] - vy) / vh, bw: iw * s.box[2] / vw, bh: ih * s.box[3] / vh,
  }))
  for (const side of ['left', 'right'] as const) {
    const items = placed.filter(p => p.side === side)
    items.forEach(p => { p.x = side === 'left' ? 0 : width - CARD.w })
    stack(items, height)
  }
  for (const side of ['top', 'bottom'] as const) {
    const items = placed.filter(p => p.side === side).sort((a, b) => a.bx - b.bx)
    const total = items.length * CARD.w + (items.length - 1) * CARD.gap
    items.forEach((p, n) => { p.x = width / 2 - total / 2 + n * (CARD.w + CARD.gap); p.y = side === 'top' ? 0 : height - CARD.h })
  }
  const top = Math.max(1, ...map.sections.map(s => s.sharePct ?? 0))

  return (
    <div ref={box} style={{ width: '100%' }}>
      {width > 0 && (
        <div style={{ position: 'relative', height }}>
          <div style={{ position: 'absolute', left: ix, top: iy, width: iw, height: ih, overflow: 'hidden', borderRadius: 8, background: '#101418' }}>
            {missing ? <div style={{ display: 'grid', placeItems: 'center', height: '100%', color: 'var(--c-dim)' }}>The kit picture is missing on the backend.</div>
              // eslint-disable-next-line @next/next/no-img-element
              : <img src={kitPictureUrl(map.validFrom, map.kit)} alt={`${map.name} kit, front and back`} onError={() => setMissing(true)}
                  onLoad={e => setRatio(e.currentTarget.naturalWidth / e.currentTarget.naturalHeight)}
                  style={{ position: 'absolute', maxWidth: 'none', width: iw / vw, height: ih / vh, left: -iw * vx / vw, top: -ih * vy / vh }} />}
          </div>
          <svg width={width} height={height} style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }} aria-hidden>
            {placed.map(p => {
              const on = hover === p.i, faded = hover != null && !on
              const [x1, y1, x2, y2] = leader(p)
              return (
                <g key={p.s.name} opacity={faded ? 0.25 : 1}>
                  <rect x={p.bx} y={p.by} width={p.bw} height={p.bh} fill={MARK} fillOpacity={0.1 + 0.35 * (p.s.sharePct ?? 0) / top}
                    stroke={MARK} strokeWidth={on ? 3 : 2} strokeDasharray={on ? undefined : '6 4'} />
                  {!narrow && <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={MARK} strokeWidth={on ? 2.5 : 1.5} />}
                  {!narrow && <circle cx={x2} cy={y2} r={3.5} fill={MARK} />}
                </g>
              )
            })}
          </svg>
          {placed.map(p => (
            <div key={p.s.name} onMouseEnter={() => setHover(p.i)} onMouseLeave={() => setHover(null)}
              style={{ position: 'absolute', left: p.bx, top: p.by, width: p.bw, height: p.bh }} title={`${p.s.name}: ${share(p.s)}`} />
          ))}
          {!narrow && placed.map(p => (
            <Card key={p.s.name} s={p.s} compare={compare} season={season} active={hover === p.i} onHover={on => setHover(on ? p.i : null)}
              style={{ position: 'absolute', left: p.x, top: p.y, width: CARD.w }} />
          ))}
        </div>
      )}
      {width > 0 && narrow && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(180px, 1fr))', gap: 8, marginTop: 12 }}>
          {placed.map(p => <Card key={p.s.name} s={p.s} compare={compare} season={season} active={hover === p.i} onHover={on => setHover(on ? p.i : null)} style={{}} />)}
        </div>
      )}
    </div>
  )
}
