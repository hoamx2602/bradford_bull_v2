'use client'

// Draw, move and resize section boxes on a kit picture (design/19). All boxes are
// fractions of the picture, so they fit it at any size.

import { useRef, useState } from 'react'
import { MARK } from '@/components/kit/kit-map'
import type { KitSection, PictureBox } from '@/lib/types'

type Corner = 'nw' | 'ne' | 'sw' | 'se'
type Drag =
  | { kind: 'draw'; x: number; y: number }
  | { kind: 'move'; i: number; x: number; y: number; from: PictureBox }
  | { kind: 'size'; i: number; corner: Corner; from: PictureBox }

const MIN = 0.006
const clamp = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v))
const between = (x1: number, y1: number, x2: number, y2: number): PictureBox =>
  [Math.min(x1, x2), Math.min(y1, y2), Math.abs(x2 - x1), Math.abs(y2 - y1)]
const at = (b: PictureBox): React.CSSProperties =>
  ({ position: 'absolute', left: `${100 * b[0]}%`, top: `${100 * b[1]}%`, width: `${100 * b[2]}%`, height: `${100 * b[3]}%` })

export default function KitEditor({ src, sections, view, selected, drawingView, onSelect, onDraw, onBox, onRemove, onView }: {
  src: string
  sections: KitSection[]
  view: PictureBox
  selected: number | null
  drawingView: boolean              // the next drag sets the visible area instead of a section
  onSelect: (i: number | null) => void
  onDraw: (box: PictureBox) => void
  onBox: (i: number, box: PictureBox) => void
  onRemove: (i: number) => void
  onView: (box: PictureBox) => void
}) {
  const area = useRef<HTMLDivElement>(null)
  const drag = useRef<Drag | null>(null)
  const [draft, setDraft] = useState<PictureBox | null>(null)

  const point = (e: React.PointerEvent): [number, number] => {
    const r = area.current!.getBoundingClientRect()
    return [clamp((e.clientX - r.left) / r.width), clamp((e.clientY - r.top) / r.height)]
  }
  const start = (e: React.PointerEvent, d: (x: number, y: number) => Drag) => {
    if (e.button !== 0) return
    e.stopPropagation()
    area.current!.setPointerCapture(e.pointerId)
    drag.current = d(...point(e))
  }
  const move = (e: React.PointerEvent) => {
    const d = drag.current
    if (!d) return
    const [x, y] = point(e)
    if (d.kind === 'draw') setDraft(between(d.x, d.y, x, y))
    else if (d.kind === 'move') {
      const [bx, by, w, h] = d.from
      onBox(d.i, [clamp(bx + x - d.x, 0, 1 - w), clamp(by + y - d.y, 0, 1 - h), w, h])
    } else {
      const [bx, by, w, h] = d.from
      const fixedX = d.corner.endsWith('w') ? bx + w : bx, fixedY = d.corner.startsWith('n') ? by + h : by
      const next = between(fixedX, fixedY, x, y)
      if (next[2] >= MIN && next[3] >= MIN) onBox(d.i, next)
    }
  }
  const end = () => {
    const d = drag.current
    drag.current = null
    if (d?.kind !== 'draw') return
    setDraft(null)
    if (!draft || draft[2] < MIN || draft[3] < MIN) onSelect(null)     // a click on nothing
    else if (drawingView) onView(draft)
    else onDraw(draft)
  }
  const key = (e: React.KeyboardEvent, i: number) => {
    const step = e.shiftKey ? 0.01 : 0.002
    const by = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key]
    const [x, y, w, h] = sections[i].box
    if (by) { e.preventDefault(); onBox(i, [clamp(x + by[0], 0, 1 - w), clamp(y + by[1], 0, 1 - h), w, h]) }
    if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); onRemove(i) }
  }

  return (
    <div ref={area} onPointerDown={e => start(e, (x, y) => ({ kind: 'draw', x, y }))} onPointerMove={move} onPointerUp={end} onPointerCancel={end}
      style={{ position: 'relative', cursor: 'crosshair', touchAction: 'none', userSelect: 'none', borderRadius: 8, overflow: 'hidden', background: '#101418' }}>
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={src} alt="Kit, front and back" draggable={false} style={{ width: '100%', display: 'block' }} />
      <div style={{ ...at(view), boxShadow: '0 0 0 4000px rgba(0,0,0,0.6)', outline: `1px ${drawingView ? 'dashed' : 'solid'} rgba(255,255,255,0.5)`, pointerEvents: 'none' }} />
      {sections.map((s, i) => {
        const on = selected === i
        return (
          <div key={i} role="button" tabIndex={0} aria-label={`Section ${s.name}`} aria-pressed={on}
            onPointerDown={e => { if (drawingView) return; onSelect(i); start(e, (x, y) => ({ kind: 'move', i, x, y, from: s.box })) }}
            onKeyDown={e => key(e, i)} onFocus={() => { if (!drag.current) onSelect(i) }}
            style={{
              ...at(s.box), outline: 'none', cursor: drawingView ? 'crosshair' : 'move', border: `2px ${on ? 'solid' : 'dashed'} ${on ? '#fff' : MARK}`,
              background: on ? 'rgba(255,79,216,0.35)' : 'rgba(255,79,216,0.18)', zIndex: on ? 2 : 1,
            }}>
            {on && (
              <div style={{ position: 'absolute', left: -2, ...(s.box[1] > 0.04 ? { bottom: '100%' } : { top: '100%' }), background: '#fff', color: '#111', fontSize: 11.5, fontWeight: 700, padding: '1px 6px', whiteSpace: 'nowrap', pointerEvents: 'none' }}>{s.name || 'New section'}</div>
            )}
            {on && (['nw', 'ne', 'sw', 'se'] as Corner[]).map(c => (
              <span key={c} onPointerDown={e => start(e, () => ({ kind: 'size', i, corner: c, from: s.box }))}
                style={{
                  position: 'absolute', width: 12, height: 12, background: '#fff', border: `2px solid ${MARK}`, cursor: c === 'nw' || c === 'se' ? 'nwse-resize' : 'nesw-resize',
                  [c.startsWith('n') ? 'top' : 'bottom']: -7, [c.endsWith('w') ? 'left' : 'right']: -7,
                }} />
            ))}
          </div>
        )
      })}
      {draft && <div style={{ ...at(draft), border: `2px solid ${drawingView ? '#fff' : MARK}`, background: 'rgba(255,255,255,0.12)', pointerEvents: 'none', zIndex: 3 }} />}
    </div>
  )
}
