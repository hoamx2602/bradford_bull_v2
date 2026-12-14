'use client'

// Kit Setup (design/19): draw the sections of each kit once; every report on a
// match in that kit uses the same boxes and names.

import { useCallback, useEffect, useState } from 'react'
import Link from 'next/link'
import Nav from '@/components/nav'
import KitEditor from '@/components/kit/kit-editor'
import { getKitLayout, getKits, kitPictureUrl, resetKitLayout, saveKitLayout } from '@/lib/api'
import type { KitLayout, KitRef, KitSection, PictureBox } from '@/lib/types'

const NAMES = [
  'Jersey Front', 'Jersey Back Top', 'Jersey Back Bottom', 'Jersey Sleeve', 'Shorts Front', 'Shorts Back', 'Shorts Back Bottom',
  'Front Collar', 'Back Collar', 'Chest', 'Kit Maker', 'Left Sleeve Top', 'Left Sleeve Bottom', 'Right Sleeve', 'Socks Top', 'Socks Bottom',
]
const panel: React.CSSProperties = { background: 'var(--c-panel)', border: '1px solid var(--c-wire)', borderRadius: 10, padding: 16 }
const button: React.CSSProperties = {
  fontSize: 13, fontWeight: 600, padding: '8px 14px', borderRadius: 7, border: '1px solid var(--c-wire-s)', background: 'transparent', color: 'var(--c-ink)',
}
const primary: React.CSSProperties = { ...button, background: 'var(--c-spark)', borderColor: 'var(--c-spark)', color: '#000' }
const label: React.CSSProperties = { fontSize: 12.5, color: '#A8A8A8', display: 'block', marginBottom: 6 }
const idOf = (k: KitRef) => `${k.validFrom}/${k.kit}`

export default function KitSetupPage() {
  const [kits, setKits] = useState<KitRef[]>([])
  const [current, setCurrent] = useState<KitRef | null>(null)
  const [layout, setLayout] = useState<KitLayout | null>(null)
  const [saved, setSaved] = useState('')               // what the backend has, to know about unsaved changes
  const [selected, setSelected] = useState<number | null>(null)
  const [drawingView, setDrawingView] = useState(false)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')

  const body = (l: KitLayout) => JSON.stringify({ view: l.view, sections: l.sections })
  const dirty = layout != null && body(layout) !== saved
  const take = useCallback((l: KitLayout) => {
    setLayout(l); setSaved(JSON.stringify({ view: l.view, sections: l.sections })); setSelected(null); setDrawingView(false)
  }, [])
  const fail = (e: unknown) => setError(e instanceof Error ? e.message : 'The backend did not answer')

  useEffect(() => {
    getKits().then(r => {
      const q = new URLSearchParams(window.location.search)
      setKits(r.kits)
      setCurrent(r.kits.find(k => k.kit === q.get('kit') && k.validFrom === q.get('from')) ?? r.kits.find(k => k.kit === 'home') ?? r.kits[0] ?? null)
    }).catch(fail)
  }, [])
  useEffect(() => {
    if (!current) return
    let stale = false
    setLayout(null); setMessage(''); setError('')
    getKitLayout(current).then(l => { if (!stale) take(l) }).catch(e => { if (!stale) fail(e) })
    return () => { stale = true }
  }, [current, take])
  useEffect(() => {
    if (!dirty) return
    const warn = (e: BeforeUnloadEvent) => e.preventDefault()
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [dirty])

  const edit = (change: (s: KitSection[]) => KitSection[]) => { setMessage(''); setLayout(l => l && { ...l, sections: change(l.sections) }) }
  const patch = (i: number, p: Partial<KitSection>) => edit(all => all.map((s, n) => (n === i ? { ...s, ...p } : s)))
  const remove = (i: number) => { edit(all => all.filter((_, n) => n !== i)); setSelected(null) }
  // A position belongs to one section: ticking it here takes it from the other one.
  const toggle = (i: number, slot: string, on: boolean) => edit(all => all.map((s, n) => {
    const rest = s.slots.filter(x => x !== slot)
    return { ...s, slots: n === i && on ? [...rest, slot] : on || n === i ? rest : s.slots }
  }))
  const draw = (box: PictureBox) => {
    if (!layout) return
    edit(all => [...all, { name: '', box, slots: [] }])
    setSelected(layout.sections.length)
  }
  const save = async () => {
    if (!current || !layout) return
    const unnamed = layout.sections.findIndex(s => !s.name.trim())
    if (unnamed >= 0) { setSelected(unnamed); setError('Give every section a name before saving.'); return }
    const keys = layout.sections.map(s => s.name.trim().toLowerCase().replace(/\s+/g, ' '))
    const twice = keys.findIndex((k, i) => keys.indexOf(k) !== i)
    if (twice >= 0) { setSelected(twice); setError(`Two sections are called "${layout.sections[twice].name}". Names must differ.`); return }
    setError('')
    try { take(await saveKitLayout(current, { view: layout.view, sections: layout.sections })); setMessage('Saved. Every report on this kit now uses these sections.') }
    catch (e) { fail(e) }
  }
  const reset = async () => {
    if (!current || !window.confirm('Forget the sections you saved for this kit and go back to the original ones?')) return
    setError('')
    try { take(await resetKitLayout(current)); setMessage('Back to the original sections.') } catch (e) { fail(e) }
  }

  const sec = layout && selected != null ? layout.sections[selected] : null
  const free = layout?.placements.filter(p => !layout.sections.some(s => s.slots.includes(p.slot))) ?? []
  const brandsOf = (s: KitSection) => layout!.placements.filter(p => s.slots.includes(p.slot)).map(p => p.brandName).join(', ')

  return (
    <div style={{ minHeight: '100vh' }}>
      <Nav />
      <main style={{ maxWidth: 1360, margin: '0 auto', padding: '28px 24px 60px' }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 12, marginBottom: 6 }}>
          <h1 style={{ fontSize: 22, fontWeight: 700, margin: 0, marginRight: 'auto' }}>Kit Setup</h1>
          <select aria-label="Kit" value={current ? idOf(current) : ''} style={{ width: 250 }}
            onChange={e => { if (!dirty || window.confirm('Leave this kit without saving your changes?')) setCurrent(kits.find(k => idOf(k) === e.target.value) ?? null) }}>
            {kits.map(k => <option key={idOf(k)} value={idOf(k)}>{k.name}, {k.season}</option>)}
          </select>
          <button style={{ ...button, background: drawingView ? 'var(--c-wire-s)' : 'transparent' }} aria-pressed={drawingView} disabled={!layout}
            onClick={() => { setDrawingView(!drawingView); setSelected(null) }}>{drawingView ? 'Drag over the picture…' : 'Set visible area'}</button>
          {layout?.custom && <button style={button} onClick={reset}>Reset</button>}
          <button style={{ ...primary, opacity: dirty ? 1 : 0.45 }} disabled={!dirty} onClick={save}>Save</button>
        </div>
        <p style={{ fontSize: 13, color: '#A8A8A8', margin: '0 0 16px' }}>
          Drag on the picture to draw a section, then name it and tick the sponsors printed there. Drag a box to move it, its corners to resize it. The darkened edge is cut off in reports.
        </p>
        {error && <div role="alert" style={{ ...panel, padding: '10px 14px', marginBottom: 14, borderColor: '#FF7A85' }}>{error}</div>}
        {message && !dirty && <div role="status" style={{ ...panel, padding: '10px 14px', marginBottom: 14, borderColor: 'var(--c-spark)' }}>{message} <Link href="/dashboard?tab=commercial" style={{ color: 'var(--c-spark)' }}>See the report</Link></div>}

        {layout && current && (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 18, alignItems: 'flex-start' }}>
            <div style={{ flex: '1 1 620px', minWidth: 0 }}>
              <KitEditor src={kitPictureUrl(current.validFrom, current.kit)} sections={layout.sections} view={layout.view} selected={selected} drawingView={drawingView}
                onSelect={setSelected} onDraw={draw} onBox={(i, box) => patch(i, { box })} onRemove={remove}
                onView={view => { setMessage(''); setLayout({ ...layout, view }); setDrawingView(false) }} />
            </div>
            <div style={{ flex: '0 1 320px', minWidth: 280, display: 'grid', gap: 14 }}>
              {sec && selected != null && (
                <div style={panel}>
                  <label style={label} htmlFor="section-name">Section name</label>
                  <input id="section-name" key={selected} autoFocus={!sec.name} list="section-names" maxLength={40} value={sec.name} placeholder="Jersey Front"
                    onChange={e => patch(selected, { name: e.target.value })} style={{ width: '100%' }} />
                  <datalist id="section-names">{NAMES.filter(n => !layout.sections.some(s => s.name === n)).map(n => <option key={n} value={n} />)}</datalist>
                  <div style={{ ...label, margin: '14px 0 6px' }}>Sponsors printed in this box</div>
                  <div style={{ maxHeight: 300, overflowY: 'auto', display: 'grid', gap: 2 }}>
                    {layout.placements.map(p => {
                      const owner = layout.sections.findIndex(s => s.slots.includes(p.slot))
                      return (
                        <label key={`${p.brand}/${p.slot}`} style={{ display: 'flex', alignItems: 'center', gap: 9, fontSize: 13, padding: '3px 0', cursor: 'pointer' }}>
                          <input type="checkbox" checked={owner === selected} onChange={e => toggle(selected, p.slot, e.target.checked)} style={{ width: 16, height: 16, flexShrink: 0 }} />
                          <span>{p.brandName} <span style={{ color: '#A8A8A8', fontSize: 12 }}>{p.label}{owner >= 0 && owner !== selected ? `, now in ${layout.sections[owner].name || 'unnamed'}` : ''}</span></span>
                        </label>
                      )
                    })}
                  </div>
                  <button style={{ ...button, marginTop: 14 }} onClick={() => remove(selected)}>Delete section</button>
                </div>
              )}
              <div style={panel}>
                <div style={{ fontSize: 13, fontWeight: 700, marginBottom: 8 }}>{layout.sections.length} sections</div>
                <div style={{ display: 'grid', gap: 2 }}>
                  {layout.sections.map((s, i) => (
                    <button key={i} onClick={() => setSelected(i)} aria-pressed={selected === i}
                      style={{ textAlign: 'left', padding: '5px 8px', borderRadius: 6, border: 'none', color: 'var(--c-ink)', background: selected === i ? 'var(--c-wire-s)' : 'transparent', fontSize: 13 }}>
                      {s.name || 'New section'} <span style={{ color: '#A8A8A8', fontSize: 12 }}>{brandsOf(s) || 'no sponsor'}</span>
                    </button>
                  ))}
                </div>
                {free.length > 0 && <p style={{ fontSize: 12.5, color: '#A8A8A8', margin: '10px 0 0' }}>Not in any section: {free.map(p => `${p.brandName} (${p.label})`).join(', ')}.</p>}
              </div>
            </div>
          </div>
        )}
        {!layout && !error && <div style={{ ...panel, color: '#A8A8A8' }}>Loading…</div>}
      </main>
    </div>
  )
}
