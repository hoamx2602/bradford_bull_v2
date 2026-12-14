'use client'

// Settings: how money is computed from exposure (design/20).

import { useEffect, useState } from 'react'
import { getValuationMethod, saveValuationMethod, type ValuationMethod } from '@/lib/api'

const METHODS: { id: ValuationMethod; name: string; text: string }[] = [
  { id: 'visibility', name: 'Visibility-weighted', text: 'Size × position × model confidence, very faint detections cut off. The method used so far.' },
  { id: 'qi', name: 'QI (LogoLens)', text: 'A 0–100% quality score from size, position, clarity, other sponsors on screen and duration, applied to the full media value. Our own weights: not Nielsen\'s or Relo\'s, and not calibrated against them.' },
]

export default function ValuationMethodPicker() {
  const [method, setMethod] = useState<ValuationMethod | null>(null)
  const [state, setState] = useState('')
  useEffect(() => { getValuationMethod().then(setMethod).catch(e => setState(e.message)) }, [])

  const choose = async (next: ValuationMethod) => {
    setState('Saving…')
    try { setMethod(await saveValuationMethod(next)); setState('Saved. Every page and report now uses it, old matches included.') }
    catch (e) { setState(e instanceof Error ? e.message : 'Could not save') }
  }

  return (
    <div role="radiogroup" aria-label="Valuation method">
      {METHODS.map(m => (
        <label key={m.id} style={{ display: 'flex', gap: 12, alignItems: 'flex-start', padding: '12px 14px', marginBottom: 8, cursor: 'pointer', borderRadius: 10, background: 'var(--c-panel)', border: `1px solid ${method === m.id ? 'var(--c-spark)' : 'var(--c-wire)'}` }}>
          <input type="radio" name="valuation" checked={method === m.id} onChange={() => choose(m.id)} style={{ width: 16, height: 16, marginTop: 2 }} />
          <span>
            <span style={{ display: 'block', fontSize: 13.5, fontWeight: 700 }}>{m.name}</span>
            <span style={{ fontSize: 12.5, color: 'var(--c-dim)' }}>{m.text}</span>
          </span>
        </label>
      ))}
      <div role="status" style={{ fontSize: 12.5, color: 'var(--c-dim)' }}>{state}</div>
    </div>
  )
}
