'use client'

// Match details the video does not carry (design/17): on the upload form and, for
// matches already analysed, in the Commercial Insights tab.

import type { MatchInfo } from '@/lib/types'

const COMPETITIONS = ['Super League', 'Challenge Cup', 'Championship', 'Friendly']
const CHANNELS = ['Sky Sports', 'BBC', 'SuperLeague+']

const label: React.CSSProperties = { display: 'block', fontSize: 12, color: 'var(--c-dim)', marginBottom: 4 }

export default function MatchInfoFields({ value, onChange }: {
  value: MatchInfo
  onChange: (next: MatchInfo) => void
}) {
  const set = (key: keyof MatchInfo, v: string) => onChange({ ...value, [key]: v || undefined })
  const text = (key: 'competition' | 'channel' | 'opponent' | 'round' | 'season', name: string, placeholder: string, list?: string) => (
    <label>
      <span style={label}>{name}</span>
      <input type="text" list={list} placeholder={placeholder} value={value[key] ?? ''} onChange={e => set(key, e.target.value)} />
    </label>
  )
  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: 12 }}>
      {text('competition', 'Competition', 'Super League', 'mi-competitions')}
      <label>
        <span style={label}>Match date</span>
        <input type="date" style={{ colorScheme: 'dark' }} value={value.matchDate ?? ''} onChange={e => set('matchDate', e.target.value)} />
      </label>
      {text('season', 'Season', value.matchDate?.slice(0, 4) || 'year of the match')}
      {text('round', 'Round', 'e.g. 12')}
      {text('opponent', 'Opponent', 'e.g. Leeds Rhinos')}
      {text('channel', 'Channel', 'Sky Sports', 'mi-channels')}
      <label>
        <span style={label}>Result for Bradford</span>
        <select value={value.result ?? ''} onChange={e => set('result', e.target.value)}>
          <option value="">Not entered</option>
          <option value="W">Win</option>
          <option value="L">Loss</option>
          <option value="D">Draw</option>
        </select>
      </label>
      <datalist id="mi-competitions">{COMPETITIONS.map(c => <option key={c} value={c} />)}</datalist>
      <datalist id="mi-channels">{CHANNELS.map(c => <option key={c} value={c} />)}</datalist>
    </div>
  )
}
