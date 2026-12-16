'use client'

// Brand Insights tab: a searchable, ranked brand list on the left and one
// brand's figures, trend and matches on the right.

import { useState } from 'react'
import { TrendChart } from '@/components/dashboard/charts'
import { KpiCard } from '@/components/dashboard/ui'
import { ChartCard, Pager, PeriodSelect, Pick, dim, panel, td, th } from '@/components/dashboard/controls'
import { brandIn, groupMatches, inPeriod, matchDay, type Grouping } from '@/lib/portfolio'
import { aggregateBrands, formatCurrency, formatSeconds, type BrandAgg } from '@/lib/utils'
import type { MatchEntry } from '@/lib/types'
import { pct, useShareOnly } from '@/lib/prefs'

type Metric = 'emv' | 'exposure' | 'quality' | 'visibility' | 'segments'
const METRICS: [Metric, string][] = [['emv', 'EMV'], ['exposure', 'Exposure time'], ['quality', 'Quality exposure'], ['visibility', 'Average visibility'], ['segments', 'Appearances']]
const PAGE = 6

const format = (metric: Metric, v: number) => metric === 'emv' ? formatCurrency(v)
  : metric === 'visibility' ? `${Math.round(v * 100)}%` : metric === 'segments' ? String(Math.round(v)) : formatSeconds(v)
const total = (b: BrandAgg, metric: Metric) => ({
  emv: b.totalEmv, exposure: b.totalExposure, quality: b.qualityExposure, visibility: b.avgVisibility, segments: b.segmentCount,
})[metric]

function BrandList({ brands, selected, onSelect }: { brands: BrandAgg[]; selected: string; onSelect: (key: string) => void }) {
  const [query, setQuery] = useState('')
  const share = useShareOnly()
  const [sort, setSort] = useState<Metric>('emv')
  const emvSum = brands.reduce((s, b) => s + b.totalEmv, 0)
  const ranked = [...brands].sort((a, b) => total(b, sort) - total(a, sort))
  const top = Math.max(1e-9, total(ranked[0], sort))
  const shown = ranked.map((b, i) => ({ b, rank: i + 1 })).filter(x => x.b.name.toLowerCase().includes(query.trim().toLowerCase()))
  return (
    <aside style={{ ...panel, padding: 12, alignSelf: 'start', position: 'sticky', top: 12 }}>
      <input type="text" aria-label="Find a brand" placeholder={`Find among ${brands.length} brands`} value={query} onChange={e => setQuery(e.target.value)} />
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', margin: '10px 0 6px', gap: 8 }}>
        <span style={dim}>Ranked by</span>
        <Pick label="Rank by" value={sort} onChange={setSort} options={share ? METRICS.map(([k, l]) => [k, k === 'emv' ? 'EMV share' : l] as [Metric, string]) : METRICS} width={170} />
      </div>
      <div style={{ maxHeight: 560, overflowY: 'auto' }}>
        {shown.map(({ b, rank }) => {
          const on = b.key === selected
          return (
            <button key={b.key} onClick={() => onSelect(b.key)} aria-pressed={on}
              style={{ display: 'block', width: '100%', textAlign: 'left', padding: '8px 10px', borderRadius: 7, cursor: 'pointer', color: 'var(--c-ink)', border: `1px solid ${on ? 'var(--c-spark)' : 'transparent'}`, background: on ? 'var(--c-hover)' : 'transparent' }}>
              <div style={{ display: 'flex', gap: 8, fontSize: 12.5 }}>
                <span className="num" style={{ width: 18, color: 'var(--c-dim)' }}>{rank}</span>
                <span style={{ flex: 1, fontWeight: on ? 700 : 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{b.name}</span>
                <span className="num">{share && sort === 'emv' ? pct(b.totalEmv, emvSum) : format(sort, total(b, sort))}</span>
              </div>
              <div style={{ height: 3, margin: '6px 0 0 26px', background: 'var(--c-wire)', borderRadius: 2 }}>
                <div style={{ width: `${(100 * total(b, sort)) / top}%`, height: '100%', background: 'var(--c-spark)', borderRadius: 2 }} />
              </div>
            </button>
          )
        })}
        {!shown.length && <div style={{ ...dim, padding: 10 }}>No brand with that name.</div>}
      </div>
    </aside>
  )
}

function Trend({ matches, brand }: { matches: MatchEntry[]; brand: BrandAgg }) {
  const share = useShareOnly()
  const options = METRICS.filter(([k]) => !share || k !== 'emv')
  const [picked, setMetric] = useState<Metric>('emv')
  const metric = options.some(([k]) => k === picked) ? picked : options[0][0]
  const [by, setBy] = useState<Grouping>(() => (groupMatches(matches, 'month').length > 2 ? 'month' : 'match'))
  const [period, setPeriod] = useState('all')
  const groups = groupMatches(inPeriod(matches, period), by)
  const mean = (ms: MatchEntry[], pick: (m: MatchEntry) => number) => ms.reduce((s, m) => s + pick(m), 0) / ms.length
  const own = groups.map(g => mean(g.matches, m => brandIn(m, brand.key)?.[metric] ?? 0))
  const typical = groups.map(g => mean(g.matches, m => {
    const keys = m.result.logos.map(l => l.class || l.name)
    return keys.length ? keys.reduce((s, k) => s + (brandIn(m, k)?.[metric] ?? 0), 0) / keys.length : 0
  }))
  return (
    <ChartCard title={`${brand.name} over time`} note={by === 'match' ? 'One point per match, beside the average brand in that match.' : 'Average per match, beside the average brand.'}
      controls={<>
        <Pick label="Figure" value={metric} onChange={setMetric} options={options} width={180} />
        <Pick label="Group" value={by} onChange={setBy} width={130} options={[['match', 'By match'], ['month', 'By month'], ['quarter', 'By quarter'], ['year', 'By year']]} />
        <PeriodSelect matches={matches} value={period} onChange={setPeriod} />
      </>}>
      {groups.length
        ? <TrendChart xLabels={groups.map(g => (g.label.length > 18 ? `${g.label.slice(0, 17)}…` : g.label))} format={v => format(metric, v)}
            series={[{ name: brand.name, color: 'var(--c-spark)', values: own }, { name: 'Average brand', color: '#8A8A93', values: typical }]} />
        : <div style={dim}>Nothing in this period.</div>}
    </ChartCard>
  )
}

function Matches({ matches, brand, onOpen }: { matches: MatchEntry[]; brand: BrandAgg; onOpen: (id: string) => void }) {
  const share = useShareOnly()
  const [sort, setSort] = useState<'emv' | 'exposure' | 'date'>('emv')
  const [page, setPage] = useState(0)
  const rows = matches.flatMap(m => { const x = brandIn(m, brand.key); return x ? [{ m, ...x }] : [] })
    .sort((a, b) => (sort === 'date' ? matchDay(b.m).localeCompare(matchDay(a.m)) : b[sort] - a[sort]))
  const pages = Math.max(1, Math.ceil(rows.length / PAGE))
  const current = Math.min(page, pages - 1)
  return (
    <ChartCard title="Matches with this brand" note="Click a match to open it."
      controls={<Pick label="Sort" value={sort} onChange={v => { setSort(v); setPage(0) }} options={[['emv', share ? 'Highest share' : 'Highest EMV'], ['exposure', 'Most exposure'], ['date', 'Newest first']]} />}>
      <div style={{ overflowX: 'auto' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse' }}>
          <thead><tr>{['Match', 'Date', ...(share ? [] : ['EMV']), 'Share of match EMV', 'Exposure', 'Visibility'].map(h => <th key={h} style={th}>{h}</th>)}</tr></thead>
          <tbody>
            {rows.slice(current * PAGE, (current + 1) * PAGE).map(r => (
              <tr key={r.m.id} onClick={() => onOpen(r.m.id)} style={{ cursor: 'pointer' }}>
                <td style={{ ...td, fontWeight: 600, maxWidth: 260, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={r.m.eventName}>{r.m.eventName}</td>
                <td className="num" style={{ ...td, color: 'var(--c-dim)' }}>{matchDay(r.m)}</td>
                {!share && <td className="num" style={{ ...td, fontWeight: 700 }}>{formatCurrency(r.emv)}</td>}
                <td className="num" style={td}>{r.m.totalEmv ? `${((100 * r.emv) / r.m.totalEmv).toFixed(1)}%` : '—'}</td>
                <td className="num" style={td}>{formatSeconds(r.exposure)}</td>
                <td className="num" style={td}>{Math.round(r.visibility * 100)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Pager page={current} pages={pages} onPage={setPage} />
    </ChartCard>
  )
}

export default function BrandInsights({ matches, onOpen }: { matches: MatchEntry[]; onOpen: (id: string) => void }) {
  const share = useShareOnly()
  const [chosen, setChosen] = useState('')
  const brands = aggregateBrands(matches)
  const brand = brands.find(b => b.key === chosen) ?? brands[0]
  if (!brand) return <div style={{ ...panel, ...dim, padding: 30, textAlign: 'center' }}>No brand data yet. Run an analysis first.</div>
  const emv = brands.reduce((s, b) => s + b.totalEmv, 0)
  const visibility = brands.reduce((s, b) => s + b.avgVisibility, 0) / brands.length
  return (
    <div className="brand-layout">
      <BrandList brands={brands} selected={brand.key} onSelect={setChosen} />
      <div style={{ minWidth: 0 }}>
        <h2 style={{ fontSize: 19, fontWeight: 700, margin: '0 0 12px' }}>{brand.name}</h2>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12, marginBottom: 20 }}>
          {share
            ? <KpiCard label="EMV share" value={pct(brand.totalEmv, emv)} accent sub="Of all brands" />
            : <KpiCard label="EMV" value={formatCurrency(brand.totalEmv)} accent sub={`${emv ? ((100 * brand.totalEmv) / emv).toFixed(1) : 0}% of all brands`} />}
          <KpiCard label="Exposure time" value={formatSeconds(brand.totalExposure)} sub={`${brand.segmentCount} appearances`} />
          <KpiCard label="Matches" value={`${brand.matchCount} of ${matches.length}`} sub="Where it was seen" />
          <KpiCard label="Visibility" value={`${Math.round(brand.avgVisibility * 100)}%`} sub={`Average brand ${Math.round(visibility * 100)}%`} />
        </div>
        <Trend key={`t-${brand.key}`} matches={matches} brand={brand} />
        <Matches key={`m-${brand.key}`} matches={matches} brand={brand} onOpen={onOpen} />
      </div>
    </div>
  )
}
