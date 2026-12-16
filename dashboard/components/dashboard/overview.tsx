'use client'

// Overview tab: averages over the matches in scope, what sits behind the money
// (audience, CPM, exposure), a trend and the brands. Every card has its own filters.

import { useMemo, useState } from 'react'
import { KpiCard } from '@/components/dashboard/ui'
import { pct, useShareOnly } from '@/lib/prefs'
import { TrendChart } from '@/components/dashboard/charts'
import { ChartCard, PeriodSelect, Pick, Pager, RankBars, button, dim, td, th } from '@/components/dashboard/controls'
import {
  FULL_MATCH_SECONDS, METRICS, averages, groupMatches, inPeriod, matchDay, onePerMatch,
  type Grouping, type Metric,
} from '@/lib/portfolio'
import { aggregateBrands, formatCurrency, formatNumber, formatSeconds } from '@/lib/utils'
import type { MatchEntry } from '@/lib/types'

const PAGE = 8
const GROUPS: [Grouping, string][] = [['match', 'By match'], ['month', 'By month'], ['quarter', 'By quarter'], ['year', 'By year']]

const MONEY: Metric[] = ['emv', 'perThousand', 'cpm']
const money = (v: number | null) => (v == null ? '—' : formatCurrency(v))
const cents = (v: number | null) => (v == null ? '—' : v.toFixed(2))
const people = (v: number | null) => (v == null ? '—' : formatNumber(Math.round(v)))
const secs = (v: number | null) => (v == null ? '—' : formatSeconds(v))
export const METRIC_FORMAT: Record<Metric, (v: number | null) => string> = {
  emv: money, audience: people, quality: secs, perThousand: cents, cpm: cents,
}

function Averages({ matches }: { matches: MatchEntry[] }) {
  const [period, setPeriod] = useState('all')
  const share = useShareOnly()
  const a = averages(inPeriod(matches, period))
  return (
    <ChartCard title="Average per match" note={`${a.matches} ${a.matches === 1 ? 'match' : 'matches'}${share ? '' : `, ${money(a.totalEmv)} EMV in total`}`}
      controls={<PeriodSelect matches={matches} value={period} onChange={setPeriod} />}>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))', gap: 12 }}>
        {!share && <KpiCard label="EMV" value={money(a.emv)} accent
          sub={a.unvalued ? `Over ${a.matches - a.unvalued} of ${a.matches}: no audience for the rest` : 'Equivalent media value'} />}
        <KpiCard label="Audience" value={people(a.audience)} sub={a.unsourced ? `${a.unsourced} of ${a.matches} without a source` : 'All with a source'} />
        {!share && <KpiCard label="CPM" value={cents(a.cpm)} sub="Cost per 1,000 viewers, as entered" />}
        <KpiCard label="Quality exposure" value={secs(a.quality)} sub="Visibility-weighted logo time" />
        {!share && <KpiCard label="EMV per 1,000 viewers" value={cents(a.perThousand)} sub="Value without the audience size" />}
      </div>
    </ChartCard>
  )
}

type SortKey = 'date' | 'emv' | 'audience' | 'quality' | 'perThousand'

/** Each row puts the money beside the three things that make it up. */
function Comparison({ matches, onOpen }: { matches: MatchEntry[]; onOpen: (id: string) => void }) {
  const [period, setPeriod] = useState('all')
  const [by, setBy] = useState<Grouping>('match')
  const [sort, setSort] = useState<SortKey>('date')
  const [page, setPage] = useState(0)
  const share = useShareOnly()
  const rows = useMemo(() => {
    const list = groupMatches(inPeriod(matches, period), by).map(g => ({
      key: g.key, label: g.label, count: g.matches.length, ...averages(g.matches),
      day: matchDay(g.matches[g.matches.length - 1]), footage: g.matches.reduce((s, m) => s + m.durationSeconds, 0),
    }))
    return list.sort((a, b) => (sort === 'date' ? b.day.localeCompare(a.day) : (b[sort] ?? 0) - (a[sort] ?? 0)))
  }, [matches, period, by, sort])
  const emvTotal = rows.reduce((s, r) => s + (r.emv ?? 0), 0)
  const max = (key: 'emv' | 'audience' | 'quality') => Math.max(1e-9, ...rows.map(r => r[key] ?? 0))
  const tops = { emv: max('emv'), audience: max('audience'), quality: max('quality') }
  const pages = Math.max(1, Math.ceil(rows.length / PAGE))
  const current = Math.min(page, pages - 1)
  const reset = <T,>(set: (v: T) => void) => (v: T) => { set(v); setPage(0) }

  const cell = (value: number | null, top: number, text: string, strong?: boolean) => (
    <td style={{ ...td, minWidth: 130 }}>
      <div className="num" style={{ fontWeight: strong ? 700 : 500 }}>{text}</div>
      <div style={{ height: 5, marginTop: 5, background: 'var(--c-wire)', borderRadius: 3 }}>
        <div style={{ width: `${(100 * (value ?? 0)) / top}%`, height: '100%', background: 'var(--c-spark)', borderRadius: 3 }} />
      </div>
    </td>
  )

  return (
    <ChartCard title="What is behind the value"
      note={by === 'match' ? (share ? 'Share of the EMV of the matches listed. Bars compare down each column.' : 'EMV grows with audience, CPM and quality exposure. Bars compare down each column.') : 'Averages per match in each period.'}
      controls={<>
        <PeriodSelect matches={matches} value={period} onChange={reset(setPeriod)} />
        <Pick label="Group" value={by} onChange={reset(setBy)} options={GROUPS} width={130} />
        <Pick label="Sort" value={sort} onChange={reset(setSort)} width={170} options={[
          ['date', 'Newest first'], ['emv', share ? 'Highest share' : 'Highest EMV'], ['audience', 'Largest audience'], ['quality', 'Most exposure'],
          ...(share ? [] : [['perThousand', 'Best per 1,000'] as [SortKey, string]])]} />
      </>}>
      <div style={{ overflowX: 'auto' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse' }}>
          <thead><tr>
            <th style={th}>{by === 'match' ? 'Match' : 'Period'}</th><th style={th}>{share ? 'Share of EMV' : 'EMV'}</th><th style={th}>Audience</th>
            <th style={th}>Quality exposure</th>{!share && <><th style={th}>CPM</th><th style={th}>EMV per 1,000</th></>}
          </tr></thead>
          <tbody>
            {rows.slice(current * PAGE, (current + 1) * PAGE).map(r => (
              <tr key={r.key} onClick={by === 'match' ? () => onOpen(r.key) : undefined} style={{ cursor: by === 'match' ? 'pointer' : 'default' }}>
                <td style={{ ...td, maxWidth: 320 }}>
                  <div style={{ fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={r.label}>{r.label}</div>
                  <div style={{ fontSize: 11.5, color: 'var(--c-dim)' }}>
                    {by === 'match' ? `${r.day}, ${formatSeconds(r.footage)} video` : `${r.count} ${r.count === 1 ? 'match' : 'matches'}`}
                  </div>
                </td>
                {cell(r.emv, tops.emv, share ? (r.emv == null ? '—' : pct(r.emv, emvTotal)) : money(r.emv), true)}
                {cell(r.audience, tops.audience, `${people(r.audience)}${r.unsourced ? ' *' : ''}`)}
                {cell(r.quality, tops.quality, secs(r.quality))}
                {!share && <td className="num" style={td}>{cents(r.cpm)}</td>}
                {!share && <td className="num" style={td}>{cents(r.perThousand)}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!rows.length && <div style={dim}>Nothing in this period.</div>}
      <Pager page={current} pages={pages} onPage={setPage} />
      {rows.some(r => r.unsourced) && <div style={{ ...dim, fontSize: 11.5, marginTop: 10 }}>
        * audience missing or entered without a source. A match without an audience has no EMV and is left out of EMV averages.
      </div>}
    </ChartCard>
  )
}

function Trend({ matches }: { matches: MatchEntry[] }) {
  const [period, setPeriod] = useState('all')
  const [by, setBy] = useState<Grouping>(() => (groupMatches(matches, 'month').length > 2 ? 'month' : 'match'))
  const share = useShareOnly()
  const [picked, setMetric] = useState<Metric>('emv')
  const options = METRICS.filter(m => !share || !MONEY.includes(m.id))
  const metric = options.some(m => m.id === picked) ? picked : options[0].id
  const groups = groupMatches(inPeriod(matches, period), by)
  const values = groups.map(g => averages(g.matches)[metric])
  const label = METRICS.find(m => m.id === metric)!.label
  return (
    <ChartCard title={`${label} over time`} note={by === 'match' ? 'One point per match, oldest first.' : 'Average per match in each period.'}
      controls={<>
        <Pick label="Figure" value={metric} onChange={setMetric} options={options.map(m => [m.id, m.label] as [Metric, string])} width={200} />
        <Pick label="Group" value={by} onChange={setBy} options={GROUPS} width={130} />
        <PeriodSelect matches={matches} value={period} onChange={setPeriod} />
      </>}>
      {groups.length
        ? <TrendChart xLabels={groups.map(g => (g.label.length > 18 ? `${g.label.slice(0, 17)}…` : g.label))} format={v => METRIC_FORMAT[metric](v)}
            series={[{ name: label, color: 'var(--c-spark)', values }]} />
        : <div style={dim}>Nothing in this period.</div>}
    </ChartCard>
  )
}

type BrandMetric = 'emv' | 'quality' | 'exposure' | 'visibility' | 'matches'

function Brands({ matches }: { matches: MatchEntry[] }) {
  const [period, setPeriod] = useState('all')
  const share = useShareOnly()
  const [metric, setMetric] = useState<BrandMetric>('emv')
  const [all, setAll] = useState(false)
  const scope = inPeriod(matches, period)
  const brands = aggregateBrands(scope)
  const value = (b: (typeof brands)[number]) => ({
    emv: b.totalEmv, quality: b.qualityExposure, exposure: b.totalExposure, visibility: b.avgVisibility, matches: b.matchCount,
  })[metric]
  const total = brands.reduce((s, b) => s + value(b), 0)
  const additive = metric === 'emv' || metric === 'quality' || metric === 'exposure'
  const text = (v: number) => metric === 'emv' ? (share ? pct(v, total) : money(v)) : metric === 'visibility' ? `${Math.round(v * 100)}%`
    : metric === 'matches' ? `${v} of ${scope.length}` : formatSeconds(v)
  const bars = brands.map(b => ({
    key: b.key, label: b.name, value: value(b), text: text(value(b)),
    sub: additive && total && !(share && metric === 'emv') ? `${((100 * value(b)) / total).toFixed(1)}% share` : undefined,
  })).sort((a, b) => b.value - a.value)
  return (
    <ChartCard title="Brands" note="All matches in the period."
      controls={<>
        <Pick label="Figure" value={metric} onChange={setMetric} width={190} options={[
          ['emv', share ? 'EMV share' : 'EMV'], ['quality', 'Quality exposure'], ['exposure', 'Exposure time'], ['visibility', 'Average visibility'], ['matches', 'Matches appeared']]} />
        <PeriodSelect matches={matches} value={period} onChange={setPeriod} />
      </>}>
      <RankBars bars={all ? bars : bars.slice(0, 8)} />
      {bars.length > 8 && <button style={{ ...button, marginTop: 10 }} onClick={() => setAll(!all)}>{all ? 'Show the top 8' : `Show all ${bars.length} brands`}</button>}
    </ChartCard>
  )
}

export default function Overview({ matches, onOpen }: { matches: MatchEntry[]; onOpen: (id: string) => void }) {
  const unique = useMemo(() => onePerMatch(matches), [matches])
  const full = useMemo(() => unique.filter(m => m.durationSeconds >= FULL_MATCH_SECONDS), [unique])
  const [choice, setChoice] = useState<'full' | 'all' | null>(null)
  const videos = choice ?? (full.length >= 2 ? 'full' : 'all')
  const scope = videos === 'full' ? full : unique
  const repeats = matches.length - unique.length
  return (
    <div>
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 12, marginBottom: 18 }}>
        <Pick label="Videos counted" value={videos} onChange={setChoice} width={240}
          options={[['full', `Full matches only (${full.length})`], ['all', `All videos (${unique.length})`]]} />
        <span style={dim}>
          {videos === 'all' && full.length < unique.length && 'Short clips pull the averages down. '}
          {repeats > 0 && `${repeats} repeat ${repeats === 1 ? 'analysis' : 'analyses'} of the same video left out.`}
        </span>
      </div>
      <Averages key={`a-${videos}`} matches={scope} />
      <Comparison key={`c-${videos}`} matches={scope} onOpen={onOpen} />
      <Trend key={`t-${videos}`} matches={scope} />
      <Brands key={`b-${videos}`} matches={scope} />
    </div>
  )
}
