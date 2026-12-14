// Numbers behind the Overview and Brand Insights tabs.
//
// EMV = quality exposure / 30 s × audience × CPM / 1000 × broadcast factor
// (design/08), so two matches are only comparable with those inputs beside the
// money. Demo and real data go through the same functions.

import type { MatchEntry } from './types'

export const FULL_MATCH_SECONDS = 3600

/** The date of the match when it was entered, else the day it was uploaded. */
export const matchDay = (m: MatchEntry) => m.result.matchInfo?.matchDate || m.date.slice(0, 10)

export const quarterOf = (day: string) => `${day.slice(0, 4)}-Q${Math.floor((Number(day.slice(5, 7)) - 1) / 3) + 1}`
const monthName = (month: string) => new Date(`${month}-01T00:00:00`).toLocaleDateString('en-GB', { month: 'short', year: 'numeric' })

/** One analysis per match: the longest video, then the latest run. */
export function onePerMatch(matches: MatchEntry[]): MatchEntry[] {
  const best = new Map<string, MatchEntry>()
  for (const m of matches) {
    const i = m.result.matchInfo
    const key = i?.matchDate && i.opponent ? `${i.matchDate}|${i.opponent.trim().toLowerCase()}` : `video|${m.videoName}`
    const kept = best.get(key)
    const longer = kept && Math.round(m.durationSeconds) - Math.round(kept.durationSeconds)
    if (!kept || longer! > 0 || (longer === 0 && m.date > kept.date)) best.set(key, m)
  }
  return Array.from(best.values())
}

// ── Period filter: "all" | "y:2026" | "q:2026-Q2" | "m:2026-06" | "id:<match>" ──

export interface PeriodGroup { label: string; options: { value: string; label: string }[] }

export function periodOptions(matches: MatchEntry[]): PeriodGroup[] {
  const days = matches.map(matchDay)
  const uniq = (values: string[]) => Array.from(new Set(values)).sort().reverse()
  return [
    { label: 'Year', options: uniq(days.map(d => d.slice(0, 4))).map(y => ({ value: `y:${y}`, label: y })) },
    { label: 'Quarter', options: uniq(days.map(quarterOf)).map(q => ({ value: `q:${q}`, label: q.replace('-', ' ') })) },
    { label: 'Month', options: uniq(days.map(d => d.slice(0, 7))).map(m => ({ value: `m:${m}`, label: monthName(m) })) },
    { label: 'One match', options: [...matches].sort((a, b) => matchDay(b).localeCompare(matchDay(a))).map(m => ({ value: `id:${m.id}`, label: `${m.eventName} (${matchDay(m)})` })) },
  ]
}

export function inPeriod(matches: MatchEntry[], period: string): MatchEntry[] {
  const [kind, value] = [period.slice(0, 1), period.slice(period.indexOf(':') + 1)]
  if (period === 'all') return matches
  if (period.startsWith('id:')) return matches.filter(m => m.id === value)
  return matches.filter(m => {
    const day = matchDay(m)
    return kind === 'q' ? quarterOf(day) === value : day.startsWith(value)
  })
}

// ── Figures ────────────────────────────────────────────────────────────────

export interface Figures {
  emv: number | null              // null without an audience: there is nothing to value
  audience: number | null
  cpm: number | null
  quality: number                 // visibility-weighted exposure seconds
  perThousand: number | null      // EMV per 1,000 viewers
  sourced: boolean                // the audience has a stated source
}

export function figures(m: MatchEntry): Figures {
  const md = m.result.metadata
  const audience = md.audienceSize || null
  return {
    emv: audience && !md.valuationUnavailable ? m.totalEmv : null, audience, cpm: md.cpmBase || null, quality: m.result.totalQualityExposureSeconds,
    perThousand: audience ? (1000 * m.totalEmv) / audience : null, sourced: !!md.audienceSource?.trim(),
  }
}

export type Metric = 'emv' | 'audience' | 'quality' | 'perThousand' | 'cpm'

export const METRICS: { id: Metric; label: string }[] = [
  { id: 'emv', label: 'EMV' },
  { id: 'audience', label: 'Audience' },
  { id: 'quality', label: 'Quality exposure' },
  { id: 'perThousand', label: 'EMV per 1,000 viewers' },
  { id: 'cpm', label: 'CPM' },
]

const mean = (values: (number | null)[]) => {
  const v = values.filter((x): x is number => x != null)
  return v.length ? v.reduce((s, x) => s + x, 0) / v.length : null
}

/** Per-match averages of a set of matches. */
export function averages(matches: MatchEntry[]) {
  const f = matches.map(figures)
  return {
    matches: matches.length,
    emv: mean(f.map(x => x.emv)),
    totalEmv: f.reduce((s, x) => s + (x.emv ?? 0), 0),
    unvalued: f.filter(x => x.emv == null).length,
    audience: mean(f.map(x => x.audience)),
    cpm: mean(f.map(x => x.cpm)),
    quality: mean(f.map(x => x.quality)) ?? 0,
    perThousand: mean(f.map(x => x.perThousand)),
    unsourced: f.filter(x => !x.sourced).length,
  }
}

export type Grouping = 'match' | 'month' | 'quarter' | 'year'

export function groupMatches(matches: MatchEntry[], by: Grouping): { key: string; label: string; matches: MatchEntry[] }[] {
  const groups = new Map<string, MatchEntry[]>()
  for (const m of [...matches].sort((a, b) => matchDay(a).localeCompare(matchDay(b)) || a.date.localeCompare(b.date))) {
    const day = matchDay(m)
    const key = by === 'match' ? m.id : by === 'month' ? day.slice(0, 7) : by === 'quarter' ? quarterOf(day) : day.slice(0, 4)
    groups.set(key, [...(groups.get(key) ?? []), m])
  }
  return Array.from(groups, ([key, ms]) => ({
    key, matches: ms,
    label: by === 'match' ? ms[0].eventName : by === 'month' ? monthName(key) : key.replace('-', ' '),
  }))
}

/** One brand in one match, or null when it was not seen. */
export function brandIn(m: MatchEntry, key: string) {
  const logos = m.result.logos.filter(l => (l.class || l.name) === key)
  if (!logos.length) return null
  const sum = (f: (l: (typeof logos)[number]) => number) => logos.reduce((s, l) => s + f(l), 0)
  const exposure = sum(l => l.totalExposureSeconds)
  return {
    emv: sum(l => l.emvUsd), exposure, quality: sum(l => l.qualityExposureSeconds), segments: sum(l => l.segmentCount),
    visibility: exposure ? sum(l => l.avgVisibilityScore * l.totalExposureSeconds) / exposure : 0,
  }
}
