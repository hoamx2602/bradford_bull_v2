import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'
import type { AnalysisResult, MatchEntry } from './types'

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function formatSeconds(seconds: number): string {
  const total = Math.round(seconds)
  if (total < 60) return `${total}s`
  const m = Math.floor(total / 60)
  const s = total % 60
  return s > 0 ? `${m}m ${s}s` : `${m}m`
}

// Currency of the values on screen (design/08 W9). EMV is in the currency of the
// CPM entered at upload; analyses before 2026-11-28 have none and count as GBP
// (their CPM had no stated currency; user decision, design/08 §8).
// The dashboard sets it per view before rendering; 'MIXED' = values in more than
// one currency, which must not be shown under a single symbol.
export const LEGACY_CURRENCY = 'GBP'
let displayCurrency = LEGACY_CURRENCY

export function setDisplayCurrency(code: string): void {
  displayCurrency = code
}

export function currencyOf(results: AnalysisResult[]): string {
  const set = new Set(results.map(r => r.metadata?.currency ?? LEGACY_CURRENCY))
  return set.size === 1 ? Array.from(set)[0] : set.size === 0 ? LEGACY_CURRENCY : 'MIXED'
}

export function formatCurrency(amount: number, currency: string = displayCurrency): string {
  if (currency === 'MIXED') {
    return `${new Intl.NumberFormat('en-GB', { maximumFractionDigits: 0 }).format(amount)} (mixed currencies)`
  }
  return new Intl.NumberFormat(currency === 'GBP' ? 'en-GB' : 'en-US', {
    style: 'currency',
    currency,
    maximumFractionDigits: 0,
  }).format(amount)
}

export function formatNumber(n: number): string {
  return new Intl.NumberFormat('en-US').format(n)
}

export function formatDate(iso: string): string {
  return new Date(iso).toLocaleDateString('en-US', {
    year: 'numeric', month: 'short', day: 'numeric',
  })
}

export function visibilityOpacity(score: number): number {
  return 0.25 + score * 0.75
}

// ── Portfolio aggregation (Overview / Analytics "All matches" scope) ──

export interface BrandAgg {
  key: string
  name: string
  totalEmv: number
  totalExposure: number
  screenSeconds: number | null   // no visibility floor; null if any match predates 2026-11-28
  qualityExposure: number
  avgVisibility: number   // exposure-weighted across matches
  segmentCount: number
  matchCount: number
}

export function aggregateBrands(matches: MatchEntry[]): BrandAgg[] {
  const map = new Map<string, BrandAgg & { _visW: number }>()
  for (const m of matches) {
    for (const l of m.result.logos) {
      const key = l.class || l.name
      let b = map.get(key)
      if (!b) {
        b = {
          key, name: l.name, totalEmv: 0, totalExposure: 0, screenSeconds: null, qualityExposure: 0,
          avgVisibility: 0, segmentCount: 0, matchCount: 0, _visW: 0,
        }
        map.set(key, b)
      }
      b.totalEmv += l.emvUsd
      b.totalExposure += l.totalExposureSeconds
      b.qualityExposure += l.qualityExposureSeconds
      b.segmentCount += l.segmentCount
      b.avgVisibility += l.avgVisibilityScore * l.totalExposureSeconds
      b._visW += l.totalExposureSeconds
      b.matchCount += 1
    }
  }
  // Screen seconds from each match's screenSummary (includes matches where the brand was
  // seen only below the floor, so absent from logos). Unknown if any match predates it.
  const allHaveScreen = matches.every(m => m.result.screenSummary)
  map.forEach(b => {
    b.screenSeconds = allHaveScreen
      ? matches.reduce((s, m) => s + (m.result.screenSummary!.brands.find(x => x.class === b.key)?.seconds ?? 0), 0)
      : null
  })
  return Array.from(map.values())
    .map(({ _visW, ...b }) => ({ ...b, avgVisibility: _visW ? b.avgVisibility / _visW : 0 }))
    .sort((a, b) => b.totalEmv - a.totalEmv)
}

/** Match filter shared by the Videos tab and report scopes. */
export function filterMatches(
  matches: MatchEntry[],
  query: string,
  dateFrom: string,
  dateTo: string,
): MatchEntry[] {
  const q = query.trim().toLowerCase()
  return matches.filter(m => {
    if (q && !m.eventName.toLowerCase().includes(q) && !m.videoName.toLowerCase().includes(q)) return false
    const t = new Date(m.date).getTime()
    if (dateFrom && t < new Date(dateFrom).getTime()) return false
    // +1 day so an inclusive "to" date covers the whole day.
    if (dateTo && t >= new Date(dateTo).getTime() + 86_400_000) return false
    return true
  })
}

/** Print-based PDF export — print CSS in globals.css isolates #report-root. */
export function exportPDF(): void {
  window.print()
}

export function exportCSV(result: AnalysisResult): void {
  const header = ['Brand', 'Total Exposure (s)', 'Quality Exposure (s)', 'Avg Visibility', 'Segments', 'Longest Segment (s)', `EMV (${currencyOf([result])})`, 'Screen (s)']
  const rows = result.logos.map(l => [
    l.name,
    l.totalExposureSeconds,
    l.qualityExposureSeconds.toFixed(1),
    l.avgVisibilityScore.toFixed(2),
    l.segmentCount,
    l.longestSegmentSeconds,
    l.emvUsd,
    l.screenSeconds ?? '',
  ])
  const csv = [header, ...rows].map(r => r.join(',')).join('\n')
  const blob = new Blob([csv], { type: 'text/csv' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `sightline-${result.eventName.replace(/\s+/g, '_')}.csv`
  a.click()
  URL.revokeObjectURL(url)
}
