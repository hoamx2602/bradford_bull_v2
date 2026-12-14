'use client'

import { useEffect, useMemo, useState } from 'react'
import { useRouter } from 'next/navigation'
import Nav from '@/components/nav'
import MatchSelector from '@/components/dashboard/match-selector'
import ExposureLineChart from '@/components/dashboard/exposure-line-chart'
import ExposurePieChart from '@/components/dashboard/exposure-pie-chart'
import BodySegmentation3D from '@/components/dashboard/body-segmentation-3d'
import CommercialInsights from '@/components/dashboard/commercial-insights'
import Overview from '@/components/dashboard/overview'
import MatchVideos from '@/components/dashboard/match-videos'
import BrandInsights from '@/components/dashboard/brand-insights'
import { KpiCard, Section } from '@/components/dashboard/ui'
import { DonutChart, TrendChart, HeatmapGrid, ScatterChart, colorAt } from '@/components/dashboard/charts'
import { MOCK_RESULT, MOCK_MATCHES, getBrandColor } from '@/lib/mock-data'
import { API_BASE, backendState, listAnalyses, bodysegVideoUrl, updateAnalysis } from '@/lib/api'
import {
  formatCurrency, formatDate, formatSeconds,
  exportCSV, exportPDF, aggregateBrands, filterMatches, setDisplayCurrency, currencyOf,
} from '@/lib/utils'
import type { AnalysisResult, EventMeta, MatchEntry } from '@/lib/types'

// Horizontal labelled bar — used for match comparison + share-of-voice rows.
function BarRow({ rank, label, sub, value, frac, onClick }: {
  rank?: number; label: string; sub?: string; value: string; frac: number; onClick?: () => void
}) {
  return (
    <div
      onClick={onClick}
      style={{
        display: 'flex', alignItems: 'center', gap: 14,
        padding: '10px 16px',
        borderRadius: 8,
        cursor: onClick ? 'pointer' : 'default',
        transition: 'background 0.15s',
      }}
      onMouseEnter={e => { if (onClick) e.currentTarget.style.background = 'var(--c-hover)' }}
      onMouseLeave={e => { if (onClick) e.currentTarget.style.background = 'transparent' }}
    >
      {rank != null && (
        <span className="num" style={{ fontSize: 11, color: 'var(--c-ghost)', width: 18, textAlign: 'center', flexShrink: 0 }}>
          {rank}
        </span>
      )}
      <div style={{ width: 220, flexShrink: 0 }}>
        <div style={{ fontSize: 13, fontWeight: 600, color: 'var(--c-ink)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
          {label}
        </div>
        {sub && <div style={{ fontSize: 11, color: 'var(--c-ghost)', marginTop: 1 }}>{sub}</div>}
      </div>
      <div style={{ flex: 1, height: 8, background: 'var(--c-wire)', borderRadius: 4, overflow: 'hidden' }}>
        <div style={{
          height: '100%',
          width: `${Math.max(1.5, frac * 100)}%`,
          background: 'var(--c-spark)',
          borderRadius: 4,
          transition: 'width 0.6s ease',
        }} />
      </div>
      <span className="num" style={{ fontSize: 13, fontWeight: 600, color: 'var(--c-spark)', minWidth: 86, textAlign: 'right' }}>
        {value}
      </span>
    </div>
  )
}

const inputStyle: React.CSSProperties = { fontSize: 13 }

const labelStyle: React.CSSProperties = {
  fontSize: 10, fontWeight: 600, letterSpacing: '0.08em', textTransform: 'uppercase',
  color: 'var(--c-ghost)', display: 'block', marginBottom: 5,
}

// Unified per-brand report row — built from a single match OR aggregated scope.
interface ReportRow {
  key: string
  name: string
  emv: number
  exposure: number
  screen?: number
  quality: number
  avgVis: number
  segments: number
  matches?: number
}

export default function DashboardPage() {
  const router = useRouter()
  const [activeTab, setActiveTab] = useState('overview')
  const [matches, setMatches] = useState<MatchEntry[]>(MOCK_MATCHES)
  const [selectedMatchId, setSelectedMatchId] = useState('match-1')
  const [result, setResult] = useState<AnalysisResult>(MOCK_RESULT)
  const [usingBackend, setUsingBackend] = useState(false)

  // Match Videos tab: nothing is shown until a match is chosen.
  const [picked, setPicked] = useState<string | null>(null)

  // Analytics tab — report scope filters
  const [scopeId, setScopeId] = useState<string>('all')
  const [brandKey, setBrandKey] = useState<string>('all')
  const [repFrom, setRepFrom] = useState('')
  const [repTo, setRepTo] = useState('')

  // Load real analyses from the backend, retrying until it answers; demo data
  // stays on screen meanwhile, with the reason (`backend`).
  const [backend, setBackend] = useState<'checking' | 'ok' | 'silent' | 'down'>('checking')
  useEffect(() => {
    let cancelled = false
    let retry: ReturnType<typeof setTimeout> | undefined
    const connect = async () => {
      const state = await backendState()
      if (cancelled) return
      setBackend(state)
      if (state !== 'ok') { retry = setTimeout(connect, 5000); return }
      try {
        const list = await listAnalyses()
        if (cancelled || list.length === 0) return
        setMatches(list)
        setUsingBackend(true)
        // Prefer the analysis just produced (?analysis= or sl_analysis), else newest.
        const params = new URLSearchParams(window.location.search)
        const wantId = params.get('analysis') || localStorage.getItem('sl_analysis')
        const chosen = list.find(m => m.result.id === wantId) ?? list[0]
        setSelectedMatchId(chosen.id)
        setResult(chosen.result)
        // Deep link from upload flow: land on the video detail, not the portfolio.
        if (params.get('analysis')) { setActiveTab('videos'); setPicked(chosen.id) }
        if (params.get('tab') === 'commercial') setActiveTab('commercial')
      } catch {
        if (cancelled) return
        setBackend('down')
        retry = setTimeout(connect, 5000)
      }
    }
    connect()
    return () => { cancelled = true; clearTimeout(retry) }
  }, [])

  // When match selection changes, update the result.
  useEffect(() => {
    const match = matches.find(m => m.id === selectedMatchId)
    if (match) setResult(match.result)
  }, [selectedMatchId, matches])

  // Mock-only: reflect the upload form metadata in the demo result header.
  // Skipped once real backend data has loaded (it carries its own metadata).
  useEffect(() => {
    if (usingBackend) return
    try {
      const raw = localStorage.getItem('sl_meta')
      if (raw) {
        const m: EventMeta = JSON.parse(raw)
        setResult(prev => ({
          ...prev,
          eventName: m.eventName || prev.eventName,
          videoName: m.videoName || prev.videoName,
          metadata: {
            ...prev.metadata,
            audienceSize: m.audienceSize || prev.metadata.audienceSize,
            placementType: m.placementType || prev.metadata.placementType,
            cpmBase: m.cpmBase || prev.metadata.cpmBase,
          },
        }))
      }
    } catch {}
  }, [usingBackend])

  // ── Portfolio aggregates (Overview) ────────────────────────────────
  const portfolio = useMemo(() => {
    const totalEmv = matches.reduce((s, m) => s + m.totalEmv, 0)
    const totalFootage = matches.reduce((s, m) => s + m.durationSeconds, 0)
    const totalQuality = matches.reduce((s, m) => s + m.result.totalQualityExposureSeconds, 0)
    const brands = aggregateBrands(matches)
    const totalSegments = brands.reduce((s, b) => s + b.segmentCount, 0)
    const visW = brands.reduce((s, b) => s + b.totalExposure, 0)
    const avgVis = visW ? brands.reduce((s, b) => s + b.avgVisibility * b.totalExposure, 0) / visW : 0
    return { totalEmv, totalFootage, totalQuality, brands, totalSegments, avgVis }
  }, [matches])

  // ── Match Videos tab ────────────────────────────────────────────────
  // Choosing a match also makes it the one the other tabs open on.
  const openMatch = (id: string) => { setPicked(id); setSelectedMatchId(id); setActiveTab('videos') }

  // Persists to the backend (when connected) and updates the list and open match.
  const renameMatch = async (matchId: string, eventName: string) => {
    const target = matches.find(m => m.id === matchId)
    const name = eventName.trim()
    if (!target || !name) return
    if (usingBackend) await updateAnalysis(target.result.id, { eventName: name })
    setMatches(ms => ms.map(m => (m.id === matchId ? { ...m, eventName: name, result: { ...m.result, eventName: name } } : m)))
    setResult(r => (r.id === target.result.id ? { ...r, eventName: name } : r))
  }

  // ── Shared chart data ───────────────────────────────────────────────
  // Stable colour per brand across all portfolio views (index in EMV ranking).
  const brandColor = useMemo(() => {
    const map = new Map<string, string>()
    aggregateBrands(matches).forEach((b, i) => map.set(b.key, colorAt(i)))
    return (key: string) => map.get(key) ?? '#787878'
  }, [matches])
  // Brand EMV in one match (sum over its logos with that key).
  const brandEmvIn = (m: MatchEntry, key: string) =>
    m.result.logos.filter(l => (l.class || l.name) === key).reduce((s, l) => s + l.emvUsd, 0)

  // ── Analytics tab — scope + rows ────────────────────────────────────
  const scopeMatches = useMemo(() => {
    if (scopeId !== 'all') return matches.filter(m => m.id === scopeId)
    return filterMatches(matches, '', repFrom, repTo)
  }, [matches, scopeId, repFrom, repTo])

  const scopeResult = scopeId !== 'all' ? scopeMatches[0]?.result : undefined

  const reportRows: ReportRow[] = useMemo(() => {
    let rows: ReportRow[]
    if (scopeResult) {
      rows = scopeResult.logos.map(l => ({
        key: l.class || l.name, name: l.name, emv: l.emvUsd,
        exposure: l.totalExposureSeconds, screen: l.screenSeconds, quality: l.qualityExposureSeconds,
        avgVis: l.avgVisibilityScore, segments: l.segmentCount,
      }))
    } else {
      rows = aggregateBrands(scopeMatches).map(b => ({
        key: b.key, name: b.name, emv: b.totalEmv,
        exposure: b.totalExposure, screen: b.screenSeconds ?? undefined, quality: b.qualityExposure,
        avgVis: b.avgVisibility, segments: b.segmentCount, matches: b.matchCount,
      }))
    }
    if (brandKey !== 'all') rows = rows.filter(r => r.key === brandKey)
    return rows.sort((a, b) => b.emv - a.emv)
  }, [scopeResult, scopeMatches, brandKey])

  const scopeTotalEmv = reportRows.reduce((s, r) => s + r.emv, 0)
  const scopeTotalExposure = reportRows.reduce((s, r) => s + r.exposure, 0)
  const scopeTotalQuality = reportRows.reduce((s, r) => s + r.quality, 0)
  // Denominator for share-of-voice: the unfiltered scope total.
  const sovDenom = useMemo(() => {
    if (scopeResult) return scopeResult.logos.reduce((s, l) => s + l.emvUsd, 0)
    return aggregateBrands(scopeMatches).reduce((s, b) => s + b.totalEmv, 0)
  }, [scopeResult, scopeMatches])

  const brandOptions = useMemo(() => aggregateBrands(matches), [matches])

  // Single-match charts honour the brand filter.
  const chartResult: AnalysisResult | undefined = useMemo(() => {
    if (!scopeResult) return undefined
    if (brandKey === 'all') return scopeResult
    return { ...scopeResult, logos: scopeResult.logos.filter(l => (l.class || l.name) === brandKey) }
  }, [scopeResult, brandKey])

  const ExportBtn = (
    <button
      onClick={() => exportCSV(result)}
      style={{
        display: 'flex', alignItems: 'center', gap: 7,
        background: 'transparent',
        border: '1px solid var(--c-wire)',
        borderRadius: 7,
        color: 'var(--c-dim)',
        padding: '8px 14px',
        fontSize: 12,
        fontWeight: 500,
        transition: 'border-color 0.15s, color 0.15s',
      }}
      onMouseEnter={e => { const b = e.currentTarget; b.style.borderColor = 'var(--c-wire-s)'; b.style.color = 'var(--c-ink)' }}
      onMouseLeave={e => { const b = e.currentTarget; b.style.borderColor = 'var(--c-wire)'; b.style.color = 'var(--c-dim)' }}
    >
      <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" /><polyline points="7 10 12 15 17 10" /><line x1="12" y1="15" x2="12" y2="3" />
      </svg>
      Export CSV
    </button>
  )

  // Values on screen are in one currency per view (design/08 W9): the selected
  // match on its own tabs, the matches in scope on the portfolio / report tabs.
  // Set during render so every formatter below uses it (single dashboard page;
  // values that belong to one match pass that match's currency explicitly).
  setDisplayCurrency(
    activeTab === 'body' ? currencyOf([result])
      : activeTab === 'analytics' ? currencyOf(scopeMatches.map(m => m.result))
        : currencyOf(matches.map(m => m.result)),
  )

  return (
    <div style={{ minHeight: '100vh' }}>
      <Nav right={ExportBtn} />

      <div style={{ maxWidth: 1280, margin: '0 auto', padding: '32px 24px 64px' }}>

        {/* Header */}
        <div style={{ marginBottom: 28, display: 'flex', alignItems: 'flex-end', justifyContent: 'space-between', gap: 16 }} className="slide-up">
          <div>
            <div style={{ fontSize: 11, fontWeight: 600, letterSpacing: '0.1em', textTransform: 'uppercase', color: 'var(--c-spark)', marginBottom: 8 }}>
              Sponsorship Intelligence
            </div>
            <h1 style={{ fontSize: 26, fontWeight: 700, margin: '0 0 8px', letterSpacing: '-0.02em' }}>
              Dashboard
            </h1>
            <div style={{ display: 'flex', alignItems: 'center', gap: 16, color: 'var(--c-dim)', fontSize: 13, flexWrap: 'wrap' }}>
              <span>{matches.length} matches analysed</span>
              <span style={{ color: 'var(--c-wire-s)' }}>·</span>
              <span>{formatSeconds(portfolio.totalFootage)} of footage</span>
              <span style={{ color: 'var(--c-wire-s)' }}>·</span>
              <span>{portfolio.brands.length} brands tracked</span>
              {matches[0]?.result.metadata.valuationMethod === 'qi' && (
                <>
                  <span style={{ color: 'var(--c-wire-s)' }}>·</span>
                  <a href="/settings" style={{ color: 'var(--c-spark)', fontWeight: 600 }}>Values: QI</a>
                </>
              )}
              {!usingBackend && (
                <>
                  <span style={{ color: 'var(--c-wire-s)' }}>·</span>
                  <span style={{ color: 'var(--c-ghost)' }}>demo data</span>
                </>
              )}
            </div>
          </div>
          <button
            onClick={() => router.push('/')}
            className="no-print"
            style={{
              display: 'flex', alignItems: 'center', gap: 8,
              background: 'var(--c-spark)', color: '#000',
              border: 'none', borderRadius: 8,
              padding: '11px 18px', fontSize: 13, fontWeight: 700,
              cursor: 'pointer', flexShrink: 0,
            }}
          >
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round">
              <line x1="12" y1="5" x2="12" y2="19" /><line x1="5" y1="12" x2="19" y2="12" />
            </svg>
            New Analysis
          </button>
        </div>

        {/* Backend-not-connected banner — without it the demo data looks like
            real (unfamiliar) matches with no playable video. */}
        {!usingBackend && (
          <div className="no-print" style={{
            display: 'flex', alignItems: 'center', gap: 12, marginBottom: 24,
            padding: '12px 16px', borderRadius: 10, fontSize: 13,
            background: 'rgba(224,133,133,0.08)', border: '1px solid rgba(224,133,133,0.35)',
            color: 'var(--c-ink)',
          }}>
            <span style={{ width: 8, height: 8, borderRadius: '50%', background: '#e08585', flexShrink: 0 }} />
            <div>
              <b>Showing demo data, not your videos.</b>{' '}
              {backend === 'checking' && <>Connecting to the analysis backend at <code>{API_BASE}</code>…</>}
              {backend === 'down' && <>Nothing answers at <code>{API_BASE}</code>. Start the backend, this page connects by itself.</>}
              {backend === 'silent' && <>The backend at <code>{API_BASE}</code> is running but does not answer. If you clicked
                inside its console window, press Esc there; otherwise restart it.</>}
              {backend === 'ok' && <>The backend is connected but has no analysed video yet. Upload one to start.</>}
            </div>
            <button onClick={() => location.reload()} style={{
              marginLeft: 'auto', flexShrink: 0, fontSize: 12, fontWeight: 600, padding: '7px 14px',
              borderRadius: 7, border: '1px solid var(--c-wire)', background: 'transparent',
              color: 'var(--c-ink)', cursor: 'pointer',
            }}>
              Reload
            </button>
          </div>
        )}

        {/* Tab navigation */}
        <MatchSelector activeTab={activeTab} onTabChange={setActiveTab} />

        {/* Tab content */}
        <div className="fade-scale-in" key={activeTab}>

          {activeTab === 'overview' && <Overview matches={matches} onOpen={openMatch} />}

          {activeTab === 'videos' && (
            <MatchVideos matches={matches} selectedId={picked} onSelect={openMatch} onRename={renameMatch} usingBackend={usingBackend} />
          )}

          {/* ═══════════════ COMMERCIAL INSIGHTS TAB (design/17) ═══════════════ */}
          {activeTab === 'commercial' && (
            <CommercialInsights matches={matches} initialId={result.id} enabled={usingBackend} />
          )}

          {activeTab === 'brands' && <BrandInsights matches={matches} onOpen={openMatch} />}

          {/* ═══════════════════════ ANALYTICS TAB ═════════════════════ */}
          {activeTab === 'analytics' && (
            <div id="report-root">
              {/* Report scope filters */}
              <div className="no-print" style={{
                display: 'flex', gap: 14, alignItems: 'flex-end', flexWrap: 'wrap',
                background: 'var(--c-panel)', border: '1px solid var(--c-wire)',
                borderRadius: 10, padding: '14px 16px', marginBottom: 28,
              }}>
                <div style={{ minWidth: 240 }}>
                  <label style={labelStyle}>Match Scope</label>
                  <select value={scopeId} onChange={e => setScopeId(e.target.value)} style={inputStyle}>
                    <option value="all">All matches</option>
                    {matches.map(m => <option key={m.id} value={m.id}>{m.eventName}</option>)}
                  </select>
                </div>
                <div style={{ minWidth: 180 }}>
                  <label style={labelStyle}>Brand</label>
                  <select value={brandKey} onChange={e => setBrandKey(e.target.value)} style={inputStyle}>
                    <option value="all">All brands</option>
                    {brandOptions.map(b => <option key={b.key} value={b.key}>{b.name}</option>)}
                  </select>
                </div>
                {scopeId === 'all' && (
                  <>
                    <div>
                      <label style={labelStyle}>From</label>
                      <input type="date" value={repFrom} onChange={e => setRepFrom(e.target.value)} style={inputStyle} />
                    </div>
                    <div>
                      <label style={labelStyle}>To</label>
                      <input type="date" value={repTo} onChange={e => setRepTo(e.target.value)} style={inputStyle} />
                    </div>
                  </>
                )}
                <div style={{ flex: 1 }} />
                <button
                  onClick={exportPDF}
                  style={{
                    display: 'flex', alignItems: 'center', gap: 7,
                    background: 'var(--c-spark)', color: '#000',
                    border: 'none', borderRadius: 7,
                    padding: '10px 16px', fontSize: 12, fontWeight: 700, cursor: 'pointer',
                  }}
                >
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" /><polyline points="14 2 14 8 20 8" />
                  </svg>
                  Export PDF
                </button>
              </div>

              {/* Report header (visible in the printed PDF) */}
              <div style={{ marginBottom: 24 }}>
                <h2 style={{ fontSize: 19, fontWeight: 700, margin: '0 0 6px' }}>
                  Analytics Report — {scopeId === 'all' ? `All Matches${repFrom || repTo ? ` (${repFrom || '…'} → ${repTo || '…'})` : ''}` : scopeMatches[0]?.eventName}
                </h2>
                <div style={{ fontSize: 12, color: 'var(--c-ghost)' }}>
                  {brandKey !== 'all' ? `Brand: ${brandOptions.find(b => b.key === brandKey)?.name ?? brandKey} · ` : ''}
                  Generated {new Date().toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric' })} · Sightline
                </div>
              </div>

              {/* Scope KPIs */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4,1fr)', gap: 16, marginBottom: 36 }}>
                <KpiCard label="EMV" value={formatCurrency(scopeTotalEmv)} sub={scopeId === 'all' ? `${scopeMatches.length} matches in scope` : 'This match'} accent />
                <KpiCard label="Total Exposure" value={formatSeconds(scopeTotalExposure)} sub="Raw on-screen time" />
                <KpiCard label="Quality Exposure" value={formatSeconds(scopeTotalQuality)} sub={`${scopeTotalExposure ? Math.round(scopeTotalQuality / scopeTotalExposure * 100) : 0}% of raw exposure`} />
                <KpiCard label="Media value / exposure s" value={scopeTotalExposure ? formatCurrency(scopeTotalEmv / scopeTotalExposure) : '—'} sub="Media equivalency, not a sale price or ROI" />
              </div>

              {/* Single-match scope: time-series + distribution charts */}
              {chartResult && (
                <>
                  <Section title="Exposure Over Time">
                    <ExposureLineChart result={chartResult} />
                  </Section>
                  {brandKey === 'all' && (
                    <Section title="Exposure Distribution">
                      <ExposurePieChart result={chartResult} />
                    </Section>
                  )}

                  {/* Quality of each appearance — duration vs visibility */}
                  <Section title="Appearance Quality Map">
                    <ScatterChart
                      xLabel="Segment duration"
                      yLabel="Avg visibility"
                      formatX={v => formatSeconds(v)}
                      formatY={v => `${Math.round(v)}%`}
                      points={chartResult.logos.flatMap(l => l.segments.map(seg => ({
                        x: seg.endTime - seg.startTime,
                        y: seg.avgVisibility * 100,
                        color: getBrandColor(l.id),
                        label: l.name,
                        sub: `${formatSeconds(seg.startTime)} → ${formatSeconds(seg.endTime)}`,
                      })))}
                    />
                    <div style={{ fontSize: 12, color: 'var(--c-ghost)', padding: '10px 16px 0' }}>
                      Each dot is one on-screen appearance. Top-right = long, highly visible segments
                      (premium inventory); bottom-left = brief, low-visibility flashes.
                    </div>
                  </Section>

                  {/* Raw vs quality exposure per brand */}
                  <Section title="Exposure Quality by Brand">
                    <div style={{ background: 'var(--c-panel)', border: '1px solid var(--c-wire)', borderRadius: 10, padding: '14px 18px' }}>
                      {[...chartResult.logos].sort((a, b) => b.totalExposureSeconds - a.totalExposureSeconds).map(l => {
                        const maxExp = Math.max(...chartResult.logos.map(x => x.totalExposureSeconds), 1e-6)
                        const qFrac = l.totalExposureSeconds ? l.qualityExposureSeconds / l.totalExposureSeconds : 0
                        return (
                          <div key={l.id} style={{ display: 'flex', alignItems: 'center', gap: 14, padding: '7px 0' }}>
                            <div style={{ width: 160, fontSize: 12.5, fontWeight: 600, color: 'var(--c-ink)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                              {l.name}
                            </div>
                            <div style={{ flex: 1, height: 14, background: 'var(--c-wire)', borderRadius: 4, overflow: 'hidden', position: 'relative' }}>
                              <div style={{
                                position: 'absolute', inset: 0,
                                width: `${(l.totalExposureSeconds / maxExp) * 100}%`,
                                background: 'rgba(197,240,0,0.22)', borderRadius: 4,
                              }} />
                              <div style={{
                                position: 'absolute', top: 0, bottom: 0, left: 0,
                                width: `${(l.totalExposureSeconds / maxExp) * qFrac * 100}%`,
                                background: getBrandColor(l.id), borderRadius: 4,
                              }} />
                            </div>
                            <span className="num" style={{ fontSize: 12, color: 'var(--c-dim)', width: 120, textAlign: 'right' }}>
                              {formatSeconds(l.qualityExposureSeconds)} / {formatSeconds(l.totalExposureSeconds)}
                            </span>
                            <span className="num" style={{ fontSize: 12, fontWeight: 600, color: 'var(--c-spark)', width: 42, textAlign: 'right' }}>
                              {Math.round(qFrac * 100)}%
                            </span>
                          </div>
                        )
                      })}
                      <div style={{ fontSize: 11.5, color: 'var(--c-ghost)', marginTop: 10 }}>
                        Solid bar = quality (visibility-weighted) exposure inside the brand's total on-screen time (tinted).
                      </div>
                    </div>
                  </Section>
                </>
              )}

              {/* All-matches scope: SoV donut + brand trend + heatmap + comparison */}
              {!scopeResult && scopeMatches.length > 0 && (() => {
                const scopeBrands = aggregateBrands(scopeMatches)
                const scopeChrono = [...scopeMatches].sort((a, b) => new Date(a.date).getTime() - new Date(b.date).getTime())
                const scopeLabels = scopeChrono.map(m => new Date(m.date).toLocaleDateString('en-US', { month: 'short', day: 'numeric' }))
                const heatBrands = brandKey === 'all' ? scopeBrands.slice(0, 10) : scopeBrands.filter(b => b.key === brandKey)
                return (
                  <>
                    {brandKey === 'all' && (
                      <Section title="Share of Voice">
                        <DonutChart
                          centerLabel="Scope EMV"
                          format={v => formatCurrency(v)}
                          data={[
                            ...scopeBrands.slice(0, 8).map(b => ({ label: b.name, value: b.totalEmv, color: brandColor(b.key) })),
                            ...(scopeBrands.length > 8 ? [{
                              label: 'Other',
                              value: scopeBrands.slice(8).reduce((s, b) => s + b.totalEmv, 0),
                              color: '#52525B',
                            }] : []),
                          ]}
                        />
                      </Section>
                    )}

                    <Section title="EMV Trend by Brand">
                      <TrendChart
                        xLabels={scopeLabels}
                        format={v => formatCurrency(v)}
                        yLabel="EMV per match"
                        series={(brandKey === 'all' ? scopeBrands.slice(0, 5) : heatBrands).map(b => ({
                          name: b.name,
                          color: brandColor(b.key),
                          values: scopeChrono.map(m => brandEmvIn(m, b.key)),
                        }))}
                      />
                    </Section>

                    <Section title="Brand × Match Heatmap (EMV)">
                      <HeatmapGrid
                        rows={heatBrands.map(b => b.name)}
                        cols={scopeLabels}
                        values={heatBrands.map(b => scopeChrono.map(m => brandEmvIn(m, b.key)))}
                        format={v => v >= 1000 ? `$${Math.round(v / 1000)}k` : `$${Math.round(v)}`}
                        onCellClick={(_r, c) => { setSelectedMatchId(scopeChrono[c].id); setActiveTab('videos') }}
                      />
                      <div style={{ fontSize: 12, color: 'var(--c-ghost)', padding: '10px 16px 0' }}>
                        Click a cell to open that match's analysis.
                      </div>
                    </Section>

                    <Section title="Match Comparison">
                      <div style={{ background: 'var(--c-panel)', border: '1px solid var(--c-wire)', borderRadius: 10, padding: '10px 4px' }}>
                        {[...scopeMatches].sort((a, b) => b.totalEmv - a.totalEmv).map(m => {
                          const emv = brandKey === 'all' ? m.totalEmv : brandEmvIn(m, brandKey)
                          const maxEmv = Math.max(...scopeMatches.map(x => brandKey === 'all' ? x.totalEmv : brandEmvIn(x, brandKey)))
                          return (
                            <BarRow
                              key={m.id}
                              label={m.eventName}
                              sub={`${formatDate(m.date)} · ${formatSeconds(m.durationSeconds)}`}
                              value={formatCurrency(emv)}
                              frac={maxEmv ? emv / maxEmv : 0}
                              onClick={() => { setSelectedMatchId(m.id); setActiveTab('videos') }}
                            />
                          )
                        })}
                      </div>
                    </Section>
                  </>
                )
              })()}

              {/* Brand performance table — business metrics */}
              <Section title="Brand Performance">
                <div style={{ background: 'var(--c-panel)', border: '1px solid var(--c-wire)', borderRadius: 10, overflow: 'hidden' }}>
                  <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
                    <thead>
                      <tr style={{ borderBottom: '1px solid var(--c-wire)' }}>
                        {['Brand', 'EMV', 'SoV', 'Exposure', 'Screen', 'Quality Ratio', 'Avg Visibility', 'Value / s', 'Segments', ...(scopeResult ? [] : ['Matches'])].map(h => (
                          <th key={h} title={h === 'Screen' ? 'Screen seconds: detector presence of every kept detection, no visibility floor, each brand once per frame. Exposure drops detections below the floor; the precision of those below-floor detections is not verified.' : undefined} style={{
                            textAlign: h === 'Brand' ? 'left' : 'right',
                            padding: '12px 16px', fontSize: 10, fontWeight: 600,
                            letterSpacing: '0.08em', textTransform: 'uppercase', color: 'var(--c-ghost)',
                          }}>
                            {h}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {reportRows.map((r, i) => (
                        <tr key={r.key} style={{ borderBottom: i < reportRows.length - 1 ? '1px solid var(--c-wire)' : 'none' }}>
                          <td style={{ padding: '11px 16px', fontWeight: 600, color: 'var(--c-ink)' }}>{r.name}</td>
                          <td className="num" style={{ padding: '11px 16px', textAlign: 'right', color: 'var(--c-spark)', fontWeight: 600 }}>{formatCurrency(r.emv)}</td>
                          <td className="num" style={{ padding: '11px 16px', textAlign: 'right', color: 'var(--c-dim)' }}>{sovDenom ? (r.emv / sovDenom * 100).toFixed(1) : '0.0'}%</td>
                          <td className="num" style={{ padding: '11px 16px', textAlign: 'right', color: 'var(--c-dim)' }}>{formatSeconds(r.exposure)}</td>
                          <td className="num" style={{ padding: '11px 16px', textAlign: 'right', color: 'var(--c-dim)' }}>{r.screen != null ? formatSeconds(r.screen) : '—'}</td>
                          <td className="num" style={{ padding: '11px 16px', textAlign: 'right', color: 'var(--c-dim)' }}>{r.exposure ? Math.round(r.quality / r.exposure * 100) : 0}%</td>
                          <td className="num" style={{ padding: '11px 16px', textAlign: 'right', color: 'var(--c-dim)' }}>{(r.avgVis * 100).toFixed(0)}%</td>
                          <td className="num" style={{ padding: '11px 16px', textAlign: 'right', color: 'var(--c-dim)' }}>{r.exposure ? formatCurrency(r.emv / r.exposure) : '—'}</td>
                          <td className="num" style={{ padding: '11px 16px', textAlign: 'right', color: 'var(--c-dim)' }}>{r.segments}</td>
                          {!scopeResult && <td className="num" style={{ padding: '11px 16px', textAlign: 'right', color: 'var(--c-dim)' }}>{r.matches}</td>}
                        </tr>
                      ))}
                      {reportRows.length === 0 && (
                        <tr><td colSpan={10} style={{ padding: '24px 16px', textAlign: 'center', color: 'var(--c-ghost)' }}>No data for the current filters.</td></tr>
                      )}
                    </tbody>
                  </table>
                  {scopeResult?.screenSummary && (() => {
                    const shown = new Set(scopeResult.logos.map(l => l.class))
                    const hidden = scopeResult.screenSummary.brands.filter(b => !shown.has(b.class))
                    return hidden.length > 0 ? (
                      <div style={{ fontSize: 11.5, color: 'var(--c-ghost)', padding: '10px 16px' }}>
                        Seen only below the visibility floor (Screen seconds, no Exposure / EMV):{' '}
                        {hidden.map(b => `${b.name} ${formatSeconds(b.seconds)}`).join(' · ')}
                      </div>
                    ) : null
                  })()}
                </div>
                <div style={{ fontSize: 12, color: 'var(--c-ghost)', padding: '10px 16px 0' }}>
                  SoV = share of voice (brand EMV ÷ scope EMV) · Quality Ratio = visibility-weighted ÷ raw exposure ·
                  EMV/s = media value generated per second on screen.
                </div>
              </Section>

              {/* Scope highlights */}
              {reportRows.length > 0 && (
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 16, marginBottom: 32 }}>
                  <div style={{ background: 'var(--c-panel)', border: '1px solid var(--c-wire)', borderRadius: 10, padding: '16px 20px' }}>
                    <div style={{ fontSize: 10, color: 'var(--c-ghost)', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: 8 }}>
                      Most Exposed Brand
                    </div>
                    <div style={{ fontSize: 18, fontWeight: 700, color: 'var(--c-spark)' }}>
                      {reportRows.reduce((a, b) => a.exposure > b.exposure ? a : b).name}
                    </div>
                    <div style={{ fontSize: 12, color: 'var(--c-dim)', marginTop: 4 }}>
                      {formatSeconds(reportRows.reduce((a, b) => a.exposure > b.exposure ? a : b).exposure)} total exposure
                    </div>
                  </div>
                  <div style={{ background: 'var(--c-panel)', border: '1px solid var(--c-wire)', borderRadius: 10, padding: '16px 20px' }}>
                    <div style={{ fontSize: 10, color: 'var(--c-ghost)', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: 8 }}>
                      Highest Visibility
                    </div>
                    <div style={{ fontSize: 18, fontWeight: 700, color: 'var(--c-ink)' }}>
                      {reportRows.reduce((a, b) => a.avgVis > b.avgVis ? a : b).name}
                    </div>
                    <div style={{ fontSize: 12, color: 'var(--c-dim)', marginTop: 4 }}>
                      {(reportRows.reduce((a, b) => a.avgVis > b.avgVis ? a : b).avgVis * 100).toFixed(0)}% avg visibility
                    </div>
                  </div>
                  <div style={{ background: 'var(--c-panel)', border: '1px solid var(--c-wire)', borderRadius: 10, padding: '16px 20px' }}>
                    <div style={{ fontSize: 10, color: 'var(--c-ghost)', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: 8 }}>
                      Best EMV Efficiency
                    </div>
                    <div style={{ fontSize: 18, fontWeight: 700, color: 'var(--c-spark)' }}>
                      {reportRows.filter(r => r.exposure > 0).reduce((a, b) => a.emv / a.exposure > b.emv / b.exposure ? a : b, reportRows[0]).name}
                    </div>
                    <div style={{ fontSize: 12, color: 'var(--c-dim)', marginTop: 4 }}>
                      Highest media value per second
                    </div>
                  </div>
                </div>
              )}

              {/* Methodology note */}
              <div style={{
                padding: '16px 20px',
                background: 'var(--c-panel)',
                border: '1px solid var(--c-wire)',
                borderRadius: 8,
                fontSize: 12,
                color: 'var(--c-ghost)',
                lineHeight: 1.7,
              }}>
                <strong style={{ color: 'var(--c-dim)', fontWeight: 600 }}>Methodology · </strong>
                EMV = Quality Exposure × (CPM / 1000) × Audience × Placement Multiplier.
                Quality Exposure is calculated per segment as Duration × Avg Visibility Score × Duration Weight.
                Visibility score incorporates bounding box size, screen position (Gaussian), detection confidence, and OBB orientation penalty.
                Based on ExposureEngine methodology (arxiv 2510.04739) and Relo Metrics industry standard.
              </div>
            </div>
          )}

          {/* ═══════════════════════ BODY TAB ══════════════════════════ */}
          {activeTab === 'body' && (
            <>
              <div style={{ fontSize: 12, color: 'var(--c-ghost)', marginBottom: 18 }}>
                Showing body-zone exposure for: <strong style={{ color: 'var(--c-dim)' }}>{result.eventName}</strong>
                {' '}— change the match in the Match Videos tab.
              </div>

              {result.bodysegAvailable && (
                <Section title="Body-Part Segmentation — DensePose">
                  <div style={{ background: 'var(--c-panel)', border: '1px solid var(--c-wire)', borderRadius: 10, padding: 12 }}>
                    <video
                      key={`seg-${result.id}`}
                      src={bodysegVideoUrl(result.id)}
                      controls
                      playsInline
                      style={{ width: '100%', borderRadius: 8, display: 'block', background: '#000' }}
                    />
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px 14px', marginTop: 12 }}>
                      {[
                        ['Head', '#FF6347'], ['Torso', '#3CB44B'], ['Upper Arm', '#0082C8'],
                        ['Lower Arm', '#911EB4'], ['Hands', '#F58230'], ['Upper Leg', '#FFE119'],
                        ['Lower Leg', '#46F0F0'], ['Feet', '#F032E6'],
                      ].map(([name, color]) => (
                        <div key={name} style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                          <span style={{ width: 11, height: 11, borderRadius: 3, background: color }} />
                          <span style={{ fontSize: 12, color: 'var(--c-dim)' }}>
                            {name}
                            {result.bodysegGroups?.[name] != null && (
                              <span className="num" style={{ color: 'var(--c-ghost)', marginLeft: 5 }}>
                                {result.bodysegGroups[name]}%
                              </span>
                            )}
                          </span>
                        </div>
                      ))}
                    </div>
                    <div style={{ fontSize: 12, color: 'var(--c-ghost)', marginTop: 10 }}>
                      Every player pixel mapped to a body region (DensePose, 24 surface parts grouped into 8).
                      Percentages are share of segmented player pixels across analysed frames.
                    </div>
                  </div>
                </Section>
              )}

              <Section title="Body Zone Exposure Analysis">
                <BodySegmentation3D zones={result.bodyZones} />
              </Section>
            </>
          )}

        </div>
      </div>
    </div>
  )
}
