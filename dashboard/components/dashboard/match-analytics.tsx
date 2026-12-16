'use client'

// Full analytics of one match: brand chart, where on the kit, time charts, logo
// clips. The team-filter view is a debug aid behind a button.

import { useEffect, useState } from 'react'
import ExposureLineChart from '@/components/dashboard/exposure-line-chart'
import ExposurePieChart from '@/components/dashboard/exposure-pie-chart'
import LocationTable from '@/components/dashboard/location-table'
import LogoTable from '@/components/dashboard/logo-table'
import SegmentsPanel from '@/components/dashboard/segments-panel'
import KitMap from '@/components/kit/kit-map'
import { SectionTable } from '@/components/dashboard/commercial-parts'
import { ChartCard, Pick, RankBars, button, dim } from '@/components/dashboard/controls'
import { getMatchCommercial, teamdetVideoUrl } from '@/lib/api'
import { pct, useShareOnly } from '@/lib/prefs'
import { formatCurrency, formatSeconds, currencyOf } from '@/lib/utils'
import type { AnalysisResult, MatchCommercial, MatchEntry } from '@/lib/types'

type BrandMetric = 'emv' | 'exposure' | 'quality' | 'visibility' | 'segments'

function BrandBreakdown({ result }: { result: AnalysisResult }) {
  const [metric, setMetric] = useState<BrandMetric>('exposure')
  const [table, setTable] = useState(false)
  const share = useShareOnly()
  const emvTotal = result.logos.reduce((s, l) => s + l.emvUsd, 0)
  const currency = currencyOf([result])
  const bars = result.logos.map(l => {
    const value = {
      emv: l.emvUsd, exposure: l.totalExposureSeconds, quality: l.qualityExposureSeconds,
      visibility: l.avgVisibilityScore, segments: l.segmentCount,
    }[metric]
    const text = metric === 'emv' ? (share ? pct(value, emvTotal) : formatCurrency(value, currency)) : metric === 'visibility' ? `${Math.round(value * 100)}%`
      : metric === 'segments' ? String(value) : formatSeconds(value)
    return { key: l.id, label: l.name, value, text }
  }).sort((a, b) => b.value - a.value)
  return (
    <ChartCard title="Brand breakdown" controls={<>
      <Pick label="Figure" value={metric} onChange={setMetric} width={190} options={[
        ['exposure', 'Exposure time'], ['quality', 'Quality exposure'], ['emv', share ? 'EMV share' : 'EMV'], ['visibility', 'Average visibility'], ['segments', 'Appearances']]} />
      <button style={button} aria-pressed={table} onClick={() => setTable(!table)}>{table ? 'Chart' : 'Table'}</button>
    </>}>
      {table ? <div style={{ overflowX: 'auto' }}><LogoTable logos={result.logos} /></div> : <RankBars bars={bars} />}
    </ChartCard>
  )
}

/** The same picture as Commercial Insights: each kit position on the shirt. */
function Locations({ analysisId, enabled }: { analysisId: string; enabled: boolean }) {
  const [data, setData] = useState<MatchCommercial | null>(null)
  const [error, setError] = useState('')
  const [detail, setDetail] = useState(false)
  useEffect(() => {
    if (!enabled) return
    let stale = false
    getMatchCommercial(analysisId).then(d => { if (!stale) setData(d) })
      .catch(e => { if (!stale) setError(e instanceof Error ? e.message : 'Could not load') })
    return () => { stale = true }
  }, [analysisId, enabled])

  const map = data?.kitMap
  const compare = map?.sections.some(s => s.changePct != null) ? 'matches' as const : 'league' as const
  return (
    <ChartCard title="Location breakdown"
      note={map ? `${map.name} kit. Share of the exposure of all sponsors on the kit.` : undefined}
      controls={map && <button style={button} aria-pressed={detail} onClick={() => setDetail(!detail)}>{detail ? 'Hide location table' : 'Location table'}</button>}>
      {!enabled ? <div style={dim}>Needs the analysis backend (demo data shown).</div>
        : error ? <div role="alert" style={dim}>{error}</div>
        : !map ? <div style={dim}>Loading…</div>
        : <>
            <KitMap map={map} compare={compare} season={false} />
            <div style={{ marginTop: 16 }}><SectionTable sections={map.sections} compare={compare} season={false} /></div>
            {detail && <div style={{ marginTop: 16 }}><LocationTable analysisId={analysisId} enabled={enabled} /></div>}
          </>}
    </ChartCard>
  )
}

export default function MatchAnalytics({ match, usingBackend }: { match: MatchEntry; usingBackend: boolean }) {
  const r = match.result
  const [debug, setDebug] = useState(false)
  const notes = (r.health ?? []).filter(f => f.level === 'amber')
  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'flex-end', margin: '0 0 12px' }}>
        {(r.teamdetAvailable || r.teamFilter || notes.length > 0) && (
          <button style={{ ...button, fontSize: 11.5, color: 'var(--c-dim)' }} aria-pressed={debug} onClick={() => setDebug(!debug)}>
            System checks
          </button>
        )}
      </div>

      {debug && (
        <ChartCard title="System checks" note="For checking the analysis itself, not a sponsorship figure.">
          {notes.map(f => <div key={f.code} style={{ ...dim, marginBottom: 6 }}>{f.message}</div>)}
          {r.teamFilter && (
            <div style={{ ...dim, marginBottom: 10 }}>
              {r.teamFilter.enabled
                ? `Team filter: ${r.teamFilter.kept} detections kept, ${r.teamFilter.dropped} dropped.`
                : `Team filter failed, all detections counted. ${r.teamFilter.error ?? ''}`}
            </div>
          )}
          {r.teamdetAvailable && <>
            <video src={teamdetVideoUrl(r.id)} controls playsInline style={{ width: '100%', borderRadius: 8, background: '#000' }} />
            <div style={{ ...dim, marginTop: 8 }}>Team detection: yellow is the target team, grey is others and referees, blue is undecided.</div>
          </>}
        </ChartCard>
      )}

      <BrandBreakdown result={r} />
      <Locations analysisId={r.id} enabled={usingBackend} />
      <ChartCard title="Exposure over time"><ExposureLineChart result={r} /></ChartCard>
      <ChartCard title="Exposure distribution"><ExposurePieChart result={r} /></ChartCard>
      <ChartCard title="Logo clips" note="Pick a clip to play it and see when each logo is on screen.">
        <SegmentsPanel analysisId={r.id} enabled={usingBackend} />
      </ChartCard>
    </div>
  )
}
