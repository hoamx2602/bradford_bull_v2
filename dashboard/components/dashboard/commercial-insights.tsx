'use client'

// Commercial Insights tab (design/17, 19): the kit with the share of exposure of
// each section, for one match or a season. Percentages only, no money.

import { useCallback, useEffect, useState } from 'react'
import Link from 'next/link'
import MatchInfoFields from '@/components/match-info-fields'
import KitMap, { type Compare } from '@/components/kit/kit-map'
import { KpiCard, Section } from '@/components/dashboard/ui'
import { AudienceChart, Bullets, GroupTable, SectionTable, note, panel, signed } from '@/components/dashboard/commercial-parts'
import { getMatchCommercial, getSeasonCommercial, saveMatchInfo } from '@/lib/api'
import { formatNumber } from '@/lib/utils'
import type { KitMap as KitMapData, MatchCommercial, MatchEntry, MatchInfo, SeasonCommercial } from '@/lib/types'

interface Props {
  matches: MatchEntry[]
  initialId: string
  enabled: boolean
}

const button: React.CSSProperties = {
  fontSize: 13, fontWeight: 600, padding: '8px 16px', borderRadius: 7,
  border: '1px solid var(--c-wire)', background: 'transparent', color: 'var(--c-ink)', textDecoration: 'none',
}
const count = (v: number | null) => (v == null ? '—' : formatNumber(Math.round(v)))
const plural = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`

function Toggle<T extends string>({ value, options, onChange }: { value: T; options: [T, string][]; onChange: (v: T) => void }) {
  return (
    <div style={{ display: 'flex', gap: 4 }}>
      {options.map(([v, text]) => (
        <button key={v} aria-pressed={value === v} onClick={() => onChange(v)} style={{ ...button, padding: '7px 13px', background: value === v ? 'var(--c-wire-s)' : 'transparent' }}>{text}</button>
      ))}
    </div>
  )
}

/** The map, what its arrows mean, and the same figures as a table. */
function KitReport({ map, scope }: { map: KitMapData; scope: 'match' | 'season' }) {
  const [wanted, setWanted] = useState<Compare>('matches')
  const has = { matches: map.sections.some(s => s.changePct != null), league: map.sections.some(s => s.leagueChangePct != null) }
  const compare: Compare | null = has[wanted] ? wanted : has.matches ? 'matches' : has.league ? 'league' : null
  const others = scope === 'match' ? plural(map.referenceMatches, 'other full match', 'other full matches') + ' in this kit' : 'the season before'
  if (!map.sections.length) {
    return <div style={panel}>No sections are drawn on the {map.name} kit yet. <Link href={`/kit-setup?kit=${map.kit}&from=${map.validFrom ?? ''}`} style={{ color: 'var(--c-spark)' }}>Draw them in Kit Setup</Link>.</div>
  }
  return (
    <>
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 12, marginBottom: 14 }}>
        <div style={{ marginRight: 'auto' }}>
          <div style={{ fontSize: 20, fontWeight: 700, lineHeight: 1.3 }}>{map.name} kit, {map.season}</div>
          <div style={{ fontSize: 13, color: '#A8A8A8' }}>
            Share of the exposure of all sponsors on the kit, {scope === 'match' ? 'this match' : `average of ${map.clips ? plural(map.matches, 'clip', 'clips') : plural(map.matches, 'full match', 'full matches')}`}.
            {compare && ` Arrows: against ${compare === 'matches' ? others : 'the share this position has in the league report'}.`}
          </div>
        </div>
        {has.matches && has.league && (
          <Toggle value={compare ?? 'matches'} onChange={setWanted} options={[['matches', scope === 'match' ? 'Other matches' : 'Last season'], ['league', 'League']]} />
        )}
        <Link href={`/kit-setup?kit=${map.kit}&from=${map.validFrom ?? ''}`} style={button}>Edit sections</Link>
      </div>
      <KitMap key={`${map.validFrom}/${map.kit}`} map={map} compare={compare ?? 'matches'} season={scope === 'season'} />
      <div style={{ height: 24 }} />
      <SectionTable sections={map.sections} compare={compare} season={scope === 'season'} />
    </>
  )
}

function notes(map: KitMapData, scope: 'match' | 'season'): string[] {
  const out: string[] = []
  const unseen = map.sections.filter(s => s.brands.length && !s.seen).map(s => s.name)
  if (unseen.length) out.push(`Not seen: ${unseen.join(', ')}. This can be the detection model rather than the position.`)
  if (scope === 'season' && map.clips) out.push('There is no full match in this kit yet. These are averages of short clips, so treat them as indicative.')
  if (map.otherModel) out.push(`${plural(map.otherModel, 'full match was', 'full matches were')} analysed with another detection model and left out of the comparison. Run ${map.otherModel === 1 ? 'it' : 'them'} again to include ${map.otherModel === 1 ? 'it' : 'them'}.`)
  if (scope === 'match' && !map.referenceMatches) out.push('There is no other comparable full match in this kit yet, so there is no average or maximum.')
  return out
}

function MatchDetails({ data, onSaved }: { data: MatchCommercial; onSaved: () => void }) {
  const [draft, setDraft] = useState<MatchInfo>(data.matchInfo)
  const [state, setState] = useState('')
  const save = async () => {
    setState('Saving…')
    try { await saveMatchInfo(data.analysisId, draft); setState('Saved'); onSaved() }
    catch (e) { setState(e instanceof Error ? e.message : 'Could not save') }
  }
  return (
    <div style={panel}>
      <MatchInfoFields value={draft} onChange={setDraft} />
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginTop: 14 }}>
        <button style={button} onClick={save}>Save match details</button>
        <span style={{ fontSize: 12.5, color: '#A8A8A8' }}>{state}</span>
      </div>
    </div>
  )
}

function SeasonAudience({ d }: { d: SeasonCommercial }) {
  const a = d.audience
  if (a.average == null) return null
  return (
    <Section title="Audience">
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: 14, marginBottom: 14 }}>
        <KpiCard label="Average audience" value={count(a.average)} accent
          sub={a.changePct != null ? `${signed(a.changePct)} on ${a.previousSeason}` : `${plural(a.matches, 'match', 'matches')} with a source`} />
        <KpiCard label="Cumulative audience" value={count(a.cumulative)} sub={a.previousCumulative != null ? `${a.previousSeason}: ${count(a.previousCumulative)}` : undefined} />
        {a.leagueAverage != null && <KpiCard label="League average" value={count(a.leagueAverage)} sub={a.leagueSeason ?? undefined} />}
      </div>
      {a.matches > 1 && <AudienceChart current={a.byRound} previous={a.previousByRound} average={a.average} season={d.season || 'All seasons'} previousSeason={a.previousSeason} />}
      <div style={{ display: 'grid', gap: 14, marginTop: 14 }}>
        {d.byChannel.length > 1 && <GroupTable title="Channel" groups={d.byChannel} />}
        {d.byResult.length > 0 && <GroupTable title="Result" groups={d.byResult} />}
      </div>
    </Section>
  )
}

export default function CommercialInsights({ matches, initialId, enabled }: Props) {
  const [scope, setScope] = useState<'match' | 'season'>('match')
  const [id, setId] = useState(initialId)
  const [season, setSeason] = useState('')
  const [competition, setCompetition] = useState('')
  const [kit, setKit] = useState('')                  // '' = the kit worn most
  const [match, setMatch] = useState<MatchCommercial | null>(null)
  const [overall, setOverall] = useState<SeasonCommercial | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [version, setVersion] = useState(0)
  const reload = useCallback(() => setVersion(v => v + 1), [])

  useEffect(() => {
    if (!enabled) return
    let stale = false   // a slower answer for an earlier choice must not overwrite this one
    setLoading(true); setError('')
    const load = scope === 'match'
      ? getMatchCommercial(id).then(d => { if (!stale) setMatch(d) })
      : getSeasonCommercial(season, competition, kit).then(d => { if (!stale) setOverall(d) })
    load.catch(e => { if (!stale) setError(e instanceof Error ? e.message : 'Could not load') })
      .finally(() => { if (!stale) setLoading(false) })
    return () => { stale = true }
  }, [enabled, scope, id, season, competition, kit, version])

  if (!enabled) {
    return <div style={{ ...panel, textAlign: 'center', color: '#A8A8A8' }}>Commercial insights need the analysis backend (demo data shown).</div>
  }

  const data = scope === 'match' ? match : overall
  return (
    <div>
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 12, marginBottom: 22 }}>
        <Toggle value={scope} onChange={setScope} options={[['match', 'One match'], ['season', 'Season']]} />
        {scope === 'match' ? (
          <select aria-label="Match" value={id} onChange={e => setId(e.target.value)} style={{ width: 420, maxWidth: '100%' }}>
            {matches.map(m => <option key={m.id} value={m.id}>{m.eventName} ({m.date.slice(0, 10)})</option>)}
          </select>
        ) : (
          <>
            <select aria-label="Season" value={season} onChange={e => setSeason(e.target.value)} style={{ width: 160 }}>
              <option value="">All seasons</option>
              {overall?.seasons.map(s => <option key={s} value={s}>{s}</option>)}
            </select>
            <select aria-label="Competition" value={competition} onChange={e => setCompetition(e.target.value)} style={{ width: 200 }}>
              <option value="">All competitions</option>
              {overall?.competitions.map(s => <option key={s} value={s}>{s}</option>)}
            </select>
            <Toggle value={kit || overall?.kitMap.kit || 'home'} onChange={setKit} options={[['home', 'Home kit'], ['away', 'Away kit']]} />
          </>
        )}
      </div>

      {error && <div role="alert" style={{ ...panel, marginBottom: 20, borderColor: '#FF7A85' }}>{error}</div>}
      {!data && !error && <div style={{ ...panel, color: '#A8A8A8' }}>Loading…</div>}

      {data && (
        <div style={{ opacity: loading ? 0.5 : 1, transition: 'opacity 0.15s' }}>
          <div style={{ marginBottom: 32 }}><KitReport map={data.kitMap} scope={scope} /></div>
          {scope === 'season' && overall && <SeasonAudience d={overall} />}
          {scope === 'match' && match && (
            <Section title="Match details">
              <MatchDetails key={match.analysisId} data={match} onSaved={reload} />
              {match.audienceReference && <p style={note}>Audience {count(match.audience)}; {match.audienceReference.label} average {count(match.audienceReference.average)}.</p>}
            </Section>
          )}
          <Section title="Notes on this data">
            <div style={panel}><Bullets empty="Nothing to add."
              items={[...notes(data.kitMap, scope), ...data.gaps.filter(g => !g.startsWith('Never detected'))]} /></div>
          </Section>
        </div>
      )}
    </div>
  )
}
