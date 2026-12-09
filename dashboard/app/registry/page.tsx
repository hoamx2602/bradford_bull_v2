'use client'

// Registry onboarding (design/11 Phase 3a.3, design/13): which league / club
// packs are loaded, what the validator says about them, upload of a new Club
// Pack (zip), and the candidate-brand lookup the day-0 matcher uses.

import { useCallback, useEffect, useMemo, useState } from 'react'
import Nav from '@/components/nav'
import {
  getRegistry, validateRegistry, getCandidates, uploadClubPack,
  getArtefacts, buildArtefacts, artefactReviewUrl,
} from '@/lib/api'
import type {
  RegistrySummary, RegistryIssue, RegistryCandidates, ClubUploadResult, ClubArtefacts,
} from '@/lib/types'

const th: React.CSSProperties = {
  padding: '9px 12px', textAlign: 'left', fontSize: 10, fontWeight: 600,
  letterSpacing: '0.08em', textTransform: 'uppercase', color: 'var(--c-dim)',
  borderBottom: '1px solid var(--c-wire)', whiteSpace: 'nowrap',
}
const td: React.CSSProperties = { padding: '8px 12px', fontSize: 13, borderBottom: '1px solid var(--c-wire)', verticalAlign: 'top' }
const primaryBtn: React.CSSProperties = {
  fontSize: 13, fontWeight: 700, padding: '9px 18px', borderRadius: 7, border: 'none',
  background: 'var(--c-spark)', color: '#000', cursor: 'pointer', whiteSpace: 'nowrap',
}
const ghostBtn: React.CSSProperties = {
  fontSize: 12, padding: '7px 13px', borderRadius: 7, cursor: 'pointer',
  background: 'transparent', color: 'var(--c-dim)', border: '1px solid var(--c-wire)', whiteSpace: 'nowrap',
}
const ERROR_RED = '#FF5A5A'
const WARN_AMBER = '#F5B841'

function Section({ title, right, children }: { title: string; right?: React.ReactNode; children: React.ReactNode }) {
  return (
    <section style={{ marginBottom: 40 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 16 }}>
        <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: '0.1em', textTransform: 'uppercase', color: 'var(--c-dim)' }}>
          {title}
        </div>
        <div style={{ flex: 1, height: 1, background: 'var(--c-wire)' }} />
        {right}
      </div>
      {children}
    </section>
  )
}

function Level({ level }: { level: RegistryIssue['level'] }) {
  const c = level === 'error' ? ERROR_RED : WARN_AMBER
  return (
    <span style={{ fontSize: 10, fontWeight: 700, letterSpacing: '0.06em', textTransform: 'uppercase', color: c, border: `1px solid ${c}`, borderRadius: 4, padding: '1px 6px' }}>
      {level}
    </span>
  )
}

function IssueTable({ issues }: { issues: RegistryIssue[] }) {
  if (!issues.length) return <div style={{ fontSize: 13, color: 'var(--c-dim)' }}>No issues.</div>
  return (
    <table style={{ width: '100%', borderCollapse: 'collapse' }}>
      <thead><tr><th style={th}>Level</th><th style={th}>Code</th><th style={th}>Where</th><th style={th}>Message</th></tr></thead>
      <tbody>
        {issues.map((i, n) => (
          <tr key={n}>
            <td style={td}><Level level={i.level} /></td>
            <td style={{ ...td, fontFamily: 'monospace', fontSize: 12 }}>{i.code}</td>
            <td style={{ ...td, fontFamily: 'monospace', fontSize: 12, color: 'var(--c-dim)' }}>{i.where}</td>
            <td style={td}>{i.message}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function UploadResult({ r }: { r: ClubUploadResult }) {
  if (r.status === 'unusable') {
    return <div style={{ color: ERROR_RED, fontSize: 13 }}>Pack not readable: {r.detail}</div>
  }
  const head = r.status === 'stored'
    ? <div style={{ color: 'var(--c-spark)', fontSize: 13, marginBottom: 12 }}>Stored {r.club}, valid from {r.validFrom}.{r.issues.length ? ' Warnings below.' : ''}</div>
    : <div style={{ color: ERROR_RED, fontSize: 13, marginBottom: 12 }}>Rejected {r.club}: fix the errors below and upload again. Nothing was stored.</div>
  return <div>{head}{r.issues.length > 0 && <IssueTable issues={r.issues} />}</div>
}

function ArtefactsPanel({ club }: { club: string }) {
  const [a, setA] = useState<ClubArtefacts | null>(null)
  const [err, setErr] = useState('')

  const refresh = useCallback(async () => {
    if (!club) return
    try { setA(await getArtefacts(club)); setErr('') } catch (e) { setErr(e instanceof Error ? e.message : String(e)) }
  }, [club])
  useEffect(() => { refresh() }, [refresh])
  useEffect(() => {                       // poll while a build runs in the background
    if (a?.status !== 'building') return
    const t = setTimeout(refresh, 3000)
    return () => clearTimeout(t)
  }, [a, refresh])

  const build = async () => {
    try { setA(await buildArtefacts(club)) } catch (e) { setErr(e instanceof Error ? e.message : String(e)) }
  }

  if (err) return <div style={{ color: ERROR_RED, fontSize: 13 }}>{err}</div>
  if (!a) return null
  const s = a.summary
  return (
    <div>
      <div style={{ display: 'flex', gap: 12, alignItems: 'center', marginBottom: 14, fontSize: 13 }}>
        <span>Status: <b>{a.status}</b>{s ? ` · built ${s.builtAt.replace('T', ' ').slice(0, 16)} UTC` : ''}</span>
        <button style={{ ...ghostBtn, opacity: a.status === 'building' ? 0.4 : 1 }} disabled={a.status === 'building'} onClick={build}>
          {a.status === 'missing' ? 'Build' : 'Rebuild'}
        </button>
      </div>
      {a.status === 'failed' && <div style={{ color: ERROR_RED, fontSize: 13 }}>{a.error}</div>}
      {s && (
        <>
          <div style={{ fontSize: 12, color: 'var(--c-dim)', marginBottom: 10 }}>
            {Object.keys(s.renders).length} brands, {Object.values(s.renders).reduce((x, y) => x + y, 0)} reference renders
            {s.noArtwork.length > 0 && <span style={{ color: WARN_AMBER }}> · no artwork: {s.noArtwork.join(', ')}</span>}
            {s.skippedFiles.length > 0 && <span style={{ color: WARN_AMBER }}> · unreadable: {s.skippedFiles.join(', ')}</span>}
          </div>
          {a.kitColours && Object.entries(a.kitColours).map(([kit, cols]) => (
            <div key={kit} style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 6, fontSize: 12 }}>
              <span style={{ width: 60, color: 'var(--c-dim)' }}>{kit}</span>
              {cols.map((c, i) => (
                <span key={i} title={`rgb ${c.rgb.join(', ')} · Lab ${c.lab.join(', ')}`}
                  style={{ width: 22, height: 22, borderRadius: 4, border: '1px solid var(--c-wire-s)', background: `rgb(${c.rgb.join(',')})` }} />
              ))}
            </div>
          ))}
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={artefactReviewUrl(club, s.builtAt)} alt={`Reference gallery of ${club}`}
            style={{ marginTop: 12, maxWidth: '100%', borderRadius: 6, border: '1px solid var(--c-wire)' }} />
        </>
      )}
    </div>
  )
}

export default function RegistryPage() {
  const [summary, setSummary] = useState<RegistrySummary | null>(null)
  const [issues, setIssues] = useState<RegistryIssue[]>([])
  const [onlyErrors, setOnlyErrors] = useState(false)
  const [error, setError] = useState('')
  const [file, setFile] = useState<File | null>(null)
  const [uploading, setUploading] = useState(false)
  const [upload, setUpload] = useState<ClubUploadResult | null>(null)
  const [club, setClub] = useState('')
  const [kit, setKit] = useState('')
  const [slot, setSlot] = useState('')
  const [cands, setCands] = useState<RegistryCandidates | null>(null)
  const [candErr, setCandErr] = useState('')

  const load = useCallback(async () => {
    setError('')
    try {
      const [s, i] = await Promise.all([getRegistry(), validateRegistry()])
      setSummary(s); setIssues(i)
      if (s.clubs.length && !club) {
        setClub(s.clubs[0].club)
        setKit(s.clubs[0].versions.at(-1)?.kits[0] ?? '')
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not load the registry (is the backend running?)')
    }
  }, [club])
  useEffect(() => { load() }, [load])

  const kits = useMemo(
    () => summary?.clubs.find(c => c.club === club)?.versions.at(-1)?.kits ?? [], [summary, club])

  const doUpload = async () => {
    if (!file) return
    setUploading(true); setUpload(null)
    try {
      const r = await uploadClubPack(file)
      setUpload(r)
      if (r.status === 'stored') await load()
    } catch (e) {
      setUpload({ status: 'unusable', detail: e instanceof Error ? e.message : String(e) })
    } finally {
      setUploading(false)
    }
  }

  const lookup = async () => {
    setCandErr(''); setCands(null)
    try {
      setCands(await getCandidates(club, kit, slot || undefined))
    } catch (e) {
      setCandErr(e instanceof Error ? e.message : String(e))
    }
  }

  const shown = onlyErrors ? issues.filter(i => i.level === 'error') : issues

  return (
    <div style={{ minHeight: '100vh' }}>
      <Nav />
      <main style={{ maxWidth: 1280, margin: '0 auto', padding: '32px 24px' }}>
        <h1 style={{ fontSize: 22, fontWeight: 700, marginBottom: 6 }}>Registry</h1>
        <p style={{ fontSize: 13, color: 'var(--c-dim)', marginBottom: 32, maxWidth: 760 }}>
          League rules, club kits and sponsors, and fixtures. A new club is onboarded by uploading its Club Pack:
          a zip with <code>club.yaml</code> and the kit pictures and logo files it names. Packs with errors are rejected.
        </p>
        {error && <div style={{ color: ERROR_RED, fontSize: 13, marginBottom: 24 }}>{error}</div>}

        <Section title="Packs" right={summary && (
          <span style={{ fontSize: 12, color: 'var(--c-dim)' }}>
            {summary.fixtures} fixtures · <span style={{ color: summary.errors ? ERROR_RED : 'inherit' }}>{summary.errors} errors</span> · {summary.warnings} warnings
          </span>
        )}>
          {summary && (
            <table style={{ width: '100%', borderCollapse: 'collapse' }}>
              <thead><tr>
                <th style={th}>Club</th><th style={th}>League</th><th style={th}>Valid from</th><th style={th}>Season</th>
                <th style={th}>Kits</th><th style={th}>Brands</th><th style={th}>Placements</th><th style={th}>Origin</th>
              </tr></thead>
              <tbody>
                {summary.clubs.flatMap(c => c.versions.map(v => (
                  <tr key={`${c.club}-${v.validFrom}`}>
                    <td style={td}>{c.name} <span style={{ color: 'var(--c-dim)', fontSize: 11 }}>({c.club})</span></td>
                    <td style={td}>{c.league}</td>
                    <td style={td}>{v.validFrom}</td>
                    <td style={td}>{v.season}</td>
                    <td style={td}>{v.kits.join(', ')}</td>
                    <td style={td}>{v.brands}</td>
                    <td style={{ ...td, color: 'var(--c-dim)', fontSize: 12 }}>{v.placementsSource}</td>
                    <td style={{ ...td, color: 'var(--c-dim)' }}>{v.origin}</td>
                  </tr>
                )))}
              </tbody>
            </table>
          )}
          {summary && summary.leagues.length > 0 && (
            <div style={{ fontSize: 12, color: 'var(--c-dim)', marginTop: 10 }}>
              Leagues: {summary.leagues.map(l => `${l.league} (${l.versions.map(v => `${v.season}, ${v.slots} slots`).join('; ')})`).join(' · ')}
            </div>
          )}
        </Section>

        <Section title="Upload a club pack">
          <div style={{ display: 'flex', gap: 12, alignItems: 'center', marginBottom: 16 }}>
            <input type="file" accept=".zip,application/zip" style={{ width: 420 }} onChange={e => { setFile(e.target.files?.[0] ?? null); setUpload(null) }} />
            <button style={{ ...primaryBtn, opacity: file && !uploading ? 1 : 0.4 }} disabled={!file || uploading} onClick={doUpload}>
              {uploading ? 'Checking…' : 'Validate and store'}
            </button>
          </div>
          {upload && <UploadResult r={upload} />}
        </Section>

        <Section title="Validation" right={
          <label style={{ fontSize: 12, color: 'var(--c-dim)', display: 'flex', gap: 6, alignItems: 'center', whiteSpace: 'nowrap' }}>
            <input type="checkbox" style={{ width: 'auto' }} checked={onlyErrors} onChange={e => setOnlyErrors(e.target.checked)} /> errors only
            <button style={{ ...ghostBtn, marginLeft: 8 }} onClick={load}>Re-check</button>
          </label>
        }>
          <IssueTable issues={shown} />
        </Section>

        <Section title="Club artefacts">
          <p style={{ fontSize: 12, color: 'var(--c-dim)', marginBottom: 12 }}>
            Built from the pack after an upload: kit colours and the reference gallery the day-0 matcher compares logos with.
            Check each row: the logo, then renders from small to large.
          </p>
          <select value={club} style={{ width: 220, marginBottom: 12 }} onChange={e => { setClub(e.target.value); setKit(''); setCands(null) }}>
            {summary?.clubs.map(c => <option key={c.club} value={c.club}>{c.name}</option>)}
          </select>
          <ArtefactsPanel club={club} />
        </Section>

        <Section title="Candidate brands">
          <p style={{ fontSize: 12, color: 'var(--c-dim)', marginBottom: 12 }}>
            The brands the matcher may assign to a logo on this club&apos;s kit, optionally at one slot (league-mandatory logos included).
          </p>
          <div style={{ display: 'flex', gap: 10, alignItems: 'center', marginBottom: 14 }}>
            <select value={club} style={{ width: 220 }} onChange={e => { setClub(e.target.value); setKit(''); setCands(null) }}>
              {summary?.clubs.map(c => <option key={c.club} value={c.club}>{c.name}</option>)}
            </select>
            <select value={kit} style={{ width: 140 }} onChange={e => setKit(e.target.value)}>
              <option value="">kit…</option>
              {kits.map(k => <option key={k} value={k}>{k}</option>)}
            </select>
            <input placeholder="slot (optional)" value={slot} onChange={e => setSlot(e.target.value)} style={{ width: 180 }} />
            <button style={{ ...ghostBtn, opacity: club && kit ? 1 : 0.4 }} disabled={!club || !kit} onClick={lookup}>Look up</button>
          </div>
          {candErr && <div style={{ color: ERROR_RED, fontSize: 13 }}>{candErr}</div>}
          {cands && (
            <table style={{ borderCollapse: 'collapse', minWidth: 480 }}>
              <thead><tr><th style={th}>Brand</th><th style={th}>Slots</th></tr></thead>
              <tbody>
                {Object.entries(cands.brands).sort().map(([b, slots]) => (
                  <tr key={b}><td style={td}>{b}</td><td style={{ ...td, fontFamily: 'monospace', fontSize: 12 }}>{slots.join(', ')}</td></tr>
                ))}
                {!Object.keys(cands.brands).length && <tr><td style={td} colSpan={2}>No brand on this kit{cands.slot ? ` at ${cands.slot}` : ''}.</td></tr>}
              </tbody>
            </table>
          )}
        </Section>
      </main>
    </div>
  )
}
