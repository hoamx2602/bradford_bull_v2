// Backend API client. Talks to the FastAPI service (see ../backend).
// Base URL is configurable; defaults to local dev.
import type {
  AnalysisResult,
  MatchEntry,
  LocationConfig,
  AnchorOption,
  BrandOption,
  AiCriterion,
  LocationBreakdown,
  LocationOverrideInput,
  RegistrySummary,
  RegistryIssue,
  RegistryCandidates,
  ClubUploadResult,
  ClubArtefacts,
  MatchInfo,
  MatchCommercial,
  SeasonCommercial,
  KitLayout,
  KitRef,
  KitSection,
  PictureBox,
  SegmentList, StoredVideo, DeleteResult,
} from './types'

export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000'

export interface UploadMeta {
  eventName: string
  audienceSize: number
  placementType: string
  cpmBase: number
  currency: string          // GBP | USD | EUR: currency of cpmBase and the EMV
  audienceSource: string    // where audienceSize comes from (BARB, club figure, ...)
  // Target-team kit worn in this match — drives the team filter's reference
  // bootstrap on the backend. "away" (black) | "home" (white).
  kit: string
  matchInfo?: MatchInfo
}

export interface JobStatus {
  id: string
  status: 'queued' | 'processing' | 'done' | 'error'
  progress: number
  stage: string
  stageDetail: string
  analysisId?: string | null
  error?: string | null
}

async function asJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText
    try {
      detail = (await res.json()).detail ?? detail
    } catch {}
    throw new Error(`${res.status}: ${detail}`)
  }
  return res.json() as Promise<T>
}

/** A previously uploaded video + the teams the user picked for it inline. */
export interface JobSource {
  storageKey: string
  videoName?: string
  teamRefsKey?: string
}

/** Upload a video WITHOUT starting analysis — returns its storage key so the
 *  inline team step can run before the job is created. */
export async function uploadVideo(
  file: File,
): Promise<{ storageKey: string; videoName: string }> {
  const form = new FormData()
  form.append('video', file)
  const res = await fetch(`${API_BASE}/api/jobs/upload`, { method: 'POST', body: form })
  return asJson(res)
}

/** Blank fields are left out: the backend treats a missing detail as unknown. */
function cleanMatchInfo(info: MatchInfo): MatchInfo {
  return Object.fromEntries(Object.entries(info).filter(([, v]) => v)) as MatchInfo
}

/** Create + enqueue an analysis job. `source` is either a fresh File (one-shot
 *  legacy path) or a JobSource referencing an already-uploaded video. */
export async function createJob(
  source: File | JobSource,
  meta: UploadMeta,
): Promise<{ jobId: string; status: string }> {
  const form = new FormData()
  if (source instanceof File) {
    form.append('video', source)
  } else {
    form.append('storageKey', source.storageKey)
    if (source.videoName) form.append('videoName', source.videoName)
    if (source.teamRefsKey) form.append('teamRefsKey', source.teamRefsKey)
  }
  form.append('eventName', meta.eventName)
  form.append('audienceSize', String(meta.audienceSize))
  form.append('placementType', meta.placementType)
  form.append('cpmBase', String(meta.cpmBase))
  form.append('currency', meta.currency || 'GBP')
  form.append('audienceSource', meta.audienceSource || '')
  form.append('kit', meta.kit || 'away')
  form.append('matchInfo', JSON.stringify(cleanMatchInfo(meta.matchInfo ?? {})))

  const res = await fetch(`${API_BASE}/api/jobs`, { method: 'POST', body: form })
  return asJson(res)
}

export async function getJob(id: string): Promise<JobStatus> {
  return asJson(await fetch(`${API_BASE}/api/jobs/${id}`))
}

export async function listAnalyses(): Promise<MatchEntry[]> {
  return asJson(await fetch(`${API_BASE}/api/analyses`))
}

/** Why the dashboard has no data: nothing listens, it listens but does not answer, or it is fine. */
export async function backendState(): Promise<'ok' | 'silent' | 'down'> {
  try {
    const res = await fetch(`${API_BASE}/api/health`, { signal: AbortSignal.timeout(8000) })
    return res.ok ? 'ok' : 'down'
  } catch (e) {
    return e instanceof DOMException && e.name === 'TimeoutError' ? 'silent' : 'down'
  }
}

export async function getAnalysis(id: string): Promise<AnalysisResult> {
  return asJson(await fetch(`${API_BASE}/api/analyses/${id}`))
}

/** Rename an analysis (event and/or video name). Returns the saved values. */
export async function updateAnalysis(
  id: string,
  patch: { eventName?: string; videoName?: string },
): Promise<{ id: string; eventName: string; videoName: string }> {
  const res = await fetch(`${API_BASE}/api/analyses/${id}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(patch),
  })
  return asJson(res)
}

export function csvUrl(id: string): string {
  return `${API_BASE}/api/analyses/${id}/export.csv`
}

/** Excel report of one match, served as a download. */
export function reportUrl(id: string): string {
  return `${API_BASE}/api/analyses/${id}/report.xlsx`
}

/** Body-part segmentation overlay video (DensePose) for an analysis. */
export function bodysegVideoUrl(id: string): string {
  return `${API_BASE}/api/analyses/${id}/bodyseg-video`
}

/** Team-detection overlay video (tracked persons boxed TARGET vs OTHER). */
export function teamdetVideoUrl(id: string): string {
  return `${API_BASE}/api/analyses/${id}/teamdet-video`
}

// ── Settings: location taxonomy, brands, anchors, AI criteria ──────────────

export async function getLocations(): Promise<LocationConfig[]> {
  return asJson(await fetch(`${API_BASE}/api/settings/locations`))
}

export async function saveLocations(rows: LocationConfig[]): Promise<LocationConfig[]> {
  const res = await fetch(`${API_BASE}/api/settings/locations`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(rows),
  })
  return asJson(res)
}

export async function getAnchors(): Promise<AnchorOption[]> {
  return asJson(await fetch(`${API_BASE}/api/settings/anchors`))
}

export async function getBrands(): Promise<BrandOption[]> {
  return asJson(await fetch(`${API_BASE}/api/settings/brands`))
}

export async function getAiCriteriaOptions(): Promise<AiCriterion[]> {
  return asJson(await fetch(`${API_BASE}/api/settings/ai-criteria/options`))
}

export async function getAiCriteria(): Promise<{ enabled: string[] }> {
  return asJson(await fetch(`${API_BASE}/api/settings/ai-criteria`))
}

export async function saveAiCriteria(enabled: string[]): Promise<{ enabled: string[] }> {
  const res = await fetch(`${API_BASE}/api/settings/ai-criteria`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ enabled }),
  })
  return asJson(res)
}

export async function getAiAdjust(): Promise<{ weight: number }> {
  return asJson(await fetch(`${API_BASE}/api/settings/ai-adjust`))
}

export async function saveAiAdjust(weight: number): Promise<{ weight: number }> {
  const res = await fetch(`${API_BASE}/api/settings/ai-adjust`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ weight }),
  })
  return asJson(res)
}

/** Per-video Location breakdown table (Location | Logo | Human% | AI% | Human-AI%).
 *  Pass `criteria` (comma-joined keys) to preview a different criteria set. */
export async function getLocationBreakdown(
  analysisId: string,
  criteria?: string[],
): Promise<LocationBreakdown> {
  const q = criteria && criteria.length ? `?criteria=${criteria.join(',')}` : ''
  return asJson(await fetch(`${API_BASE}/api/analyses/${analysisId}/location-breakdown${q}`))
}

export async function saveLocationOverrides(
  analysisId: string,
  rows: LocationOverrideInput[],
): Promise<{ saved: boolean; count: number }> {
  const res = await fetch(`${API_BASE}/api/analyses/${analysisId}/location-overrides`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(rows),
  })
  return asJson(res)
}

/** Download URL for the per-video location breakdown as an Excel workbook
 *  (table + the parameters behind each AI %). */
export function locationExcelUrl(analysisId: string): string {
  return `${API_BASE}/api/analyses/${analysisId}/location-export.xlsx`
}

// ── Team refs (manual team selection) ──────────────────────────────────────

export interface TeamRefsStatus {
  exists: boolean
  builtAt?: string
  mode?: string
  kit?: string | null
  nTarget?: number | null
  nOther?: number | null
  wColor?: number | null
}

export interface RefVideo {
  storageKey: string
  eventName: string
  videoName: string
  kit: string
  createdAt: string
}

export interface RefCrop {
  thumb: string // data URL
  suggested: 'target' | 'other'
}

export async function getTeamRefsStatus(): Promise<TeamRefsStatus> {
  return asJson(await fetch(`${API_BASE}/api/team-refs/status`))
}

export async function deleteTeamRefs(): Promise<{ deleted: boolean }> {
  return asJson(await fetch(`${API_BASE}/api/team-refs`, { method: 'DELETE' }))
}

export async function listRefVideos(): Promise<RefVideo[]> {
  return asJson(await fetch(`${API_BASE}/api/team-refs/videos`))
}

export async function extractRefCrops(
  storageKey: string,
  kit: string,
): Promise<{ extractId: string; crops: RefCrop[]; tookSeconds: number }> {
  const res = await fetch(`${API_BASE}/api/team-refs/extract`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ storageKey, kit }),
  })
  return asJson(res)
}

export interface RefCluster {
  id: number
  members: number[] // crop indices into the extract response
  samples: number[] // representative crop indices (closest to centroid)
  size: number
  suggested: 'target' | 'other'
}

/** Group extracted crops into kit clusters for fast target/opponent picking. */
export async function clusterRefCrops(
  extractId: string,
  nClusters = 3,
): Promise<{ clusters: RefCluster[]; nCrops: number }> {
  const res = await fetch(`${API_BASE}/api/team-refs/cluster`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ extractId, nClusters }),
  })
  return asJson(res)
}

export async function saveTeamRefs(
  extractId: string,
  assignments: (string | null)[],
): Promise<{ saved: boolean; nTarget: number; nOther: number; wColor: number }> {
  const res = await fetch(`${API_BASE}/api/team-refs/save`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ extractId, assignments }),
  })
  return asJson(res)
}

/** Build refs from labels and store them per-job (no global overwrite).
 *  Returns a refsKey to pass to createJob for the inline upload team step. */
export async function buildTeamRefs(
  extractId: string,
  assignments: (string | null)[],
): Promise<{ refsKey: string; nTarget: number; nOther: number; wColor: number }> {
  const res = await fetch(`${API_BASE}/api/team-refs/build`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ extractId, assignments }),
  })
  return asJson(res)
}

// ── Registry (design/13) ───────────────────────────────────────────────────
export async function getRegistry(): Promise<RegistrySummary> {
  return asJson(await fetch(`${API_BASE}/api/registry`))
}

export async function validateRegistry(): Promise<RegistryIssue[]> {
  return (await asJson<{ issues: RegistryIssue[] }>(await fetch(`${API_BASE}/api/registry/validate`))).issues
}

export async function getCandidates(
  club: string, kit: string, slot?: string, on?: string,
): Promise<RegistryCandidates> {
  const q = new URLSearchParams({ kit })
  if (slot) q.set('slot', slot)
  if (on) q.set('on', on)
  return asJson(await fetch(`${API_BASE}/api/registry/clubs/${encodeURIComponent(club)}/candidates?${q}`))
}

/** Upload a Club Pack zip. Validation errors (422) and unusable zips (400) are
 *  results to show, not exceptions; anything else throws. */
export async function uploadClubPack(file: File): Promise<ClubUploadResult> {
  const form = new FormData()
  form.append('file', file)
  const res = await fetch(`${API_BASE}/api/registry/clubs`, { method: 'POST', body: form })
  if (res.status === 201) return { status: 'stored', ...(await res.json()) }
  if (res.status === 422) {
    const body = await res.json()
    // a pack that fails schema parsing comes back as FastAPI's own 422 shape
    if (Array.isArray(body.issues)) return { status: 'rejected', club: body.club ?? '', issues: body.issues }
    return { status: 'unusable', detail: JSON.stringify(body.detail ?? body) }
  }
  if (res.status === 400) return { status: 'unusable', detail: (await res.json()).detail ?? res.statusText }
  return asJson(res)
}

export async function getArtefacts(club: string): Promise<ClubArtefacts> {
  return asJson(await fetch(`${API_BASE}/api/registry/clubs/${encodeURIComponent(club)}/artefacts`))
}

export async function buildArtefacts(club: string): Promise<ClubArtefacts> {
  return asJson(await fetch(`${API_BASE}/api/registry/clubs/${encodeURIComponent(club)}/artefacts`, { method: 'POST' }))
}

export function artefactReviewUrl(club: string, builtAt?: string): string {
  // builtAt busts the browser cache after a rebuild
  return `${API_BASE}/api/registry/clubs/${encodeURIComponent(club)}/artefacts/review.jpg${builtAt ? `?v=${encodeURIComponent(builtAt)}` : ''}`
}

// ── Logo segments (design/18) ──────────────────────────────────────────────
export async function getSegments(id: string): Promise<SegmentList> {
  return asJson(await fetch(`${API_BASE}/api/analyses/${id}/segments`))
}

export async function renderAllSegments(id: string): Promise<{ queued: number }> {
  return asJson(await fetch(`${API_BASE}/api/analyses/${id}/segments/render`, { method: 'POST' }))
}

export async function renderSegment(id: string, segmentId: string): Promise<{ status: string }> {
  return asJson(await fetch(`${API_BASE}/api/analyses/${id}/segments/${segmentId}/render`, { method: 'POST' }))
}

export function segmentClipUrl(id: string, segmentId: string, download = false): string {
  return `${API_BASE}/api/analyses/${id}/segments/${segmentId}/clip${download ? '?download=true' : ''}`
}

export function segmentThumbUrl(id: string, segmentId: string): string {
  return `${API_BASE}/api/analyses/${id}/segments/${segmentId}/thumb`
}

// ── Commercial insights (design/17) ────────────────────────────────────────
export async function getMatchCommercial(id: string): Promise<MatchCommercial> {
  return asJson(await fetch(`${API_BASE}/api/analyses/${id}/commercial`))
}

export async function getSeasonCommercial(season: string, competition: string, kit: string): Promise<SeasonCommercial> {
  const q = new URLSearchParams({ season, competition, kit })
  return asJson(await fetch(`${API_BASE}/api/commercial/season?${q}`))
}

export async function saveMatchInfo(id: string, info: MatchInfo): Promise<MatchInfo> {
  const res = await fetch(`${API_BASE}/api/analyses/${id}/match-info`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(cleanMatchInfo(info)),
  })
  return asJson(res)
}

// ── Kit pictures and sections (design/19) ──────────────────────────────────
type KitId = Pick<KitRef, 'validFrom' | 'kit'>
const kitUrl = (k: KitId) => `${API_BASE}/api/kits/${k.validFrom}/${encodeURIComponent(k.kit)}`

export async function getKits(): Promise<{ club: string; kits: KitRef[] }> {
  return asJson(await fetch(`${API_BASE}/api/kits`))
}

export async function getKitLayout(k: KitId): Promise<KitLayout> {
  return asJson(await fetch(kitUrl(k)))
}

export async function saveKitLayout(k: KitId, body: { view: PictureBox; sections: KitSection[] }): Promise<KitLayout> {
  return asJson(await fetch(kitUrl(k), {
    method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  }))
}

export async function resetKitLayout(k: KitId): Promise<KitLayout> {
  return asJson(await fetch(kitUrl(k), { method: 'DELETE' }))
}

export function kitPictureUrl(validFrom: string | null, kit: string): string {
  return `${kitUrl({ validFrom: validFrom ?? '', kit })}/picture`
}

export async function getStoredVideos(): Promise<StoredVideo[]> {
  const r = await fetch(`${API_BASE}/api/cleanup/videos`, { cache: 'no-store' })
  if (!r.ok) throw new Error(`Could not load the videos (${r.status})`)
  return r.json()
}

/** Removes the analyses and their files for good. */
export async function deleteVideos(ids: string[]): Promise<DeleteResult> {
  const r = await fetch(`${API_BASE}/api/cleanup/videos/delete`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ids }),
  })
  if (!r.ok) throw new Error(`Delete failed (${r.status})`)
  return r.json()
}

export type ValuationMethod = 'visibility' | 'qi'

export async function getValuationMethod(): Promise<ValuationMethod> {
  const r = await fetch(`${API_BASE}/api/settings/valuation`, { cache: 'no-store' })
  if (!r.ok) throw new Error(`Could not load the valuation method (${r.status})`)
  return (await r.json()).method
}

export async function saveValuationMethod(method: ValuationMethod): Promise<ValuationMethod> {
  const r = await fetch(`${API_BASE}/api/settings/valuation`, {
    method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ method }),
  })
  if (!r.ok) throw new Error(`Could not save the valuation method (${r.status})`)
  return (await r.json()).method
}
