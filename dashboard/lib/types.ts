export interface Segment {
  startTime: number
  endTime: number
  avgVisibility: number
  durationWeight: number
}

export interface LogoResult {
  id: string
  name: string
  class: string
  segments: Segment[]
  totalExposureSeconds: number
  // Presence seconds with no visibility floor (design/07 "Screen seconds"); absent before 2026-11-28.
  screenSeconds?: number
  qualityExposureSeconds: number
  avgVisibilityScore: number
  segmentCount: number
  longestSegmentSeconds: number
  emvUsd: number
  qiPct?: number                 // only when values are computed by QI
}

export interface ScreenSecondsSummary {
  definition: string
  total: number
  // every brand seen, incl. brands with nothing above the floor (absent from logos)
  brands: { class: string; name: string; seconds: number }[]
}

export interface EventMeta {
  eventName: string
  videoName: string
  audienceSize: number
  placementType: string
  cpmBase: number
}

// Match details the video does not carry (schemas.MatchInfo, design/17). All optional.
export interface MatchInfo {
  competition?: string
  season?: string
  round?: string
  opponent?: string
  matchDate?: string               // YYYY-MM-DD
  channel?: string
  result?: 'W' | 'L' | 'D'         // for the target team
}

export interface AnalysisResult {
  id: string
  eventName: string
  videoName: string
  videoDurationSeconds: number
  analyzedAt: string
  metadata: {
    audienceSize: number
    placementType: string
    cpmBase: number
    // currency of cpmBase and of every EMV value (incl. the historical *Usd field
    // names); absent before 2026-11-28 = GBP (legacy, design/08 §8)
    currency?: string
    audienceSource?: string
    referenceSpotSeconds?: number
    emvModelVersion?: string
    valuationMethod?: 'qi'         // design/20; absent = visibility-weighted
    valuationUnavailable?: boolean // QI chosen but this analysis has nothing to score
    qiPct?: number
    fullMediaValue?: number        // the same exposure at 100 % quality
    placementMultiplier: number
  }
  matchInfo?: MatchInfo            // from 2026-12-12, or added later on the dashboard
  logos: LogoResult[]
  totalEmvUsd: number
  totalQualityExposureSeconds: number
  avgVisibilityScore: number
  // Returned by the backend (YOLO-pose body-zone attribution); optional so mock
  // data without it still type-checks.
  bodyZones?: BodyZone[]
  // True when the backend produced an annotated preview video (boxes drawn).
  previewAvailable?: boolean
  // True when the DensePose body-part segmentation overlay video was produced.
  bodysegAvailable?: boolean
  // Body-part group → % of person pixels (from DensePose), if available.
  bodysegGroups?: Record<string, number>
  // True when the team-detection overlay video (TARGET vs OTHER boxes) exists.
  teamdetAvailable?: boolean
  // Team-detection render stats: frames, targetTracks, otherTracks.
  teamdetStats?: Record<string, number>
  // Raw on-screen intervals per brand — matches the boxes drawn on the preview
  // video (NOT the EMV-filtered segments). Drives the player timeline.
  detectionTimeline?: DetectionTimelineBrand[]
  // Target-team filter summary (logos on opponents/referees were dropped
  // before exposure/EMV), when the stage ran.
  teamFilter?: {
    enabled: boolean
    kept: number
    dropped: number
    dropRate: number
    // Added 2026-11-28 (doc 04 §8): keep policy that ran, and kept/dropped per reason
    // (target / other / unknown = owner not confident / unassigned = no person box).
    policy?: { keepUnknown: boolean; keepUnassigned: boolean }
    byState?: Record<string, { kept: number; dropped: number }>
    // enabled=false + error: the filter was asked for but failed; nothing was dropped.
    error?: string | null
  }
  // How frames were sampled: PTS grid at sampleFps; effectiveFps = samples / decoded duration.
  sampling?: {
    sampleFps: number
    effectiveFps: number | null
    sourceFps: number
    interlaced: boolean
    holeSeconds: number                  // timestamp holes not counted (MPEG-TS/HLS only)
    longHolds: number                    // samples whose held picture exceeded the cap
    longHoldSecondsNotCredited: number
  }
  // Broadcast structure pass (shot cuts + static-graphic mask), when it ran.
  structure?: {
    shotDetection: boolean
    cuts: number
    meanShotSeconds: number | null
    overlayMaskPct: number
    passSeconds: number
    error: string | null
    graphicDetections: number
    cutTimes?: number[]                  // shot cut times, seconds (from 2026-12-08)
  }
  // design/12: per-brand screen metrics and scene clips (analyses from 2026-12-08 on).
  brandAnalytics?: BrandAnalytics
  scenes?: SceneSummary
  // Logos on static broadcast graphics (scorebug, watermark): reported apart
  // from kit exposure, never priced.
  broadcastGraphics?: BroadcastGraphicBrand[]
  screenSummary?: ScreenSecondsSummary
  // design/09 §8: label-free warnings about this analysis, and the settings that produced it
  health?: { code: string; level: 'red' | 'amber' | 'info'; message: string }[]
  runManifest?: Record<string, string | number | boolean>
  // Which detector produced this analysis (weights, threshold, class map).
  detector?: {
    backend: string
    checkpoint: string
    sha256: string | null
    confThreshold: number
    classNames: string[]
    variant?: string
    resolution?: number | null
    brandVote?: boolean  // absent on analyses before 2026-11-28 = vote was on
    imgsz?: number
  }
}

export interface BrandAnalyticsBrand {
  class: string
  name: string
  detections: number
  screenSeconds: number
  sovPct: number
  coveragePresentPct: number           // mean share of frame while on screen
  coverageOverallPct: number           // mean share of frame over the whole video
  coverageMaxPct: number
  cleanSeconds: number                 // only brand on screen
  avgOtherBrands: number               // clutter
  appearances: number
  longestSeconds: number
  firstSeenSeconds: number | null
  overTime: number[]                   // screen seconds per bucketSeconds
  heatmap: number[][]                  // rows x cols, share of screen seconds
}

export interface BrandAnalytics {
  definition: string
  durationSeconds: number
  anyLogoSeconds: number
  bucketSeconds: number
  heatmapGrid: { cols: number; rows: number }
  brands: BrandAnalyticsBrand[]
}

export type ShotType = 'wide' | 'medium' | 'close-up' | 'unknown'

export interface SceneBrand {
  class: string
  name: string
  legibleSeconds: number               // clearly visible (box above the area threshold)
  screenSeconds: number
}

export interface Scene {
  id: string
  start: number
  end: number
  duration: number
  shots: number
  shotTypes: ShotType[]
  legibleSeconds: number
  topBrand: string | null
  brands: SceneBrand[]
}

export interface BrandReel {
  class: string
  name: string
  sceneIds: string[]
  seconds: number
  legibleSeconds: number
}

export interface SceneSummary {
  definition: string
  shots: number
  anchorShots: number
  shotSecondsByType: Record<string, number>
  scenes: Scene[]
  reels: BrandReel[]
}

export interface BroadcastGraphicBrand {
  name: string
  class: string
  seconds: number
  detections: number
}

export interface DetectionInterval {
  start: number
  end: number
}

export interface DetectionTimelineBrand {
  name: string
  class: string
  color: string
  intervals: DetectionInterval[]
}

// ── New types for dashboard redesign ─────────────────────────────────

/** One analysed video on the delete page (/edit/videos). */
export interface StoredVideo {
  id: string
  eventName: string
  videoName: string
  durationSeconds: number
  analyzedAt: string
  detections: number | null
  bytes: number                    // disk space its own files take
  hasVideo: boolean                // the uploaded video is still stored
}

export interface DeleteResult { deleted: string[]; problems: { id: string; reason: string }[]; freedBytes: number }

export interface MatchEntry {
  id: string
  eventName: string
  date: string
  videoName: string
  durationSeconds: number
  logoCount: number
  totalEmv: number
  detections?: number | null       // counted logo detections; absent on demo data
  result: AnalysisResult
}

export interface BodyZone {
  id: string
  name: string
  percentage: number
  color: string
}

export interface TimeSeriesPoint {
  minuteMark: number
  logoId: string
  logoName: string
  cumulativeExposure: number
}

// ── Settings: location taxonomy + AI criteria ────────────────────────────

export interface LocationConfig {
  id?: string
  name: string
  anchorId: string
  brandKey?: string | null
  // Away-kit sponsor when it differs from the home one (null = same on both).
  brandKeyAway?: string | null
  humanPercentage: number
  orderIndex?: number
}

export interface AnchorOption {
  id: string
  name: string
}

export interface BrandOption {
  key: string
  name: string
}

export interface AiCriterion {
  key: string
  label: string
  scope: string
  affectsShare: boolean
  description: string
}

export interface LocationBreakdownRow {
  locationId: string
  locationName: string
  anchorId: string
  brandKey: string | null
  logo: string
  humanPercentage: number
  // null = no measurement (no logo mapped, or this brand never detected).
  aiPercentage: number | null
  // AI % reconciled toward the human reference (null when there is no AI %).
  aiAdjusted: number | null
  // On-screen time at this location / video duration (raw presence, %).
  visibility: number | null
  onScreenSeconds: number | null
  humanAiPercentage: number | null
  notes: string
}

export interface LocationBreakdown {
  analysisId: string
  kit: string
  enabledCriteria: string[]
  // AI Adjusted blend weight β (0 = pure AI, 1 = pure human reference).
  adjustWeight: number
  // false = the target-team filter did not run: locations count every detection of
  // their brand, incl. opponents, boards and crowd (design/05 §8.2).
  teamFiltered?: boolean
  rows: LocationBreakdownRow[]
}

export interface LocationOverrideInput {
  locationId: string
  brandKey?: string | null
  humanPercentage?: number | null
  humanAiPercentage?: number | null
  notes?: string | null
}

// ── Registry (backend app/api/routes_registry.py; design/13) ──────────────
export interface RegistryIssue {
  level: 'error' | 'warning'
  code: string
  where: string
  message: string
}

export interface RegistryLeagueVersion {
  validFrom: string
  season: string
  origin: 'git' | 'upload'
  slots: number
}

export interface RegistryClubVersion {
  validFrom: string
  season: string
  origin: 'git' | 'upload'
  kits: string[]
  brands: number
  placementsSource: string
}

export interface RegistrySummary {
  leagues: { league: string; versions: RegistryLeagueVersion[] }[]
  clubs: { club: string; name: string; league: string; versions: RegistryClubVersion[] }[]
  fixtures: number
  errors: number
  warnings: number
}

export interface RegistryCandidates {
  club: string
  kit: string
  slot: string | null
  on: string | null
  // brand key -> slot ids it occupies on that kit (league-mandatory logos included)
  brands: Record<string, string[]>
}

// POST /api/registry/clubs: 201 stored (warnings only), 422 rejected (errors),
// 400 not a usable zip.
export type ClubUploadResult =
  | { status: 'stored'; club: string; validFrom: string; issues: RegistryIssue[] }
  | { status: 'rejected'; club: string; issues: RegistryIssue[] }
  | { status: 'unusable'; detail: string }

// GET /api/registry/clubs/{club}/artefacts (design/11 Phase 3a.4)
export interface KitColour { rgb: [number, number, number]; lab: [number, number, number] }

export interface ClubArtefacts {
  club: string
  validFrom: string
  status: 'missing' | 'building' | 'ready' | 'failed'
  error?: string
  summary?: {
    builtAt: string
    backgrounds: [number, number, number][]
    renders: Record<string, number>
    noArtwork: string[]
    skippedFiles: string[]
  }
  kitColours?: Record<string, KitColour[]>
}

// ── Logo segments (routes_segments.py, design/18) ───────────────────────────
export interface LogoSegment {
  id: string
  start: number                    // seconds
  end: number
  duration: number
  detections: number
  brands: {
    class: string; name: string; screenSeconds: number; clearSeconds: number | null
    color: string                  // same colour as the brand's boxes on the clip
    intervals: [number, number][]  // on screen, seconds from the start of the clip
  }[]
  clear: boolean | null            // a logo large enough to read; null = analysed before 2026-12-12
  peak: number
  status: 'stored' | 'rendering' | 'queued' | 'failed' | 'missing'
}

export interface SegmentList {
  videoStored: boolean
  hasFacts: boolean
  stored: number
  pending: number
  segments: LogoSegment[]
}

// ── Kit pictures and sections (routes_kits.py, design/19) ───────────────────

/** x, y, width, height as fractions of the picture. */
export type PictureBox = [number, number, number, number]

export interface KitRef {
  validFrom: string                // start of the season's kit pack
  season: string
  kit: string
  name: string
  custom: boolean                  // sections were saved on the Kit Setup page
  hasPicture: boolean
}

export interface KitSection {
  name: string
  box: PictureBox
  slots: string[]
}

export interface KitLayout {
  validFrom: string
  kit: string
  custom: boolean
  view: PictureBox                 // the part of the picture reports show
  sections: KitSection[]
  placements: { slot: string; label: string; side: string; brand: string; brandName: string }[]
}

// ── Commercial insights (routes_commercial.py, design/17 and 19) ────────────
// The API also returns money fields (assets, totalValue, fees); the dashboard
// shows percentages only, so they are not typed here.

/** One drawn section. All figures in percent; null = not known, never zero. */
export interface KitMapSection extends KitSection {
  brands: { key: string; name: string; seen: boolean }[]
  seen: boolean                    // false = never detected, so no conclusion
  sharePct: number | null          // of the exposure of all sponsors on the kit
  onScreenPct: number | null       // of the video's running time
  soloPct: number | null           // of its screen time, with no other kit sponsor visible
  averagePct: number | null        // match: of the other matches; season: of its matches
  maxPct: number | null
  changePct: number | null         // against the other matches / the season before
  leagueChangePct: number | null   // against that position's share in the league report
}

export interface KitMap {
  kit: string
  name: string
  season: string
  validFrom: string | null
  view: PictureBox
  sections: KitMapSection[]
  matches: number
  clips: boolean                   // no full match among them, only clips
  referenceMatches: number         // matches behind changePct
  otherModel: number               // left out: analysed with another detection model
}

export interface MatchCommercial {
  analysisId: string
  eventName: string
  kind: 'full_match' | 'clip'
  matchInfo: MatchInfo
  audience: number | null
  audienceSource: string
  audienceReference: { average: number; label: string } | null
  kitMap: KitMap
  gaps: string[]
}

export interface SeasonMatch {
  analysisId: string
  label: string
  round: string
  opponent: string
  date: string
  channel: string
  result: string
  kind: 'full_match' | 'clip'
  audience: number | null          // null = no audience with a source
}

export interface SeasonGroup {
  name: string
  matches: number
  averageAudience: number | null
  cumulativeAudience: number | null
}

export interface SeasonCommercial {
  season: string
  competition: string
  seasons: string[]
  competitions: string[]
  basis: 'full_matches' | 'clips'
  coverage: {
    matches: number; fullMatches: number; clips: number; duplicates: number
    otherCurrency: number; noAudienceSource: number; noSeason: number
  }
  audience: {
    average: number | null; cumulative: number | null; matches: number
    previousSeason: string | null; previousAverage: number | null; previousCumulative: number | null
    changePct: number | null; leagueAverage: number | null; leagueSeason: string | null
    byRound: SeasonMatch[]; previousByRound: SeasonMatch[]
  }
  kitMap: KitMap
  byChannel: SeasonGroup[]
  byCompetition: SeasonGroup[]
  byResult: SeasonGroup[]
  gaps: string[]
}
