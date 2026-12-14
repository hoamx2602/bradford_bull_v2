# 7. API reference

Base URL: `http://localhost:8000`. Tất cả JSON trừ upload (multipart) và
video/CSV. Không auth (thêm khi lên production — xem Production-System-Design).

## Jobs

### `POST /api/jobs` — upload video, tạo job phân tích

Multipart form:

| Field | Kiểu | Bắt buộc | Ghi chú |
|---|---|---|---|
| `video` | file | ✓ | mp4/mov/avi/mkv, ≤ `MAX_UPLOAD_MB` (2048) |
| `eventName` | str | ✓ | |
| `audienceSize` | int | ✓ | đầu vào EMV |
| `placementType` | str | | default "Live Broadcast TV" |
| `cpmBase` | float | | default 22.0 (script cũ), > 0, theo `currency`; dashboard bắt buộc nhập |
| `currency` | str | | `GBP` (mặc định, `Settings.default_currency`) / `USD` / `EUR`; khác → 422 |
| `audienceSource` | str | | nguồn của `audienceSize` (dashboard bắt buộc) |
| `kit` | str | | `away` (default) \| `home` — cho team filter |
| `matchInfo` | str (JSON) | | `{competition, season, round, opponent, matchDate, channel, result}`, đều tuỳ chọn; `result` = `W`/`L`/`D`; sai → 422 |

Response `201`: `{"jobId": "...", "status": "queued"}`
Lỗi: `413` quá size · `415` sai định dạng.

### `GET /api/jobs/{id}` — poll tiến độ

```json
{
  "id": "...", "status": "queued|processing|done|error",
  "progress": 0-100,
  "stage": "queued|frames|team|detect|exposure|pricing|preview|bodyseg|done",
  "stageDetail": "236/780 frames · 5 brands",
  "analysisId": "... (khi done)", "error": null
}
```

## Analyses

### `GET /api/analyses` — danh sách (shape khớp `MatchEntry` của frontend)

`detections` = số box logo được tính trên các frame đã lấy mẫu; `null` với bản phân tích cũ chưa lưu facts.

Mỗi phần tử: `{id, eventName, date, videoName, durationSeconds, logoCount,
totalEmv, result}` — `result` là AnalysisResult đầy đủ.

### `GET /api/analyses/{id}` — một kết quả đầy đủ

Các khóa chính của AnalysisResult:

```json
{
  "id": "...", "eventName": "...", "videoName": "...",
  "videoDurationSeconds": 4800.0, "analyzedAt": "ISO",
  "metadata": {"audienceSize":..., "audienceSource":"...", "placementType":"...", "cpmBase":..., "currency":"GBP", "placementMultiplier":...},
  "logos": [{"id","name","class","segments":[{"startTime","endTime","avgVisibility","durationWeight"}],
             "totalExposureSeconds","qualityExposureSeconds","avgVisibilityScore",
             "segmentCount","longestSegmentSeconds","emvUsd","screenSeconds"}],
  "screenSummary": {"definition":"...","total":99.5,"brands":[{"class","name","seconds"}]},
  "totalEmvUsd":..., "totalQualityExposureSeconds":..., "avgVisibilityScore":...,
  "bodyZones": [{"id":"chest-center","name":"Chest Centre","percentage":16.4,"color":""}],
  "teamFilter": {"enabled":true,"kept":150,"dropped":23,"dropRate":0.133,
                 "policy":{"keepUnknown":false,"keepUnassigned":false},
                 "byState":{"target":{"kept":150,"dropped":0},"unknown":{"kept":0,"dropped":20},"other":{"kept":0,"dropped":3}}},
  "detectionTimeline": [{"name","class","color","intervals":[{"start","end"}]}],
  "previewAvailable": true, "bodysegAvailable": true,
  "bodysegGroups": {"Head": 4.2, "Torso": 38.1},
  // design/12, analyses từ 2026-12-08:
  "structure": {"cuts": 6, "cutTimes": [1.167, 5.7, 7.2], "...": "..."},
  "brandAnalytics": {"durationSeconds", "anyLogoSeconds", "bucketSeconds", "heatmapGrid": {"cols","rows"},
                     "brands": [{"class","name","detections","screenSeconds","sovPct","coveragePresentPct",
                                 "coverageOverallPct","coverageMaxPct","cleanSeconds","avgOtherBrands",
                                 "appearances","longestSeconds","firstSeenSeconds","overTime","heatmap"}]},
  "scenes": {"shots", "anchorShots", "shotSecondsByType",
             "scenes": [{"id","start","end","duration","shots","shotTypes","legibleSeconds","topBrand",
                         "brands":[{"class","name","legibleSeconds","screenSeconds"}]}],
             "reels": [{"class","name","sceneIds","seconds","legibleSeconds"}]}
}
```

### Commercial insights (design/17)

| Endpoint | Việc |
|---|---|
| `GET /api/analyses/{id}/commercial` | `kitMap` (phần trăm theo section trên ảnh kit, design/19), `assets` (giá trị, tỉ trọng, `shareIndex`, phí thị trường), `insights`, `gaps`, `benchmark` |
| `PUT /api/analyses/{id}/match-info` | thay match details của analysis đã xong (cùng schema với `matchInfo`) |
| `GET /api/commercial/season?season=&competition=&kit=` | tổng hợp nhiều trận; bỏ trống = tất cả; `kit` chọn kit cho `kitMap` |
| `GET /api/kits` | các kit của CLB, mùa mới nhất trước |
| `GET` / `PUT` / `DELETE /api/kits/{validFrom}/{kit}` | `{view, sections[{name, box[x,y,w,h], slots[]}], placements[]}`; PUT lưu, DELETE quay về bản trong registry |
| `GET /api/kits/{validFrom}/{kit}/picture` | ảnh kit |
| `GET` / `PUT /api/settings/commercial` | `{seasonMatches, fees: {assetId: phí mỗi mùa}}` |

### Media & export

| Endpoint | Trả về |
|---|---|
| `GET /api/analyses/{id}/video` | MP4 preview có box detection + **audio gốc** |
| `GET /api/analyses/{id}/bodyseg-video` | MP4 overlay body-part + audio |
| `GET /api/analyses/{id}/scenes/{sceneId}/clip[?download=true]` | MP4 một cảnh (cắt từ video upload lần đầu gọi, cache ở `clips/<id>/`); xem design/12 |
| `GET /api/analyses/{id}/scenes/{sceneId}/thumb` | JPEG giữa cảnh |
| `GET /api/analyses/{id}/reels/{brand}[?download=true]` | MP4 reel của một brand: các cảnh trong `scenes.reels`, nối không encode lại |
| `GET /api/analyses/{id}/segments` | mọi đoạn có logo: `{videoStored, hasFacts, stored, pending, segments[{id,start,end,detections,brands[{…, intervals}],clear,status}]}` (`intervals` tính theo giây từ đầu đoạn; `color` trùng màu box trên clip); xem design/18 |
| `POST /api/analyses/{id}/segments/render` | xếp hàng dựng mọi đoạn chưa lưu; 404 nếu video upload không còn |
| `POST /api/analyses/{id}/segments/{segmentId}/render` | dựng một đoạn trước các đoạn khác |
| `GET /api/analyses/{id}/segments/{segmentId}/clip[?download=true]` | MP4 có box và tiếng; 404 khi chưa dựng xong |
| `GET /api/analyses/{id}/segments/{segmentId}/thumb` | JPEG ở lúc có nhiều logo nhất |
| `GET` / `PUT /api/settings/valuation` | `{method: "visibility"\|"qi"}`; chọn `qi` thì mọi API trả giá trị tính theo QI (design/20), kết quả lưu không đổi |
| `GET /api/cleanup/videos` | mọi bản phân tích kèm dung lượng đĩa (`bytes`, `hasVideo`) |
| `POST /api/cleanup/videos/delete` | `{ids[]}`: xoá bản phân tích và file riêng của nó, không hoàn tác được; trả `{deleted, problems, freedBytes}`. Không có đăng nhập |
| `GET /api/analyses/{id}/report.xlsx` | báo cáo Excel một trận: Summary, Brands, Kit locations (ảnh kit đánh số), Timeline, Clips |
| `GET /api/analyses/{id}/export.csv` | CSV per-brand metrics; cột `emv_usd` giữ tên cũ, giá trị theo cột `currency`; thêm `screen_seconds` |

## Registry (generic platform, design/13)

| Endpoint | Mô tả |
|---|---|
| `GET /api/registry` | Giải, CLB và mọi version (`origin`: `git` = YAML trong `registry/`, `upload` = qua API); tổng `errors`/`warnings` |
| `GET /api/registry/validate` | `{"issues": [{"level","code","where","message"}]}` |
| `GET /api/registry/clubs/{club}/candidates?kit=home[&slot=chest_main][&on=2026-03-01]` | `{"brands": {brand: [slot, ...]}}`, kèm logo bắt buộc của giải |
| `POST /api/registry/clubs` | multipart `file` = zip (`club.yaml` + `kits/` + `logos/`). 201 + cảnh báo; 422 + `issues` khi có lỗi; 400 khi zip không dùng được (không phải zip, đường dẫn không an toàn, quá giới hạn `REGISTRY_PACK_MAX_*`, không có `club.yaml`) |
| `POST /api/registry/fixtures` | JSON FixturePack (`league`, `season`, `fixtures[]`). 201 / 422 như trên |
| `GET /api/registry/clubs/{club}/artefacts[?on=]` | `{"club","validFrom","status"}`, `status` ∈ `missing`/`building`/`ready`/`failed`; `ready` kèm `summary` (`builtAt`, `backgrounds`, `renders`, `noArtwork`, `skippedFiles`) và `kitColours` (`{kit: [{rgb, lab}]}`); `failed` kèm `error` |
| `POST /api/registry/clubs/{club}/artefacts[?on=]` | 202, dựng lại gallery, màu kit và sheet duyệt ở nền. Upload club pack thành công cũng tự dựng (`"artefacts": "building"` trong response 201) |
| `GET /api/registry/clubs/{club}/artefacts/review.jpg[?on=]` | JPEG sheet duyệt gallery; 404 khi chưa dựng |

## Health

`GET /api/health` → `{"status": "ok"}`

## Client frontend

`dashboard/lib/api.ts` đóng gói toàn bộ các call trên (`createJob`,
`getJob`, `listAnalyses`, `getAnalysis`, `videoUrl`, `bodysegVideoUrl`, `csvUrl`).
