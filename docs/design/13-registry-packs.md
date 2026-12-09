# 13. Registry: League / Club / Fixture Pack và validator (Phase 3a)

> Thực hiện Phase 3a của [doc 11](11-plan-generic-platform.md) (thiết kế ở [doc 10](10-generic-cold-start-platform.md) §4). Nhánh `feat/generic-platform`, 2026-12-09.
>
> **Đã có:**
> - schema 3 loại pack;
> - loader có version theo ngày hiệu lực;
> - lookup tập brand ứng viên theo (CLB, kit, slot);
> - validator 30 mã lỗi;
> - API upload Club Pack (zip) và Fixture Pack (JSON);
> - CLI `scripts/registry_validate.py`;
> - pack thật cho Super League (từ quy định RFL 2025) và Bradford (đọc từ ảnh kit 2025/26).
>
> - màn onboarding trên dashboard (`/registry`, 2026-12-09): danh sách pack, kết quả validator, upload Club Pack (zip) kèm danh sách lỗi/cảnh báo, tra tập brand ứng viên theo kit/slot. Đã thử trên trình duyệt với backend tạm (DB và storage riêng): pack có lỗi bị từ chối và hiện đúng mã lỗi; pack hợp lệ được lưu và hiện ngay trong danh sách.
>
> **Chưa có:** artefact tự sinh khi upload pack (3a.4: gallery, chữ ký màu kit); nối registry vào pipeline (3b.4/3b.5). Gallery hiện chỉ dựng trong script E0 ([doc 14](14-e0-day0-matcher.md)).

---

## 1. Vì sao cần, và nó thay cái gì

Doc 10 §3.2 đổi bài nhận dạng 1-trong-17 thành bài **xác minh** 1-trong-vài: với một logo trên người đội t, mặc kit k, ở slot s, chỉ vài brand là hợp lệ. Tập hợp lệ đó phải đến từ một nguồn có cấu trúc. Hiện tại nó nằm rải ở ba chỗ, và ba chỗ không khớp nhau:

| Nơi | Chứa gì | Vấn đề |
|---|---|---|
| `db/base.py` `_SEED_LOCATIONS` | 16 location → pose anchor → brand (home/away) | Chỉ cho Bradford. Key `lawrence`, `cedar_court` không khớp class detector (`chadlaw`, `cch`), xem §5 |
| `config.RFDETR_CLASS_NAMES`, `SPONSOR_DISPLAY` | Key brand và tên hiển thị | Không có slot hay kit |
| `bodyzones.ZONES` (comment) | Brand nào ở zone nào trên áo away | Chỉ là comment |

Registry gom thông tin này về **một định nghĩa** (`app/generic/registry/schema.py`) để mọi nơi cùng đọc: YAML trong git, bảng DB cho pack upload, API. Đường specialist của Bradford **chưa đọc** registry; seed location giữ nguyên, nên số liệu hiện tại không đổi.

## 2. Định dạng pack

```
registry/<league>/league*.yaml              LeaguePack   (một file = một version, phân biệt bằng valid_from)
registry/<league>/clubs/<club>/club*.yaml   ClubPack     (kits/, logos/ cạnh file)
registry/<league>/fixtures/*.yaml           FixturePack
```

- **LeaguePack:** các slot của áo, quần, tất. Mỗi slot có:
  - `garment`, `side` và `anchors` (pose zone trong `bodyzones.ZONE_IDS`);
  - `kind` (sponsor / league_badge / club_badge / manufacturer / charity) và `max_area_cm2`;
  - `group` cho slot dùng chung một giới hạn (vd. tối đa 3 patch cổ áo).

  Ngoài ra pack có `mandatory`: logo của giải trên mọi kit, ví dụ patch tay áo Super League.
- **ClubPack:**
  - `kits`: ảnh kit, mỗi ảnh ghi nó hiện mặt nào; một ảnh ghép có thể hiện cả hai mặt;
  - `brands`: key, tên, `kind`, file logo, và bảng `kit → [slot]`;
  - `extra_slots`: vị trí CLB dùng nhưng quy định giải không vẽ;
  - `placements_source`: `kit_image` (mình đọc từ ảnh) hoặc `club_confirmed`.
- **FixturePack:** mỗi trận ghi ngày, đội nhà và đội khách kèm kit mỗi đội mặc, kit trọng tài, video.

Quy ước:
- id slot ghi bên của **người mặc** (`chest_upper_r` = bên phải người mặc), còn pose zone (`bodyzones`) ghi bên của **người xem** (`-l` = x nhỏ trên ảnh). Vì vậy anchor khai báo **theo mặt nhìn**: `anchors: {front: [...], back: [...]}`. Slot bên phải người mặc là zone `-l` khi nhìn từ trước và `-r` khi nhìn từ sau. Validator báo `anchor_side_mismatch` khi ghi nhầm;
- id (giải, CLB, kit, brand, slot, trận) chỉ gồm `[a-z0-9_-]`, vì chúng thành đường dẫn lưu và khoá DB;
- đường dẫn file phải tương đối và nằm trong thư mục pack (không có `..`, không tuyệt đối);
- đường dẫn file tính tương đối so với file YAML;
- trường lạ bị từ chối (`extra="forbid"`), nên gõ sai tên trường là lỗi chứ không bị bỏ qua.

**Version theo ngày.** `Registry.club(id, on=ngày)` trả bản mới nhất có `valid_from ≤ ngày`. CLB đổi sponsor giữa mùa thì thêm một file hoặc một upload mới, không sửa bản cũ. Báo cáo của trận cũ vẫn dùng đúng bộ sponsor lúc đó.

**Lookup chính:** `Registry.candidates(club, kit, slot=None, on=None)` trả `brand → [slot]`, có kèm logo bắt buộc của giải. `match_candidates(fixture)` trả tập này cho từng đội của một trận. Đây là π(b | t, k, s) của doc 10 §3.2 và bảng `kit_slots` của 05b K1.

**Lệch so với plan 3a.1.** Plan ghi 7 bảng chuẩn hoá (League, SlotTemplate, Club, Kit, Sponsor, SponsorPlacement, Fixture). Ở đây mỗi pack là **một document**: YAML trong git, hoặc một dòng `registry_packs` với payload JSON cho pack upload.
- **Lý do:**
  - pack luôn được đọc và kiểm nguyên khối;
  - giữ một định nghĩa schema duy nhất;
  - version theo ngày đơn giản hơn nhiều so với 7 bảng có ngày hiệu lực.
- **Khi nào xem lại:** khi cần truy vấn chéo nhiều CLB, ví dụ "mọi CLB có sponsor X". Đến lúc đó tách bảng là việc của DB, không đổi schema.

## 3. Validator

`validate_registry(reg)` trả danh sách `Issue(level, code, where, message)`, không ném lỗi, nên một lần chạy thấy hết vấn đề.
- **`error`:** pack không được dùng; API trả 422 kèm toàn bộ issue.
- **`warning`:** pack vẫn dùng được, nhưng báo cáo phải ghi rõ cảnh báo.

| Code | Mức | Bắt lỗi gì (cơ chế gây hại) |
|---|---|---|
| `parse` | error | YAML hỏng, thiếu trường, trường lạ |
| `slot_unknown` | error | Slot gõ sai: brand rơi khỏi tập ứng viên của slot đó |
| `slot_conflict` | error | Hai brand cùng slot của cùng kit: prior không phân biệt được |
| `kit_unknown`, `kit_view_missing` | error | Placement trỏ kit không có; kit thiếu ảnh mặt trước hoặc sau (doc 10 §4) |
| `kit_image_bad`, `logo_bad` | error | File không có, rỗng, hoặc không mở được ảnh |
| `logo_missing` | error (sponsor), warning (club badge) | Không có artwork thì không dựng được reference gallery (Phase 0/2) |
| `brand_key_alias` | error | Key là alias của key khác (`acs_group` → `asc_group`): một sponsor bị tách làm hai, exposure chia đôi |
| `mandatory_slot_taken` | error | Sponsor CLB đặt vào slot dành cho logo bắt buộc của giải |
| `group_over` | error | Vượt giới hạn nhóm (vd. > 3 patch cổ áo) |
| `anchor_unknown`, `group_unknown` | error | Slot trỏ pose zone hoặc nhóm không tồn tại |
| `league_missing`, `duplicate_version` | error | CLB trỏ giải không có pack; hai bản cùng `valid_from` |
| `extra_slot_shadows` | error | `extra_slots` đặt trùng tên slot của giải |
| `same_club`, `club_unknown`, `fixture_duplicate` | error | Lỗi lịch trận (kiểm theo ngày của trận) |
| `league_mismatch` | warning | Trận ghi giải khác với Fixture Pack chứa nó |
| `extra_slot_used` | warning | CLB dùng vị trí quy định giải không vẽ; cần giải chấp thuận |
| `kind_mismatch` | warning | Brand loại X ở slot loại Y (vd. nhà sản xuất ở slot sponsor) |
| `too_many_kits`, `area_unknown` | warning | Vượt số kit cho phép; slot chưa có giới hạn kích thước nên bỏ kiểm tra kích thước vật lý |
| `logo_unused`, `brand_unplaced` | warning | File logo không brand nào dùng; brand không ở slot nào |
| `placements_unconfirmed` | warning | Bảng brand→slot do mình đọc từ ảnh, CLB chưa xác nhận |

**Upload zip** (`onboard.unpack_zip`) từ chối trước khi ghi file khi:
- đường dẫn tuyệt đối, có `..`, hoặc có `\`;
- zip chứa symlink;
- vượt `REGISTRY_PACK_MAX_FILES` file, hoặc vượt `REGISTRY_PACK_MAX_MB` sau giải nén;
- không có đúng một `club.yaml`.

File rác của Finder (`__MACOSX`, `._*`, `.DS_Store`) được bỏ qua.

## 4. Pack thật đã dựng

**`registry/super_league/league.yaml`** có 22 slot, đọc từ 4 trang hình *Betfred Super League Kit Regulations 2025* [NGOÀI: bản PDF ở `bradford_bulls_research/literatures/pdfs/generic-model/regulations-patents/`].
- **Giới hạn diện tích theo quy định:**
  - ngực chính ≤ 300 cm²;
  - lưng trên ≤ 160 cm², lưng dưới ≤ 200 cm²;
  - patch ngực 50 cm²; vai 60 cm²; tay áo 12,5×8,5 cm;
  - cổ áo: 3×32, 2×48 hoặc 2+2 patch;
  - quần: ≤ 200 / 100 cm²; logo nhà sản xuất 42 cm²;
  - tất: một patch phía sau, không ghi cỡ.
- **Bắt buộc:** patch Betfred Super League ở tay phải.
- **Tối đa 3 kit.**
- **Chưa có:** bản 2026. Khi có thì thêm file mới với `valid_from` mới.

**`registry/super_league/clubs/bradford_bulls/club.yaml`** có 2 kit, 18 brand, đọc từ `kits/home.jpg` và `kits/away.jpg`.
- Mọi class của detector production đều có slot trên kit; test `test_shipped_registry_is_structurally_valid` giữ điều này.
- Ellgren nằm ở 2 slot: ngực trên giữa và tất. Đây đúng là trường hợp "một brand ở ≥ 2 vị trí" của 05b K1.

Kết quả `python scripts/registry_validate.py` ngày 2026-12-09 [ĐO-DA]: **2 lỗi, 5 cảnh báo** (bản đầu của doc này ghi 7 cảnh báo; con số đó có trước khi gộp cảnh báo trùng theo kit, review 01 phát hiện).

| Mức | Nội dung | Cần gì |
|---|---|---|
| error | `ellgren`: không có file logo nào trong `logos/` | File logo Ellgren từ CLB hoặc nhà sản xuất |
| error | `logos/romantica black.jpg` rỗng (0 byte, từ 2025-11-19) | Bản logo Romantica đen gửi lại |
| warning | Crest Bradford không có artwork | File crest |
| warning | EM Workwear và Ellgren ở tất: quy định chỉ vẽ một patch sau tất | CLB xác nhận vị trí; mặt trước/sau của tất không đọc được từ ảnh kit |
| warning | Bảng brand→slot chưa được CLB xác nhận | CLB duyệt bảng (cùng 05b K1) |
| warning | Slot `sock_back` của giải chưa có giới hạn kích thước | — |

**Lưu ý:** ảnh kit 2025/26 có patch *Betfred Championship* ở tay phải, không phải patch Super League mà League Pack bắt buộc. Tập ứng viên của Bradford vì thế chứa `super_league_badge`, trong khi trên áo thực tế là logo Championship. Cần bản kit 2026 khi CLB lên Super League.

## 5. Phát hiện cho đường specialist (chưa sửa)

Khi dựng pack, đối chiếu file logo với ảnh kit cho thấy:
- `logos/4 - ChadLaw1.png` là logo "Chadwick Lawrence – Yorkshire's Legal People";
- ảnh kit có đúng logo đó ở vai phải.

Như vậy sponsor mà seed location gọi `lawrence` gần như chắc chắn là class `chadlaw` của detector. Tương tự, `cedar_court` là class `cch` (file `3 - CCH - Master Logo`).

Hiện DB (`location_configs`, kiểm trên bản copy của `app.db` ngày 2026-12-09) vẫn gán:
- Sleeve 1 → `lawrence`;
- Shorts Front → `cedar_court`.

Vì `location_breakdown` so key sau `normalize_class`, hai location này **không bao giờ nhận detection nào**, còn detection `chadlaw`/`cch` không thuộc location nào. Doc 05 (mục Z6) ghi "`lawrence` không có trong detector"; điều đó không đúng nếu Lawrence là Chadwick Lawrence.

Việc này đã nằm trong 05b K2 (chờ CLB xác nhận). Bằng chứng mới làm câu hỏi gửi CLB hẹp lại thành: "Lawrence trên tay áo có phải Chadwick Lawrence không?"
- **Cách sửa khi CLB xác nhận:** thêm `lawrence → chadlaw`, `cedar_court → cch` vào `config.BRAND_ALIASES`. `_canonicalise_brand_keys` sẽ tự đổi các dòng DB.
- **Ảnh hưởng:** số AI % của Sleeve 1 và Shorts Front sẽ đổi từ 0.
- **Chưa làm:** để trong một nhánh `fix/` riêng, không trộn vào Phase 3a.

## 6. API

| Endpoint | Làm gì |
|---|---|
| `GET /api/registry` | Danh sách giải và CLB, mọi version (`origin`: `git` hoặc `upload`), tổng số lỗi và cảnh báo |
| `GET /api/registry/validate` | Toàn bộ issue |
| `GET /api/registry/clubs/{club}/candidates?kit=&slot=&on=` | Tập brand ứng viên (`brand → [slot]`) |
| `POST /api/registry/clubs` (multipart `file` = zip) | 201 + cảnh báo; 422 + issue khi có lỗi; 400 khi zip không dùng được |
| `POST /api/registry/fixtures` (JSON FixturePack) | Như trên; thay bản upload trước của cùng giải-mùa |
| `GET /api/registry/clubs/{club}/artefacts?on=` | `status`: `missing` / `building` / `ready` / `failed`; khi `ready` kèm `summary` và `kitColours` |
| `POST /api/registry/clubs/{club}/artefacts?on=` | 202, dựng (lại) artefact ở nền; dùng cho pack trong git, vốn không qua upload |
| `GET /api/registry/clubs/{club}/artefacts/review.jpg?on=` | Sheet duyệt gallery; 404 khi chưa dựng |

Pack upload được lưu ở `STORAGE_DIR/registry/<league>/<club>/<valid_from>/` và một dòng trong `registry_packs`. Pack trong git không ghi vào DB; hai nguồn được gộp mỗi lần đọc (`routes_registry.current_registry`). Một version trùng giữa git và upload bị từ chối (`duplicate_version`).

## 7. Đã kiểm

- **Test** (`tests/test_registry*.py`, 52 test ngày 2026-12-09):
  - mỗi mã trong 30 mã có ít nhất một test dựng đúng lỗi đó (`test_every_validator_code_has_a_test` giữ điều này); một pack sạch không sinh issue nào;
  - version theo ngày; CLB được kiểm với **mọi** bản quy định giải có hiệu lực trong thời gian version CLB đó dùng (quy định mới giữa mùa có thể làm placement cũ thành sai);
  - lookup ứng viên, có và không có lọc theo slot;
  - round-trip YAML;
  - upload hợp lệ, trùng version, có lỗi, zip-slip, id hoặc file trỏ ra ngoài pack, không phải zip, fixture.
- **Mutation test trên pack Bradford thật** (`tests/test_registry_mutations.py`) [ĐO-DA]: 260 lỗi nhập liệu đơn lẻ, mỗi lỗi một bản sửa, chia 7 loại. Validator bắt **260/260**.

  | Loại | Số mutation |
  |---|---|
  | gõ sai slot | 38 |
  | gõ sai kit | 38 |
  | hai brand cùng slot | 114 |
  | thiếu ảnh mặt sau | 2 |
  | một sponsor hai key | 16 |
  | sponsor CLB ở slot bắt buộc của giải | 38 |
  | anchor lật trái/phải | 14 |

  **Điểm mù còn lại:** brand đặt nhầm vào một slot **có thật** mà còn trống (ví dụ ghi EM Workwear ở `sock_back` thay vì `sock_upper`; slot sai loại như `front_hem_r` thì chỉ ra cảnh báo `kind_mismatch`). Không luật nào bắt được lỗi này; chỉ CLB duyệt bảng (`placements_unconfirmed`) mới bắt được.
- **Pack thật trong repo:** luôn phải qua mọi luật cấu trúc. Riêng thiếu artwork là thiếu dữ liệu, chỉ báo chứ không làm đỏ test.
- **Review độc lập 01** (`bradford_bulls_research/notes/2026-12-09_review-01-registry-3a.md`) tìm ra 4 lỗi; cả 4 đã sửa, mỗi lỗi có test:
  1. trái/phải của anchor ngược với `bodyzones`;
  2. path traversal qua id CLB;
  3. file logo nằm ngoài thư mục pack;
  4. CLB chỉ được kiểm với quy định giải ở ngày bắt đầu, không kiểm các bản quy định ra sau đó.

  Ba lỗi nhỏ cũng đã sửa:
  - một sponsor dưới hai key: `brand_duplicate` theo nội dung file, `brand_same_name`;
  - trùng mã trận giữa các pack;
  - không đọc file `.yml`.
- **Toàn bộ test suite pass;** ruff sạch.

## 8. Chưa kiểm hoặc chưa có

- **Bảng slot của Super League** đọc từ hình vẽ PDF năm 2025. Trái/phải suy từ hướng nhìn của hình (mặt trước: bên trái hình là bên phải người mặc). Chưa ai đối chiếu với văn bản quy định chữ, và chưa có bản 2026.
- **Bảng brand→slot của Bradford** do mình đọc từ ảnh kit, chưa được CLB duyệt (`placements_source: kit_image`).
- **Pose anchor của slot** chọn theo zone gần nhất trong `bodyzones`. Doc 05 đo pose chỉ khớp quy định kit 50–60 %, nên anchor chỉ dùng để tách brand ở ≥ 2 slot, không dùng để định slot.
- **Chưa thử với CLB thứ hai.** Club Pack công khai của các CLB Super League khác (Phase 0, khoảng 1 ngày) là phép thử thật của schema.
- **Artefact (§9) mới kiểm bằng mắt trên một CLB.** Chưa có phép đo nào cho thấy chữ ký màu LAB giúp được bộ lọc đội; hiện nó chỉ là dữ liệu cho bước sau.

## 9. Artefact của Club Pack (3a.4)

Sau mỗi lần upload một Club Pack hợp lệ, backend dựng ở nền (`BackgroundTasks`) bộ artefact của version đó, tại `STORAGE_DIR/registry_artefacts/<league>/<club>/<valid_from>/`:

| File | Nội dung |
|---|---|
| `kit_colours.json` | Mỗi kit: các màu chính (`rgb`, `lab`, CIE Lab D65), tách khỏi nền ảnh kit (`gallery.kit_colours`) |
| `gallery/<brand>/NNNN.jpg` | Ảnh tham chiếu broadcast hoá mà matcher B0 so logo với (design/14) |
| `review.jpg` | Mỗi brand một hàng: file logo, rồi render từ nhỏ tới lớn, để người duyệt nhìn một lượt |
| `summary.json` | Thời điểm dựng, màu nền, số render mỗi brand, `noArtwork`, `skippedFiles` |

Mỗi version chỉ có một lần dựng chạy cùng lúc: request nhận việc giữ chỗ trong bộ nhớ tiến trình, request sau nhận `building` mà không dựng thêm. Server chết giữa chừng thì sau khi khởi động lại trạng thái không kẹt ở `building`; thư mục dở dang bị xoá ở lần dựng sau. Giả định API chạy một tiến trình uvicorn (`backend/Dockerfile`), như job worker. `summary.json` ghi cuối cùng và atomic, nên có nó nghĩa là dựng xong. Lỗi ghi vào `error.txt`, trạng thái thành `failed`.

Chưa có: phát hiện artefact cũ khi file logo trong git đổi mà chưa dựng lại (`summary.json` chưa có hash artwork); chọn version cũ trên dashboard (API có `on=`). Pack trong git không qua upload, nên dựng bằng `POST …/artefacts`. Trang Registry của dashboard có mục "Club artefacts": trạng thái, nút Build/Rebuild, dải màu mỗi kit và sheet duyệt.

Code dùng chung với E0: `app/generic/artefacts.py::club_galleries` là hàm `scripts/e0_constrained.py` gọi, nên gallery duyệt trên dashboard đúng là gallery đã đo. Đã kiểm: E0 chạy lại sau khi tách hàm cho đúng số cũ (open 0.6165, pose~soft chest/back 0.779) [ĐO-DA].

**Lỗi tìm ra nhờ sheet duyệt** (design/14 §5.6). Sheet đầu tiên của Bradford có nhiều ô trống: logo đặt trên tấm nền đặc (MNA, EM Workwear) bị tô một màu thành hình chữ nhật; logo trắng trên nền kem gần như vô hình; huy hiệu Paints & Lacquers tô một màu thành một cục tròn. Ảnh tham chiếu trống giống mọi crop nhạt hoặc tối. Đã sửa ba cơ chế trong `gallery.py`:

- `plate_colour` + `ink_mask`: phát hiện tấm nền (một màu phủ ≥ 50 % ảnh, viền ngoài đặc, có mực khác màu trên đó) và chỉ tô lại phần mực.
- `visible_share`: bỏ màu nền mà < 5 % điểm ảnh của logo nổi lên được.
- `is_blob`: không tạo bản một màu khi phần mực là một khối liền, không lỗ, gần lồi (solidity > 0.7). Ngưỡng đọc từ chính 20 file logo Bradford dùng để chẩn đoán, chỉ một brand nằm trên ngưỡng; chưa kiểm trên CLB khác (design/14 §5.6).

Brand mà artwork không nổi trên màu kit nào cũng vào `noArtwork`. Ngưỡng là `GENERIC_GALLERY_MIN_VISIBLE` (0,05) và `GENERIC_GALLERY_MONO_MAX_SOLIDITY` (0,7); E0 dùng cùng giá trị. Dựng artefact của Bradford (16 brand) mất khoảng 60 giây trên M-series [ĐO-DA].

Test: `tests/test_generic_artefacts.py` (giá trị Lab chuẩn, dựng trên pack tổng hợp, file logo hỏng), `tests/test_registry_routes.py` (upload → `ready` → review.jpg → rebuild → 404), `tests/test_generic_matcher.py` (tấm nền, logo vô hình, huy hiệu đặc).
