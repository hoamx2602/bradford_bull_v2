# Tài liệu hệ thống — Bradford Bulls Logo Analytics

Hệ thống đo lường **sponsor logo exposure** trên video broadcast (rugby league),
tính **EMV (Equivalent Media Value)** cho từng brand và trực quan hóa trên dashboard.

## Đọc theo thứ tự

| # | Tài liệu | Dành cho ai / khi nào |
|---|---|---|
| 1 | [Tổng quan hệ thống](01-overview.md) | Bắt đầu ở đây — bài toán, kiến trúc, cấu trúc repo |
| 2 | [Cài đặt & chạy](02-setup.md) | Setup máy mới: macOS (M-series) và Windows (CUDA) |
| 3 | [Pipeline xử lý](03-pipeline.md) | Hiểu các stage chạy khi upload một video |
| 4 | [Team filter](04-team-filter.md) | Cách hệ thống chỉ đếm logo trên cầu thủ Bradford |
| 5 | [Exposure & EMV](05-exposure-emv.md) | Phương pháp tính điểm và định giá |
| 6 | [Dashboard](06-dashboard.md) | Hướng dẫn dùng frontend (5 tab) |
| 7 | [API reference](07-api.md) | Endpoint backend cho tích hợp |
| 8 | [Annotation & Training](08-annotation-training.md) | Quy trình data Roboflow + train model logo |
| 9 | [Vận hành & Troubleshooting](09-operations.md) | Tuning knobs, lỗi thường gặp, scaling |
| 10 | [Location Breakdown](10-location-breakdown.md) | Bảng vị trí logo: Human/AI/AI Adjusted/Visibility % + công thức + export Excel |
| 11 | [AI % calculation (EN)](11-ai-percentage-calculation.md) | English deep-dive: how every parameter is computed to produce the `AI %` / "AI % Detail" |
| 12 | [Full match → report (CLI)](12-full-match-report.md) | Chạy video full match bằng CLI để lấy Excel Location Breakdown, không cần upload qua web |

## Tài liệu deep-dive (giữ ở repo root)

Các tài liệu nghiên cứu/thiết kế gốc — chi tiết hơn docs ở trên, đọc khi cần đào sâu:

- [`bradford_bulls_research/notes/LOGOS_Exposure_Pricing_Algorithm.md`](../../bradford_bulls_research/notes/LOGOS_Exposure_Pricing_Algorithm.md) — đặc tả đầy đủ thuật toán 3 tầng Visibility → Exposure → EMV
- [`bradford_bulls_research/notes/Production-System-Design.MD`](../../bradford_bulls_research/notes/Production-System-Design.MD) — phân tích thiết kế production system, roadmap 12–18 tháng
- [`bradford_bulls_research/notes/Motion-blur.MD`](../../bradford_bulls_research/notes/Motion-blur.MD) — nghiên cứu xử lý motion blur trong detection
- [`TESTING_GUIDE.md`](../../bradford_bulls_research/archive/frame_selector/TESTING_GUIDE.md) — hướng dẫn test thủ công
- [`backend/README.md`](../backend/README.md) — README kỹ thuật của backend (setup chi tiết, env vars)

## Sơ đồ nhanh

```
Upload video (+ kit away/home)
        │
        ▼
┌─ Backend pipeline ────────────────────────────────────┐
│ frames → team identify → logo detect (filtered)       │
│        → pose/body-zones → exposure → EMV             │
│        → preview video (+audio) → bodyseg overlay     │
└────────────────────────┬──────────────────────────────┘
                         ▼
              Dashboard (Next.js)
   Overview · Match Videos · Brand Insights · Commercial Insights
   Analytics Report (PDF) · Body Segmentation (3D)
```
