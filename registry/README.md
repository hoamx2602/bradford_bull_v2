# registry

Cấu hình theo giải và CLB. Đây là **dữ liệu cấu hình, không phải model**, và là
nơi đặt League Pack / Club Pack / Fixture Pack của generic platform
([docs/design/10](../docs/design/10-generic-cold-start-platform.md), Phase 3a ở
[docs/design/11](../docs/design/11-plan-generic-platform.md), định dạng và luật
kiểm ở [docs/design/13](../docs/design/13-registry-packs.md)).

```
registry/
└── super_league/
    ├── league.yaml          LeaguePack: slot của áo/quần/tất, giới hạn cm², logo bắt buộc (RFL 2025)
    ├── fixtures/*.yaml      FixturePack: kit mỗi đội mặc mỗi trận (chưa có)
    └── clubs/
        └── bradford_bulls/
            ├── club.yaml    ClubPack: kit, brand → logo + slot theo kit
            ├── kits/        home.jpg, away.jpg — ảnh kit chính thức (cũng là nguồn kit anchors)
            └── logos/       file logo sponsor gốc (biến thể theo kit: `kit_logos` trong club.yaml)
```

- Một file = một version; version phân biệt bằng `valid_from` (CLB đổi sponsor giữa
  mùa thì thêm `club-<ngày>.yaml`, không sửa bản cũ). Trái/phải là của người mặc.
- Kiểm toàn bộ: `cd backend && python scripts/registry_validate.py`
  (thêm `--table bradford_bulls away` để in bảng brand → slot). Exit code 1 khi có lỗi.
- Pack thêm qua API (`POST /api/registry/clubs`) nằm trong storage + bảng
  `registry_packs`, không nằm ở đây.

Bản PDF quy định kích thước sponsor (RFL Kit Regulations 2025) nằm ở
`../bradford_bulls_research/literatures/pdfs/generic-model/regulations-patents/`.
