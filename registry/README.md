# registry

Cấu hình theo giải và CLB. Đây là **dữ liệu cấu hình, không phải model**, và là
nơi đặt League Pack / Club Pack của generic platform
([docs/design/10](../docs/design/10-generic-cold-start-platform.md), Phase 3a ở
[docs/design/11](../docs/design/11-plan-generic-platform.md)).

```
registry/
└── super_league/
    └── clubs/
        └── bradford_bulls/
            ├── kits/    home.jpg, away.jpg — ảnh kit chính thức (nguồn kit anchors)
            └── logos/   file logo sponsor gốc
```

Sẽ thêm khi làm Phase 3a: `super_league/league.yaml` (slot template, quy định
kích thước) và `clubs/<club>/club.yaml` (kit, sponsor theo slot).

Bản PDF quy định kích thước sponsor (RFL Kit Regulations 2025) nằm ở
`../bradford_bulls_research/literatures/pdfs/generic-model/regulations-patents/`.
