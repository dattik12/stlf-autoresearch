# MODEL_CARD — GDZ / chronos / v0.1

> Otomatik uretildi: `campaign/build_registry.py` (LAB_PLAN.md SS-P1). Elle duzenlenmez —
> bir sonraki registry surumu (v0.2+) kampanya kazanimlariyla dogar.

## Kimlik
- Tenant: **GDZ**
- Model ailesi: **chronos**
- Registry versiyonu: **v0.1** (v0.1 = canli koddan statik anlik goruntu, artefakt/agirlik dosyasi yok)
- Kaynak: `MODEL_AUDIT_VE_OPTIMIZASYON_PLANI_2026-07-13.md (SS-G)`, `LAB_PLAN.md` SS-P1

## Egitim duzeni (ozet — ayrinti icin training_regime.json)
- MAX_TRAIN_SIZE: None
- Recency half-life (gun): None (aktif: None)
- Early stopping: None
- Weekend split: None
- Refit (best-iteration'da tum veriyle): gunluk (her origin icin yeniden context'ten tahmin, agirlik guncellemesi yok)
- Objective/loss: None

## Bilinen zayifliklar (audit SS-G'den bu modele dusenler)
- B1: Adaptif ensemble katmanlari (Rolling Ridge/inverse-MAPE) HIC devreye girmedi — canli fiilen statik agirlikta calisiyor, Chronos'un ensemble'daki gercek katkisi bu yuzden dogrulanmamis.
- B15 (GDZ): ensemble_weights.py rolling-agirlik sorgusu horizon_day='T2_yarin' filtreliyor ama gercek uretici 'T+1'/'T+2' yaziyor — isim uyusmazligi yuzunden GDZ rolling ensemble agirligina ASLA gecmiyor, DEFAULT'ta kaliyor.
- L5 (LAB kurali): Chronos retrain/inference AGIR (CUDA'da bile) — GBDT tek-model kampanyalarinda Chronos hic kosulmaz, kendi kampanyasi dusuk rung butcesiyle ayri ele alinir.
- B10: 12 Temmuz post-mortem — iki tenant FARKLI kok neden (ADM oglen/PV blogu over-forecast; GDZ gece/aksam under-forecast). Ensemble/bias cozumleri tenant-basina ayri degerlendirilmeli.
- B12: lag168-blend (ADM) ve sabit saatlik bias-correction (GDZ) walkforward A/B'de KAYBETTI — tekrar denenmesin (ledger-dedup ornegi).
- B13: master.parquet'teki Milli_Bayram kolonu 2018/2019/2023/2024'te gercek milli bayramlari flaglemiyor (Secim_Gunu'nun kopyasi); canli/forecast satirlarinda hep 0 — feature matrisi bu bug'i tasiyor olabilir.
- B14: Ramazan/Kurban gun-numarasi egitim (master) ile canli/forecast (_backfill_calendar_columns) arasinda SISTEMATIK FARKLI konvansiyon kullaniyor (train/serve skew) — 2018-2022 gecis saatlerinde dogrulandi.

## Acik sorular
- LoRA adaptorun (ADM) zero-shot'a (GDZ) karsi gercek katkisi izole A/B ile hic olculmedi (kampanya P6.0 oncelik kuyrugunda GDZ-Chronos/ADM-Chronos en sona birakildi, bkz. LAB_PLAN.md SS-C).
