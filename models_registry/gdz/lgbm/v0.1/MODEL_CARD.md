# MODEL_CARD — GDZ / lgbm / v0.1

> Otomatik uretildi: `campaign/build_registry.py` (LAB_PLAN.md SS-P1). Elle duzenlenmez —
> bir sonraki registry surumu (v0.2+) kampanya kazanimlariyla dogar.

## Kimlik
- Tenant: **GDZ**
- Model ailesi: **lgbm**
- Registry versiyonu: **v0.1** (v0.1 = canli koddan statik anlik goruntu, artefakt/agirlik dosyasi yok)
- Kaynak: `MODEL_AUDIT_VE_OPTIMIZASYON_PLANI_2026-07-13.md (SS-G)`, `LAB_PLAN.md` SS-P1

## Egitim duzeni (ozet — ayrinti icin training_regime.json)
- MAX_TRAIN_SIZE: 22000
- Recency half-life (gun): 60 (aktif: True)
- Early stopping: YOK (B5 — sabit 1000/1000/1000 agac, HPO/erken-durdurma gormedi)
- Weekend split: backtest script'lerinde opsiyonel parametre (varsayilan False); production 04_predict_48h.py bunu kullanmiyor (tek model)
- Refit (best-iteration'da tum veriyle): yok (early-stopping olmadigi icin 'best-iteration'a refit' kavrami gecerli degil; her origin icin tek seferlik egitim)
- Objective/loss: regression (L2)

## Bilinen zayifliklar (audit SS-G'den bu modele dusenler)
- B5: HPO izlenemez SageMaker kalintisi (ADM); GDZ hic HPO gormedi.
- B6: Loss/metrik uyumsuzlugu (L2/MAPE). ADM reg_alpha/reg_lambda (~1.0/6.6) HPO'da yeniden aransin diye not edilmis (audit'te '45/35 asiri agresif' orjinal notu farkli bir HPO turuna ait olabilir — v0.1 params.json'daki gercek deger burada aynen yansitildi, tutarsizlik varsa arastir).
- B8: Feature asimetrisi (yukarida XGB ile ayni).
- B10: 12 Temmuz post-mortem — iki tenant FARKLI kok neden (ADM oglen/PV blogu over-forecast; GDZ gece/aksam under-forecast). Ensemble/bias cozumleri tenant-basina ayri degerlendirilmeli.
- B12: lag168-blend (ADM) ve sabit saatlik bias-correction (GDZ) walkforward A/B'de KAYBETTI — tekrar denenmesin (ledger-dedup ornegi).
- B13: master.parquet'teki Milli_Bayram kolonu 2018/2019/2023/2024'te gercek milli bayramlari flaglemiyor (Secim_Gunu'nun kopyasi); canli/forecast satirlarinda hep 0 — feature matrisi bu bug'i tasiyor olabilir.
- B14: Ramazan/Kurban gun-numarasi egitim (master) ile canli/forecast (_backfill_calendar_columns) arasinda SISTEMATIK FARKLI konvansiyon kullaniyor (train/serve skew) — 2018-2022 gecis saatlerinde dogrulandi.

## Acik sorular
- ADM reg_alpha/reg_lambda buyuklugunun kasitli mi yoksa HPO gurultusu mu oldugu belirsiz.
