# P2 — eksik-log audit (forecast_log / REGEN şemaları vs kampanya analiz ihtiyaçları)

> LAB_PLAN.md §P2 "ilk adım". Kaynak: `monitoring/schema.py` (FORECAST_LOG_SCHEMA,
> ADM+GDZ ortak), gerçek `_logs/{adm,gdz}/forecast_log/*.parquet` içerikleri (P0.smoke
> koşusundan), `output/**/*_REGEN.*` dosyaları (ADM: xlsx delivery arşivi, GDZ:
> `*_models_REGEN.parquet`). "İhtiyaç" sütunu LAB_PLAN §P2-P4'ün (training_meta,
> Chronos quantile, diagnose.py/SHAP, eval_protocol/DM testi) doğrudan talep ettiği
> alanlardır.

| İhtiyaç | Mevcut mu? | Hangi dosya / not |
|---|---|---|
| Alt-model ham tahminleri (XGB/LGBM/CAT/Chronos) | ✅ VAR | `forecast_log` (`y_pred_xgb/lgbm/cat/chronos`); GDZ REGEN (`*_T1_Pred/_T2_Pred`) |
| Ensemble ağırlıkları (meta_w_*) | ✅ VAR | `forecast_log.meta_w_xgb/lgbm/cat/chronos`, `meta_method` |
| Postprocess delta zinciri (override/subst/pv_bias) | ✅ VAR | `forecast_log.override_delta/subst_delta/pv_bias_delta` |
| Takvim/horizon/hava bağlamı | ✅ VAR | `forecast_log.day_type/flag_*/horizon_days/wx_temp_fcst/wx_ghi_fcst` |
| **best_iteration (erken durdurma sonucu)** | ❌ YOK | `forecast_log.model_versions` şemada VAR ama pratikte hep `"{}"` (boş) — P0.smoke koşusunda doğrulandı. Hiçbir yerde best_iteration/n_estimators-effective loglanmıyor. |
| **Train window (fold'un eğitim aralığı)** | ❌ YOK | Hiçbir dosyada yok — `feature_snapshot_ref` şemada VAR ama hep `None`. |
| **n_samples (eğitim satır sayısı)** | ❌ YOK | Sadece konsola print ediliyor (`"Training Model A on N samples"`), diske yazılmıyor. |
| **Sample-weight özeti (recency ağırlığı)** | ❌ YOK | `recency_sample_weight()` her fold'da hesaplanıyor ama sonucu hiç loglanmıyor. |
| **Feature list hash (repro/drift kontrolü)** | ❌ YOK | Feature listesi hiçbir yerde persist edilmiyor (P1'in `feature_list.txt`'i STATİK bir anlık görüntü, fold-bazlı değil). |
| **Fit süresi** | ❌ YOK | Loglanmıyor. |
| **Kütüphane sürümleri (xgboost/lightgbm/catboost/sklearn)** | ❌ YOK | Loglanmıyor — repro için kritik (P1 MODEL_CARD'da "HPO tarihi/CV tanımı izlenemez" B5 bulgusuyla aynı kategori risk). |
| **Chronos TÜM quantile çıktıları** | ❌ YOK (hesaplanıp atılıyor) | ADM: `chronos_manager.py::predict_horizon` `pred_df`'i (0.1/0.5/0.9) hesaplıyor, sadece medyanı (`"0.5"`) döndürüyor, geri kalanı discard. GDZ: `04_predict_48h.py::predict_chronos` `pred_48h` (48×9 quantile matrisi) hesaplıyor, `get_median()` ile medyana indirgeyip discard. |
| **Chronos fallback bayrağı** | ⚠️ KISMEN VAR | `run()` içinde `chronos_ok` (GBDT-only fallback) var ve `forecast_log.chronos_ok`'a yazılıyor — ama Chronos'un KENDİ iç fallback'i (`get_median`'ın "orta kolon" fallback'i, adapter yüklenemezse base-model fallback'i) hiçbir yerde ayrı flag'lenmiyor. |
| REGEN'de model-versiyon/parametre izi | ❌ YOK | GDZ REGEN parquet kolonları sadece tahmin değerleri (`LGBM_T1_Pred` vb.) — hangi parametrelerle/hangi kod sürümüyle üretildiği yok. |

## Sonuç

forecast_log/REGEN şemaları **tahmin sonucu + ensemble/postprocess zincirini** iyi
kapsıyor (P3 eval protokolü — DM testi, Ladder gate — için yeterli), ama
**eğitim tarafını (fold içi model durumu)** hiç kapsamıyor. Bu satırlar P2'nin
gerekçesidir: P4 diagnostic motorunun "4 modelin hepsi aynı yöne mi sapıyor,
model kararlı mı" gibi domain-akıl-yürütme soruları (L16) için best_iteration/
feature-hash/fit-süresi gibi model-içi sinyaller gerekli — bugün bunlar için
konsol print'inden başka kayıt yok. Aşağıdaki entegrasyon bu boşluğu
`campaign/training_meta.py` ile kapatır (bkz. LAB_PLAN.md §H 2026-07-16 P2 notu).
