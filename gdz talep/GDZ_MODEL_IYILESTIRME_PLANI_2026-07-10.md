# GDZ 4-Model İyileştirme Planı (2026-07-10)

> **Durum:** Sadece tasarım/plan dokümanı. Hiçbir kod değişikliği içermez, uygulamaya başlanmadı.
> Dayanak: 09 Temmuz teslim tahmini (`forecast_log` T+2 kaydı) + gerçekleşen (`actuals_log`)
> karşılaştırması ve 07-07 tarihli önceki 7-günlük backtest analizi. Fazlara başlamadan önce
> kullanıcı onayı gerekir.

---

## 1. Bulgu Özeti (09 Temmuz teslimi üzerinden)

| Model | MAPE | Bias yönü | En kötü nokta | Kök neden hipotezi |
|---|---|---|---|---|
| **XGB** | 9.49% | Tüm gün **YUKARI** (+240 MWh ort.) | 23:00, +388 MWh (+14.9%) | Level-shift — saat deseni yok, düz kayma. Tune edilmemiş + early-stopping yok → günlük retrain varyansı yüksek. 07-07 penceresinde TERSİ yöndeydi → kararsız model. |
| **LGBM** | 6.21% | Tüm gün **AŞAĞI** (-165 MWh ort.) | 14:00, -408 MWh (-12.8%) | Çok-günlük ısınma trendini geç yakalıyor (07-06→09 talep sürekli tırmandı). |
| **CatBoost** | 9.26% | Tüm gün **AŞAĞI** (-261 MWh ort.) | 14:00, **-589 MWh (-18.5%)** ← en kötü tekil | Aynı trend-gecikmesi, en agresif regularization/en kısa lookback → en sert etkilenen. |
| **Chronos** | 7.46% | Tüm gün **AŞAĞI** (-210 MWh ort.) | 14:00, -437 MWh (-13.7%) | Zero-shot, covariate'lerle de aynı öğlen-platosu kaçırılıyor. |
| **Ensemble (canlı)** | 4.12% | -89 MWh | 14:00, -322 MWh | **Şans eseri iyi** — XGB'nin ters yönlü hatası diğer 3'ünü dengeliyor. Gerçek kalibrasyon yok (`meta_w_*` hâlâ NaN, dead-code bug 07-07'den beri düzeltilmedi). |

**Ek risk (Faz 0'a taşındı):** Analiz edilen kayıt `run_2026-07-08_archregen.parquet` — 07-08
sabahının `summary.json`'ı gerçek dosyanın `run_2026-07-08_5aacd449.parquet` olması gerektiğini
söylüyor ama diskte yok, yerine kaynağı belirsiz bir `archregen` rekonstrüksiyonu var
(`wx_temp_fcst`/`wx_ghi_fcst` NaN → muhtemelen perfect-prog hava kullanılmış, gerçek forecast
değil). ADM tarafında aynı tarihte ("07-08, bir günlük forecast_log/arşiv kaybı") yaşanan olayla
aynı belirti — ortak bir kök neden olabilir.

---

## 2. Fazlı Plan (öncelik sırasıyla)

### Faz 0 — Log bütünlüğünü doğrula (ÖNCE bu, sayılara güvenmeden önce)
**Amaç:** "archregen" kaydının nereden geldiğini bulmak; gerçek `5aacd449` T2 yazımının neden
kaybolduğunu/üzerine yazıldığını tespit etmek.
- `gdz_live_logs/forecast_log` ve `monitoring.duckdb`'yi yazan tüm kod yollarını tara
  (`write_forecast_log`, `rebuild_duckdb_views`, olası bir prune/compaction adımı).
- Aynı zaman diliminde ADM tarafında yaşanan 07-08 kaybıyla ortak bir subprocess/paylaşımlı
  kod yolu olup olmadığını kontrol et.
- Bulgu: gerçek canlı yazım kayboluyorsa → kalıcı log-yazma bug'ı, ayrı acil fix gerekir
  (mevcut fazların analiz güvenilirliğini etkiler).
- **Çıktı:** kısa bulgu notu; Faz 1-4 sayısal hedefleri gerekirse bu bulguya göre revize edilir.
- **Efor:** düşük (yarım gün, kod okuma + log arama).

### Faz 1 — Saat-bazlı additive bias correction (en ucuz, en yüksek etki)
**Amaç:** Her modelin kendi sistematik saatlik hatasını, tahminden SONRA sabit bir düzeltmeyle gider.
- LGBM/CatBoost/Chronos için 11h-17h aralığına **pozitif** düzeltme (öğlen-platosu az-tahmin).
- XGB için tüm gün **negatif** düzeltme (level-shift), ağırlıklı gece saatlerinde (22-23h) daha güçlü.
- Düzeltme katsayıları: son 7-14 günlük `forecast_log`×`actuals_log` join'inden saat-bazlı ortalama
  hata (bias) hesapla — ADM'nin daha önce reddedilen "holiday multiplier" değil, düz saatlik offset.
- Uygulama noktası: `pipeline/05_postprocess.py` (GDZ'nin kendi postprocess adımı) — model
  çıktısına saat-indeksli sabit ekle/çıkar.
- **Doğrulama:** düzeltme SONRASI son 7 gün üzerinde geriye dönük MAPE/bias — düzelme yoksa
  (ADM'de holiday-multiplier'ın kötüleştirdiği gibi) devre dışı bırak.
- **Efor:** düşük (1 gün — hesaplama + wiring + backtest doğrulama).

### Faz 2 — Ensemble ağırlıklarını gerçek kalibrasyonla bağla
**Amaç:** `config_live_gdz.py:CALIBRATED_ENSEMBLE_WEIGHTS` dead-code bug'ını kapat; ensemble'ın
"şans eseri iyi" olmaktan çıkıp her gün tutarlı çalışmasını sağla.
- `04_predict_48h.py`'deki düz `.mean(axis=1)` yerine, Faz 1 bias-correction SONRASI model
  çıktıları üzerinden grid-search veya ridge-stacking ile ağırlık fit et (ADM'nin as-of backtest
  + LOO kalibrasyon deseni referans).
- Şu an ölü olan `meta_w_xgb/lgbm/cat/chronos` kolonlarını gerçek değerlerle doldur (forecast_log
  şeması zaten hazır, sadece hesaplama eksik).
- **Doğrulama:** eşit-ağırlık ortalamasına karşı geriye dönük (son 14-30 gün) MAPE karşılaştırması.
- **Efor:** orta (2-3 gün — backtest altyapısı + fit + wiring).

### Faz 3 — XGB'yi tune et + stabilize et
**Amaç:** Günden güne yön değiştiren level-shift bias'ı azaltmak (07-07'de aşağı, 07-09'da yukarı).
- Early stopping ekle (şu an yok).
- Optuna ile hafif hyperparametre taraması (ADM'nin tune edilmiş LGBM/CatBoost setlerine benzer
  yaklaşım — lr/num_leaves/depth aralığı).
- Sabit `random_state` + günlük retrain'ler arası varyansı ölçen bir kontrol testi ekle (aynı
  veriyle 2 kez eğit, tahmin farkını raporla — yüksekse model gerçekten kararsız demektir).
- **Doğrulama:** 07-07 ve 07-09 pencerelerinin ikisinde de bias yönü/büyüklüğü stabilize olmalı.
- **Efor:** orta-yüksek (3-5 gün — GDZ'de XGB'nin hiç backtest geçmişi yoktu, sıfırdan kurulacak).

### Faz 4 — Trend/momentum feature'ları (LGBM/CatBoost/Chronos'un öğlen az-tahmini için)
**Amaç:** Çok-günlük ısınma/talep artış trendini modellerin daha hızlı yakalaması.
- 3 günlük rolling delta / day-over-day artış oranı feature'ı ekle (`gbdt_features.py`).
- Chronos için covariate setine benzer bir trend sinyali ekle (mevcut lag/rolling setine ek).
- Örnek ağırlıklandırma: son N günü daha ağırlıklı sample-weight ile eğitme denemesi (ADM'nin
  weekend-split deneyiminden ders: önce küçük ölçekte A/B testi, doğrudan canlıya almadan).
- **Doğrulama:** öğlen-plato saatlerinde (11-17h) geriye dönük bias'ın küçülmesi.
- **Efor:** orta (2-3 gün — feature ekleme + 3 modelin yeniden backtest'i).

---

## 3. Sıra ve Bağımlılıklar

```
Faz 0 (log doğrulama) ──► sayılara güven onaylanır/revize edilir
                              │
Faz 1 (bias correction) ─────┤
                              ▼
Faz 2 (ensemble kalibrasyon) ─┤ (Faz 1'in düzeltilmiş çıktısı üzerine kurulur)
                              │
Faz 3 (XGB tuning)  ──────────┤ (paralel yürütülebilir, Faz 1-2'ye bağımlı değil)
                              │
Faz 4 (trend feature) ────────┘ (Faz 1-2'den sonra en yüksek marjinal etkiyi verir)
```

**Önerilen başlangıç:** Faz 0 kısa sürer ve veri güvenilirliğini netleştirir — sonrasında
Faz 1 (en ucuz, en hızlı kazanç) ile devam edilmeli. Faz 3 (XGB tuning) istenirse Faz 1 ile
paralel başlatılabilir çünkü bağımsız bir iştir.

---

## 4. Açık Sorular (kullanıcıya)

1. Faz 0'daki log-bütünlüğü araştırmasını şimdi mi yapalım, yoksa doğrudan Faz 1'e mi geçelim
   (bulgular yön olarak zaten 3-4 günlük pencerede tutarlı, büyük ihtimalle gerçek)?
2. XGB için sıfırdan backtest/tuning altyapısı (Faz 3) öncelik mi, yoksa önce 3 GBDT+Chronos'un
   bias-correction'ı (Faz 1-2, Faz 4) mi bitirilsin?
3. Faz 1'deki saatlik düzeltme katsayıları için kaç günlük pencere kullanılsın (7 gün mü, 14 gün mü)?
