# ADM (Aydem) vs GDZ (İzmir+Manisa) — Sistem Karşılaştırması & Darboğaz Analizi

> Hazırlanma: 2026-07-03. Amaç: iki STLF sisteminin mimarisini karşılaştırıp, **T+2 MAPE düşürme** için her ikisinde de gerçek darboğazı ve geliştirme fırsatlarını çıkarmak.
> Kaynaklar: ADM `Boray/p0_updated` (README, config.py, src/stacking_manager.py, src/adaptive_stacking.py, CONTROL.md, lessons.md); GDZ `çağatay/gdz talep`.

---

## 1. Mimari — yan yana

| | **ADM (olgun kardeş)** | **GDZ (bizim)** |
|---|---|---|
| Base modeller | **XGB + LGBM + CatBoost** (3 GBDT) + **Chronos-2 (LoRA fine-tuned)** + Toto + ANN (opsiyonel) | **LightGBM (1 GBDT)** + **Chronos-2 (zero-shot)** |
| GBDT çeşitliliği | 3 aile, ayrı HPO (Optuna), ayrı drop-list (XGB=A1+A3, CAT=A2) | 1 model, sabit LGB_PARAMS |
| Chronos | LoRA adapter (`chronos_lora_turkforecast`) TR yüküne fine-tune | Zero-shot, adapter yok |
| Stacking stratejileri | **15 strateji**: Simple_Average, Inverse_MAPE, Rolling_Ridge(+Context), **Hourly_Ridge, Hourly_FWLS_Ridge, Conditional_Ridge, Segment_Meta_Ridge, Interaction_Ridge, GBDT_Stacking (meta-boosting)** + walk-forward strateji seçimi | **1 strateji**: global Rolling-Ridge (T1/T2 ayrı), 2 katsayı |
| T+2 stratejisi | Chronos recursive + GBDT recursive | GBDT recursive (Chronos non-recursive) |
| Tatil | holiday_lag_clean + holiday_substitution (10-11 kategori, optimize alpha) | bayram→GBDT routing (Faz B) |
| PV/solar | pv_bias_correction (lookup table) | yok (teşhis edildi, solar imza yok) |
| Hava | **NWP HENÜZ YOK** (sourcing planı aşamasında) | **Faz 2.5b: gerçek Open-Meteo forecast ENTEGRE** ✅ |
| Baseline | **2.1310% MAPE** (365-fold, 48h blended, all_chronos) | **T2 2.409% / T1 1.908%** (blended ≈2.16%) |

**Kritik nokta:** ADM 2.13% *48h-blended*; GDZ T2-only 2.41% ama blended (T1 1.91 + T2 2.41)/2 ≈ **2.16%** → **iki sistem aslında neredeyse aynı doğrulukta.** GDZ, ADM'nin sahip olduğu makine parkının çok azıyla aynı yere gelmiş.

---

## 2. En önemli bulgu — "conditional ridge / boosting yapabilir miyiz?" sorusunun cevabı

Kullanıcının sezgisi (saat-bazlı ridge, segment-conditional, fold-öğrenen boosting) **ADM'de birebir inşa edildi**: 15 strateji arasında `Hourly_Ridge`, `Conditional_Ridge`, `Segment_Meta_Ridge`, `GBDT_Stacking` (meta-boosting) hepsi var + walk-forward strateji seçimi.

**Sonuç: hepsi kaybetti.** ADM production'da `ADAPTIVE_STRATEGY = "rolling_ridge"` — yani GDZ'nin kullandığı **aynı sade global rolling ridge**. Fancy conditional/hourly/segment/boosting stratejilerinin hiçbiri sade rolling ridge'i yenemedi.

Dahası ADM CONTROL.md (2026-06-24) **"MODEL KUYUSU KURUYOR"** ilan ediyor:
- Son 3 tur (8 plan): **0/8 hit rate, +0pp kümülatif kazanç.**
- Model-adreslenebilir bütçe: nominal 15-20 bps → **gerçek 3-7 bps, gürültü tabanının (5-7 bps) altında.**
- 3+ stop-sinyali eşiği aynı anda tetiklendi.

Bu, GDZ'nin bağımsız bulduğu örüntünün **birebir doğrulaması**: mevcut sinyalleri yeniden yapılandırmak/yeniden ağırlıklandırmak (GDZ'de 7 başarısız deney: weekend-split, holiday-multiplier×3, recursive-T1, retrain-cadence, target-transform) ensemble seviyesinde kazanç üretmiyor. **Ne ADM'nin 15 stratejisi ne GDZ'nin target-transform'u — stacking/model katmanı darboğaz DEĞİL.**

---

## 3. Ortak darboğaz: **girdi sinyali (hava tahmini kalitesi)**, model değil

ADM CONTROL.md açıkça: **(b) girdi tarafı (NWP) potansiyeli 0.10-0.15pp ortalama, sunset T+2'de 0.30-0.50pp — model bütçesinden (c) 10-20× büyük.** Önerilen pivot: NWP sourcing, model kuyruğunu dondur.

GDZ segment analizi aynı yeri işaret ediyor: T+2 hatasının **%42'si peak 11-18h** (sıfır-bias varyans → düzeltmeyle çözülmez, daha iyi sinyal gerekir), sıcak-peak GBDT ekstrapolasyon tavanı. Bunlar hava-forecast-kalitesi darboğazının belirtileri.

**İroni / GDZ'nin avantajı:** ADM'nin en büyük kaldıracı (gerçek NWP hava forecast) **GDZ'de zaten yapıldı** (Faz 2.5b, Open-Meteo Historical Forecast). Yani GDZ, input tarafında ADM'nin *önünde*. ADM 2-3 haftalık NWP araştırmasına girmek üzere; GDZ o işi bankaya yatırmış.

---

## 4. Darboğaz — sistem bazında

**ADM darboğazı:** Model katmanı doygun (0/8, model kuyusu). Tek kalan kaldıraç NWP hava forecast — henüz entegre değil. Fazlalık: 15 stratejinin 14'ü ölü ağırlık (bakım maliyeti, winner hâlâ rolling_ridge).

**GDZ darboğazı:** (1) **Base-model çeşitliliği düşük** — tek GBDT (LightGBM). Ridge stacker'ın sömürebileceği hata çeşitliliği sınırlı. (2) Peak/sıcak-peak T+2 varyansı — hava forecast lead-time kalitesi (Open-Meteo blended nowcast, gerçek 24-48h forecast değil). (3) Chronos zero-shot (fine-tune yok).

---

## 5. Geliştirme önerileri

### GDZ için (T+2 MAPE düşürme, öncelik sırası)

1. **Base-model çeşitliliği ekle: CatBoost (+ opsiyonel XGB) → 3'lü GBDT + Chronos.** ⭐ EN UMUT VERİCİ.
   - Neden farklı: bu "mevcut sinyali yeniden yapılandırma" DEĞİL — ridge'e **genuinely farklı hata yapısı** verir (CatBoost'un ordered-boosting/kategorik işleyişi LGB'den farklı hatalar üretir). ADM tam bu yüzden 3 GBDT tutuyor.
   - GDZ'de HİÇ denenmedi. ADM `src/catboost_manager.py` port edilebilir. Ridge 2→3-4 girdiye çıkar.
   - Risk: düşük (yeni model eklemek, mevcut yapıyı bozmaz). Beklenen: ADM'de base-diversity işe yaramıştı; GDZ'de stacker daha zengin seçim yapar.

2. **Chronos LoRA fine-tune (ADM `chronos_lora_turkforecast` yaklaşımı).**
   - Zero-shot→TR-yüküne-adapte: T+2'de Chronos'un June/rejim-değişim zaafını azaltabilir. Pahalı (GPU, eğitim) ama genuine yeni bilgi.

3. **Hava forecast lead-time kalitesini yükselt** (ortak #1 kaldıraç).
   - Open-Meteo blended-nowcast yerine gerçek issue-time 24-48h forecast (ECMWF/GFS ensemble). Peak T+2 varyansına doğrudan iner.

4. **Yapma:** conditional/hourly/segment ridge, meta-boosting — ADM'de 15 strateji denendi, sade rolling ridge'i yenemedi. GDZ'de tek-GBDT ile daha da az işe yarar (bölünecek çeşitlilik yok).

### ADM için

1. **NWP sourcing** (kendi önerdikleri A/D pivotu) — model kuyusu kurudu, tek gerçek kaldıraç bu.
2. **GDZ'den Open-Meteo forecast entegrasyonunu port et** — GDZ Faz 2.5b (`weather_fetch.py::fetch_all_gdz_forecast`, Historical Forecast API) EPDK-lisanslı NWP'ye ucuz köprü; ADM 2-3 haftalık araştırma yerine GDZ'nin hazır çözümünü deneyebilir.
3. **15 stratejiyi buda** — winner rolling_ridge; conditional/hourly/segment stratejileri bakım yükü, kazanç yok (lessons.md L1: bunlar winner-strategy sensitivity yaratıp diff'leri maskeliyor).

---

## 6. Tek cümle

**İki sistem de aynı doğruluk platosunda (~2.1-2.16% blended) ve aynı duvara çarptı: darboğaz ensemble/model zekası değil (ADM 15 strateji + 4-6 model ile kanıtladı — hepsi sade rolling ridge'e yenildi), girdi sinyali = hava forecast kalitesi. GDZ input tarafında ADM'nin önünde (Faz 2.5b hazır); GDZ'nin tek denenmemiş ucuz model kaldıracı base-model çeşitliliği (CatBoost eklemek).**
