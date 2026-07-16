# GDZ 48-Saat STLF Metodoloji Planı
## Chronos-2 + GBDT Hibrit Ensemble (T+25:T+48 Odakli)

---

## 1. PROBLEM TANIMI

### 1.1 Hedef
- **GDZ Elektrik** (İzmir + Manisa) için 48 saatlik saatlik tüketim tahmini (STLF)
- **Ana odak**: T+25 → T+48 (önümüzdeki günün ertesi = "day-after-tomorrow")
- **Yan odak**: T+1 → T+24 (önümüzdeki gün = day-ahead)
- **Çıktı**: Nokta tahmini + olasılıksal aralıklar (quantile'lar)

### 1.2 Neden T+25:T+48 Zor?
| Zorluk | Açıklama |
|---|---|
| Horizon bozulması | Hata uzaklıkla büyür; T+25:T+48 T+1:T+24'ten çok daha zor |
| Kısa lag kaybı | T+25 için `Lag24h = actual[T+1]` → gelecekte, elimizde yok! |
| Hava durumu belirsizliği | 2-gün-önceden hava tahmini daha gürültülü |
| Recursive hata birikimi | T+1 tahminlerini T+2 girdisi yaparsan hata birikiyor |
| Mevsimsel kayma | 48 saat = 2 gün; haftanın günü değişebilir (Pzt→Çar) |

### 1.3 KPI'lar
| Metrik | Tip | Odak |
|---|---|---|
| **T+25:T+48 MAE** | Nokta | Ana KPI |
| T+25:T+48 RMSE | Nokta | Büyük hatalara duyarlı |
| T+25:T+48 MAPE | Nokta | Oransal hata |
| T+25:T+48 wQL | Olasılıksal | Quantile kalibrasyonu |
| T+25:T+48 CRPS | Olasılıksal | Dağılım kalitesi |
| T+1:T+24 MAE | Nokta | Yan KPI (baseline) |
| Pinball loss (q=0.1,0.5,0.9) | Olasılıksal | Quantile başına |

### 1.4 Baseline Modelleri (kıyaslama)
1. **Persistence**: Son 24 saatin tekrarı
2. **Seasonal Naive**: Geçen haftanın aynı saatleri (Lag168h)
3. **Chronos-only**: Saf Chronos-2, kovaryatsız
4. **Chronos+cov**: Chronos-2, kovaryatlı
5. **GBDT-only**: XGBoost/LightGBM (Chronos'suz)
6. **Full Ensemble**: Chronos + GBDT + stacking (ÖNERİLEN)

---

## 2. MİMARİ GENEL BAKIŞ

```
┌─────────────────────────────────────────────────────────────┐
│  CONTEXT: Son 2048 saat gerçek tüketim + kovaryatlar        │
│  (2018-01-22 → forecast origin)                              │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  CHRONOS-2 (amazon/chronos-2, 120M T5)                      │
│  + Kovaryat paneli (past-only + future-known)               │
│  + Direct 48h prediction (prediction_length=48)             │
│  → 9 quantile × 48 saat olasılıksal tahmin                  │
└───────────────────────────┬─────────────────────────────────┘
                            │
              ┌─────────────┴─────────────┐
              ▼                           ▼
┌─────────────────────────┐  ┌─────────────────────────────┐
│  T+1: Saatler 1-24      │  │  T+2: Saatler 25-48  ★FOKUS │
│  Chronos quantile'ları  │  │  Chronos quantile'ları      │
└───────────┬─────────────┘  └─────────────┬───────────────┘
            │                              │
            ▼                              ▼
┌─────────────────────────┐  ┌─────────────────────────────┐
│  GBDT T+1 Model         │  │  GBDT T+2 Model  ★FOKUS     │
│  - XGBoost              │  │  - XGBoost (T+2 özel)       │
│  - LightGBM             │  │  - LightGBM (T+2 özel)      │
│  - CatBoost             │  │  - CatBoost (T+2 özel)      │
│  Feature'lar:           │  │  Feature'lar:               │
│   - Lag24h/48h/168h     │  │   - Lag168h/336h/504h       │
│   - Calendar (T+1)      │  │   - Lag192h/216h (T+2 lag)  │
│   - Weather actual      │  │   - Calendar (T+25:T+48)    │
│   - Chronos T+1 pred    │  │   - Weather forecast        │
│   - Rolling stats       │  │   - Chronos T+2 pred ★      │
│                         │  │   - Chronos T+1 pred (ctx)  │
│                         │  │   - Chronos q-spread        │
└───────────┬─────────────┘  └─────────────┬───────────────┘
            │                              │
            └──────────┬───────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  ADAPTIVE STACKING (Rolling Ridge)                          │
│  - Horizon-spesifik ağırlıklar                              │
│  - T+2'de GBDT ağırlığı daha yüksek                         │
│  - Chronos'un "shape" + GBDT'nin "correction"               │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  BIAS CORRECTION LAYERS                                     │
│  1. Solar/PV bias correction (GES öğlen traşlama)           │
│  2. Holiday substitution (bayram lag kirliliği)             │
│  3. Weather bias correction (sıcaklık sapması)              │
│  4. Post-holiday recovery multiplier                        │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  FİNAL 48-SAAT TAHMİN                                       │
│  - T+1:T+24 nokta + %10/%50/%90 aralıkları                  │
│  - T+25:T+48 nokta + %10/%50/%90 aralıkları  ★OPTİMİZE     │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. VERİ STRATEJİSİ

### 3.1 Veri Split
| Set | Dönem | Amaç | Saat |
|---|---|---|---|
| Train | 2018-01 → 2023-12 | Model eğitimi | ~52,500 |
| Validation | 2024-01 → 2024-12 | HPO + early stopping | ~8,760 |
| Test (backtest) | 2025-01 → 2026-05 | Final değerlendirme | ~12,000 |

### 3.2 CV Stratejisi (Time-Series)
- **Rolling origin** (expanding window)
- Her fold: 48 saatlik test penceresi
- Train: forecast origin'e kadar tüm geçmiş
- `MAX_TRAIN_SIZE = 22000` (~2.5 yıl) → concept drift için
- `NUM_OF_SPLITS = 365` → günlük rolling
- Warmup: `WARMUP_PERIOD = 504` (Lag504h için)

### 3.3 Hava Durumu: Actual vs Forecast
| Mod | Train | Inference |
|---|---|---|
| **Actual** (şu an) | Open-Meteo Archive (gerçekleşmiş) | - |
| **Forecast** | - | Open-Meteo Forecast API (2-gün-önceden) |

**Önemli**: Train'de actual hava kullanmak look-ahead bias yaratır ama standart pratiktir. Inference'da forecast API kullanılacak. ADM de böyle yapıyor.

### 3.4 T+25:T+48 İçin Weather Forecast
- Open-Meteo Forecast API: `https://api.open-meteo.com/v1/forecast`
- 2-gün-önceden tahmin: sıcaklık, GHI, bulut, rüzgar
- Forecast dosyası `Output/GDZ_WEATHER_FC.parquet` olarak cache'lenecek

---

## 4. CHRONOS-2 ENTEGRASYONU (FAZ 1)

### 4.1 Model Yükleme
```python
from chronos import BaseChronosPipeline
import torch

pipeline = BaseChronosPipeline.from_pretrained(
    "amazon/chronos-2",
    device_map="cuda" if torch.cuda.is_available() else "cpu",
    torch_dtype=torch.bfloat16,
)
```

### 4.2 Kovaryat Paneli (ADM'den uyarlandı)

**PAST_ONLY** (sadece geçmişte bilinen):
- `y_Lag24h` — 24 saat önceki tüketim
- `Mean_Last_3_Days_Same_Hour` — son 3 gün aynı saat ortalaması

**FUTURE_KNOWN** (gelecekte de bilinen):
- `hour_of_day`, `day_of_week` — takvim
- `sin_hour`, `cos_hour` — cyclic
- `is_sunset_flag` — 15-20 saatleri
- `Temp_Avg` — sıcaklık (T+1:T+24 için actual, T+25:T+48 için forecast)
- `HDD_Stress`, `CDD_Stress` — ısıtma/soğutma stresi
- `GHI` — güneş ışınımı
- `days_until_next_holiday`, `days_since_last_holiday`
- `holiday_type`, `holiday_duration_remaining`
- `is_de_facto_bridge` — köprü günü
- `Is_Semester`, `Is_Summer_Break` — okul tatili
- `Is_Sahur`, `Is_Ramadan` — ramazan
- `weekday_after_bayram` — bayram sonrası
- `is_t2_position` — 48h blokta 25-48. saatler (T+2 flag)

### 4.3 Tahmin Stratejisi: Non-Recursive (ÖNERİLEN)

ADM'nin `CHRONOS_T2_LAG_STRATEGY = "non-recursive"` yaklaşımı:

```
Forecast Origin (T=0)
    │
    ├── Chronos Direct 48h → [T+1 ... T+48]
    │                         └── T+25:T+48 AYRI ÇIKAR
    │
    └── Tek forward pass, hata birikimi YOK
```

**Neden non-recursive?**
- T+1 tahminlerini T+2'ye girdi yapmak → hata birikiyor
- Direct 48h prediction → tek pass, temiz
- Chronos-2 zaten 48h'lik uzun horizon için eğitilmiş

### 4.4 Quantile Çıktısı
```python
quantiles, _ = pipeline.predict_quantiles(
    inputs=[context_array],
    prediction_length=48,
    quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
)
# quantiles shape: (1, 48, 9) → 48 saat × 9 quantile
# T+25:T+48 = quantiles[:, 24:48, :]
```

### 4.5 Context Length
- `CHRONOS_CONTEXT_LENGTH = 2048` (~85 gün)
- Son 2048 saatlik gerçek tüketim + kovaryatlar
- Daha uzun context → daha iyi mevsimsel pattern ama daha yavaş

---

## 5. GBDT MODELLERİ (FAZ 2)

### 5.1 İki-Horizon Dekompozisyonu

| Model | Horizon | Hedef | Feature Set |
|---|---|---|---|
| GBDT-T1 | T+1:T+24 | Saatler 1-24 | Lag24h + actual weather |
| **GBDT-T2** ★ | T+25:T+48 | Saatler 25-48 | Lag168h + forecast weather + **Chronos T+2 pred** |

### 5.2 T+2 (T+25:T+48) Feature Engineering — KRİTİK

**Problem**: T+25 için `Lag24h = actual[T+1]` → GELECEKTE, yok!

**Çözüm**: T+2 için farklı lag'lar kullan:

```
T+25 için:
  Lag168h = actual[T+25-168] = actual[T-143]  ✓ (143h önce, VAR)
  Lag192h = actual[T+25-192] = actual[T-167]  ✓ (1 hafta önce aynı saat)
  Lag336h = actual[T+25-336] = actual[T-311]  ✓ (2 hafta önce)
  Lag504h = actual[T+25-504] = actual[T-479]  ✓ (3 hafta önce)

T+48 için:
  Lag168h = actual[T-120]   ✓
  Lag336h = actual[T-288]   ✓
```

**T+2 Özel Feature'ları**:
1. `Lag168h` — aynı saat geçen hafta ★
2. `Lag336h` — aynı saat 2 hafta önce
3. `Lag504h` — aynı saat 3 hafta önce
4. `Mean_3_Weeks_Same_Hour` — (Lag168h + Lag336h + Lag504h) / 3
5. `Last_Workday_Lag_T2` — T+2 için iş günü lag'ı
6. `Chronos_T2_median` — Chronos'un T+25:T+48 median tahmini ★★
7. `Chronos_T2_q10`, `Chronos_T2_q90` — quantile spread (belirsizlik)
8. `Chronos_T2_q50_minus_Lag168h` — Chronos vs seasonal naive farkı
9. `Weather_FC_T2` — T+25:T+48 hava tahmini (Open-Meteo Forecast)
10. `Calendar_T2` — T+25:T+48 takvim feature'ları (tam biliniyor)
11. `HDD_FC_T2`, `CDD_FC_T2` — forecast sıcaklıktan HDD/CDD
12. `GHI_FC_T2` — forecast güneş ışınımı
13. `Is_T2_Position` — 48h blokta 25-48. saatler flag
14. `Holiday_Type_T2` — T+25:T+48 tatil tipi

### 5.3 GBDT Model Konfigürasyonu

```python
# T+2 modeli için önerilen
gbdt_config_t2 = {
    'xgboost': {
        'objective': 'reg:squarederror',
        'n_estimators': 800,
        'max_depth': 7,
        'learning_rate': 0.03,
        'subsample': 0.8,
        'colsample_bytree': 0.7,
        'min_child_weight': 5,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
    },
    'lightgbm': {
        'objective': 'regression',
        'n_estimators': 1000,
        'num_leaves': 63,
        'learning_rate': 0.03,
        'feature_fraction': 0.7,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'min_child_samples': 20,
    },
    'catboost': {
        'iterations': 1000,
        'depth': 7,
        'learning_rate': 0.03,
        'l2_leaf_reg': 3.0,
        'border_count': 128,
    },
}
```

### 5.4 Weekend Split (ADM'den)
- Hafta içi ve hafta sonu için AYRI modeller
- `ENABLE_WEEKEND_SPLIT_LGBM = True`
- `ENABLE_WEEKEND_SPLIT_XGB = True`
- Neden? Hafta sonu tüketim profili çok farklı (EDD'de %90.8 oranı gördük)

### 5.5 Early Stopping + Refit
- Validation set'te early stopping
- `ENABLE_GBDT_REFIT = True` → tüm train'de yeniden fit

---

## 6. ADAPTIVE STACKING (FAZ 3)

### 6.1 Rolling Ridge Stacking
```python
# Her forecast origin için:
# y_final[h] = w_chronos[h] * chronos_pred[h] + w_gbdt[h] * gbdt_pred[h]

# Ağırlıklar rolling window'da ridge regression ile öğrenilir
# Son N fold'daki performansa göre ağırlık güncellenir
```

### 6.2 Horizon-Spesifik Ağırlıklar
| Horizon | Chronos ağırlığı | GBDT ağırlığı | Gerekçe |
|---|---|---|---|
| T+1:T+6 | Yüksek | Düşük | Kısa lag'ler güçlü, GBDT avantajlı |
| T+7:T+24 | Orta | Orta | Dengeli |
| **T+25:T+48** ★ | Düşük | Yüksek | GBDT Lag168h + Chronos pred güçlü |

### 6.3 Saatlik Ağırlık Profili
- Her saat için ayrı stacking ağırlığı
- Peak saatlerde (10-14, 18-20) farklı ağırlık
- Gece saatlerinde (0-5) farklı

---

## 7. BIAS CORRECTION (FAZ 4)

### 7.1 Solar/PV Bias Correction
- GES (lisanssız güneş) öğlen saatlerinde tüketimi traşlıyor
- `Solar_Shaving_Proxy = GHI × (1 - cloud/100)`
- (month, hour) hücrelerinde bias lookup tablosu
- T+2 için: forecast GHI ile

### 7.2 Holiday Substitution
- Bayram günlerinde Lag24h/Lag168h kirlenmiş
- Holiday calendar ile bayram saatlerini tespit et
- Lag'leri en yakın normal iş günü ile değiştir
- `ENABLE_HOLIDAY_LAG_CLEAN = True`

### 7.3 Post-Holiday Recovery
- Bayram sonrası 1-3 gün tüketim farklı
- `POST_HOLIDAY_MULTIPLIERS_T2 = {1: 1.137, 2_3: 1.046}`
- Çarpan ile düzeltme

### 7.4 Weather Bias Correction (opsiyonel)
- Son 30 günün sıcaklık-tüketim ilişkisine bak
- Sıcaklık anomalisi varsa bias düzelt

---

## 8. DEĞERLENDİRME (FAZ 5)

### 8.1 Backtesting Framework
```
Her gün T=0'da:
  1. Context hazırla (son 2048h)
  2. Weather forecast çek (T+1:T+48)
  3. Chronos 48h tahmin üret
  4. GBDT T+1 ve T+2 tahmin üret
  5. Stacking + bias correction
  6. T+1:T+48 tahmini kaydet
  7. 48 saat sonra actuals ile karşılaştır

Test dönemi: 2025-01 → 2026-05 (~400 fold)
```

### 8.2 Metrik Hesaplama
```python
def evaluate(forecasts, actuals):
    # T+1:T+24
    mae_t1 = mean_absolute_error(actuals[:24], forecasts[:24])
    
    # T+25:T+48  ★FOKUS
    mae_t2 = mean_absolute_error(actuals[24:48], forecasts[24:48])
    
    # Quantile loss
    wql_t2 = weighted_quantile_loss(actuals[24:48], 
                                     quantiles[24:48, :], 
                                     q_levels=[0.1,0.5,0.9])
    
    # CRPS
    crps_t2 = crps_gaussian(actuals[24:48], forecasts[24:48], sigma[24:48])
    
    return {'MAE_T1': mae_t1, 'MAE_T2': mae_t2, 'wQL_T2': wql_t2}
```

### 8.3 Segment Analizi
- Saatlik MAE profili (0-23)
- Mevsimsel (Kış/İlkbahar/Yaz/Sonbahar)
- Haftaiçi/haftasonu
- Tatil vs normal gün
- Sıcaklık segmentleri (<5°C, 5-15, 15-25, >25°C)
- T+1 vs T+2 improvement ratio

### 8.4 A/B Test Matrisi
| Model | T+1 MAE | T+2 MAE | T+2 wQL | Hız |
|---|---|---|---|---|
| Persistence | yüksek | çok yüksek | - | anlık |
| Seasonal Naive | orta | yüksek | - | anlık |
| Chronos-only (no cov) | orta | orta | orta | ~3sn |
| Chronos+cov | iyi | iyi | iyi | ~5sn |
| GBDT-only | iyi | orta | - | ~1sn |
| Chronos+GBDT (stack) | **en iyi** | **en iyi** ★ | **en iyi** | ~6sn |

---

## 9. OPTİMİZASYON YOL HARİTASI (FAZ 6)

### 9.1 HPO (Hyperparameter Optimization)
- **SageMaker HPO** veya **Optuna** ile
- T+2 modeli için ayrı HPO (ana odak)
- Metric: T+25:T+48 MAE
- Search space: max_depth, n_estimators, learning_rate, subsample, colsample

### 9.2 Feature Selection
- SHAP value ile feature importance
- Ablation: her feature grubunu çıkar, MAE değişimini ölç
- T+2 için kritik feature'lar: Lag168h, Chronos_T2_pred, Calendar, Weather_FC

### 9.3 Conformal Calibration
- Chronos quantile'larını kalibre et
- Per-horizon conformal prediction
- ADM'nin `holiday_blend_alphas` yaklaşımı

### 9.4 Concept Drift Adaptation
- `MAX_TRAIN_SIZE = 22000` (~2.5 yıl) → eski veriyi at
- Rolling retrain: her hafta yeniden eğit
- EWMA bias correction: son N fold'un hatasından öğren

### 9.5 Opsiyonel: TurkForecast LoRA
- `Verm1ion/turkforecast-fm-chronos2-lora-v1` opsiyonel upgrade
- EPİAŞ verisiyle fine-tune edilmiş
- Energy domain GIFT-Eval: MASE 0.97 (base'den iyi)
- Deney: base vs LoRA, T+2 MAE kıyasla

---

## 10. UYGULAMA PLANI

### Faz 1: Chronos-2 Entegrasyonu (1-2 gün)
- [ ] `src/chronos_bridge.py` — GDZ için kovaryat panel hazırlığı
- [ ] `src/chronos_manager.py` — model yükleme + predict wrapper
- [ ] Context → 48h tahmin üretme
- [ ] T+1 ve T+2 ayrımı
- [ ] Baseline değerlendirme (Chronos-only)

### Faz 2: GBDT T+2 Modeli (2-3 gün)
- [ ] T+2 feature engineering (Lag168h, Chronos pred, weather FC)
- [ ] Weather forecast API entegrasyonu (`src/weather_fc_fetch.py`)
- [ ] XGBoost/LightGBM/CatBoost T+2 modelleri
- [ ] Time-series CV framework
- [ ] Weekend split
- [ ] A/B: GBDT-only vs Chronos-only

### Faz 3: Stacking (1-2 gün)
- [ ] Rolling ridge stacking implementation
- [ ] Horizon-spesifik ağırlıklar
- [ ] Saatlik ağırlık profili
- [ ] A/B: Ensemble vs tek model

### Faz 4: Bias Correction (1-2 gün)
- [ ] Solar/PV bias lookup (T+2 için forecast GHI)
- [ ] Holiday lag clean + substitution
- [ ] Post-holiday recovery multipliers
- [ ] A/B: her bias layer'ını aç/kapat

### Faz 5: Evaluation + HPO (2-3 gün)
- [ ] Full backtesting (2025-2026)
- [ ] Segment analizi raporu
- [ ] HPO (T+2 odaklı)
- [ ] Feature ablation
- [ ] Conformal kalibrasyon

### Faz 6: Production (opsiyonel)
- [ ] Günlük otomatik çalıştırma
- [ ] Forecast API (Flask/FastAPI)
- [ ] Dashboard (Streamlit/Grafana)
- [ ] Alert system (MAE > threshold)

---

## 11. TEKNİK NOTLAR

### 11.1 Chronos-2 Kovaryat Formatı
```python
# Context DataFrame (past)
context_df = pd.DataFrame({
    'unique_id': 'GDZ',
    'ds': past_timestamps,
    'y': past_load_values,
    # PAST_ONLY kovaryatlar
    'y_Lag24h': ...,
    'Mean_Last_3Days_Same_Hour': ...,
    # FUTURE_KNOWN kovaryatlar (past için actual)
    'hour_of_day': ...,
    'Temp_Avg': ...,
    ...
})

# Future DataFrame (T+1:T+48)
future_df = pd.DataFrame({
    'unique_id': 'GDZ',
    'ds': future_timestamps,
    # FUTURE_KNOWN kovaryatlar (future için forecast)
    'hour_of_day': ...,
    'Temp_Avg': weather_forecast_values,
    ...
})

# Tahmin
pred_df = pipeline.predict_df(
    context_df,
    future_df=future_df,  # kovaryatlı mod
    prediction_length=48,
    quantile_levels=[0.1, 0.5, 0.9],
    id_column='unique_id',
    timestamp_column='ds',
    target='y',
)
```

### 11.2 T+25:T+48 İçin Weather Forecast
```python
# Open-Meteo Forecast API
url = 'https://api.open-meteo.com/v1/forecast'
params = {
    'latitude': 38.4192, 'longitude': 27.1287,  # İzmir merkez
    'hourly': 'temperature_2m,apparent_temperature,...',
    'forecast_days': 3,  # bugün + 2 gün
    'timezone': 'Europe/Istanbul',
}
```

### 11.3 Olası Tuzaklar
1. **Look-ahead bias**: Train'de actual weather kullanıyoruz, inference'da forecast. Bu standart pratik ama T+2'de biraz optimist.
2. **Lag kirliliği**: Bayram günlerinde Lag24h/Lag168h bozuk → holiday clean şart.
3. **DST**: Türkiye 2016'dan beri DST yok, sorun değil.
4. **Concept drift**: 2024-2025'te tüketim artışı var (~%3-5) → rolling retrain şart.
5. **Solar penetration**: GES artışı 2024'ten itibaren hızlandı → Solar_Shaving_Proxy güncel tutulmalı.

---

## 12. SONUÇ BEKLENTİSİ

| Metrik | Baseline (Seasonal Naive) | Hedef (Full Ensemble) |
|---|---|---|
| T+1:T+24 MAE | ~250 MWh | **<150 MWh** |
| T+25:T+48 MAE ★ | ~350 MWh | **<200 MWh** |
| T+25:T+48 MAPE ★ | ~18% | **<10%** |
| T+25:T+48 wQL ★ | - | **<0.15** |

**Ana kazanım**: T+25:T+48'de GBDT + Chronos ensemble, sadece Chronos'a göre ~%15-25 MAE iyileştirmesi bekleniyor. GBDT'nin Lag168h + Calendar + Weather_FC kombinasyonu T+2'de çok güçlü.
