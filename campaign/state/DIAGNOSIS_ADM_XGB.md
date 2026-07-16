# DIAGNOSIS — ADM / XGB

> Otomatik üretildi: `campaign/diagnose.py --target ADM XGB` (2026-07-16T09:21:50.186045+00:00). LAB_PLAN.md §P4.

## A) MAKİNE-ÜRETİMİ SAYISAL BULGULAR (agent DEĞİŞTİRMEZ)

Toplam gözlem: 1776 saat (2026-06-05 00:00:00 → 2026-07-12 23:00:00)

### Segment öncelik tablosu (priority = hacim × (segment_MAPE − global_MAPE))

| eksen | en-öncelikli segment | n | segment_MAPE | global_MAPE | priority | bias | sistematik? | 4-model ortak-yön? |
|---|---|---|---|---|---|---|---|---|
| hour_block | hour_block=evening | 370 | 5.582 | 4.574 | 373.11 | -1.53 | False | True |
| day_type_group | day_type_group=hafta_ici | 1224 | 4.624 | 4.574 | 61.54 | -8.12 | True | True |
| day_of_week | day_of_week=1 | 240 | 5.762 | 4.574 | 285.08 | -34.39 | True | True |
| is_day_after_holiday | is_day_after_holiday=False | 1776 | 4.574 | 4.574 | 0.0 | -8.56 | True | True |
| hour_block_x_day_type | hour_block=evening, day_type_group=hafta_ici | 255 | 5.909 | 4.574 | 340.46 | 4.18 | False | False |

### Sürekli-değişken kontrolü (residual × hava)

- `wx_temp_fcst`: Pearson(APE, wx_temp_fcst) = 0.009; bucket MAPE: {'(13.620000000000001, 19.357]': 4.267676113390988, '(19.357, 21.464]': 4.370186217450477, '(21.464, 24.307]': 4.753300185747279, '(24.307, 28.014]': 5.137987341462853, '(28.014, 32.971]': 4.340700242105774}
- `wx_ghi_fcst`: Pearson(APE, wx_ghi_fcst) = 0.083; bucket MAPE: {'(-0.001, 1.429]': 4.053647955691075, '(1.429, 299.163]': 4.936761225866714, '(299.163, 765.238]': 4.866983695885004, '(765.238, 991.271]': 4.9605492206066115}

### Residual ACF (otokorelasyon — döngüsel/kararsız hata sinyali)

- lag_1: 0.756
- lag_24: 0.203

### Segment-conditional SHAP

n_sample=400 — MEVCUT model durumu (tek fit) — tarihsel per-fold SHAP degil

| feature | mean|SHAP| |
|---|---|
| Last_Workday_Lag | 78.485 |
| Mean_Last_3_Days_Same_Hour | 36.418 |
| lag_24_chain_clean | 25.954 |
| lag_24_clean | 22.980 |
| lag_168_clean | 13.477 |
| post_holiday_recovery_lag_24 | 12.203 |
| Haftanın_Günü | 10.027 |
| ADM_Dağıtılan_Enerji_(MWh)_Lag168h | 9.857 |
| post_holiday_recovery_lag_168 | 9.313 |
| ADM_Dağıtılan_Enerji_(MWh)_Lag336h | 9.278 |
| lag_336_clean | 8.890 |
| AYDIN_BozdoganMadran_app_temp_actual | 8.212 |
| Saat | 8.168 |
| lag_24_t2_proxy | 7.438 |
| MUGLA_SandrasHighAlt_app_temp_actual | 5.737 |

### Hipotez kategorisi eşleme notu (mekanik, agent'ın YORUM'unun yerini TUTMAZ)

priority yuksek + systematic_bias=True -> feature_pm/loss_objective adayi; common_bias_direction=True (4 model ayni yone sapiyor) -> ortak eksik sinyal, feature_pm adayi; common_bias_direction=False -> ensemble/meta_model adayi; residual ACF yuksek -> data_quality/target_transform adayi (donemsel/otokorele hata, tek-seferlik feature yetmez).

---

## B) AGENT YORUMU (elle doldurulur — SAYISAL İDDİA İÇEREMEZ)

> Buraya yazılan cümleler yukarıdaki (A) bölümündeki sayılara REFERANS verebilir ama YENİ bir sayı ÜRETEMEZ (L9). Domain-akıl-yürütme soruları (L16): model pik-sıcaklık saatlerini mi kaçırıyor? bu segment sistematik mi rastgele mi sapıyor? 4 model aynı yöne mi sapıyor (ortak eksik sinyal) yoksa dağılıyor mu (ensemble sorunu)? modelin GÖREBİLECEĞİ bir feature var mı, yoksa bilgi eksik mi?

_(doldurulmadı)_

## ARAŞTIRMA GEREKİR (sayısal kanıtsız açık sorular — ayrı bölüm, L16)

_(doldurulmadı)_

