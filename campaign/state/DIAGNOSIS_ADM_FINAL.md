# DIAGNOSIS — ADM / FINAL

> Otomatik üretildi: `campaign/diagnose.py --target ADM FINAL` (2026-07-16T09:20:00.745702+00:00). LAB_PLAN.md §P4.

## A) MAKİNE-ÜRETİMİ SAYISAL BULGULAR (agent DEĞİŞTİRMEZ)

Toplam gözlem: 1776 saat (2026-06-05 00:00:00 → 2026-07-12 23:00:00)

### Segment öncelik tablosu (priority = hacim × (segment_MAPE − global_MAPE))

| eksen | en-öncelikli segment | n | segment_MAPE | global_MAPE | priority | bias | sistematik? | 4-model ortak-yön? |
|---|---|---|---|---|---|---|---|---|
| hour_block | hour_block=evening | 370 | 4.332 | 3.775 | 205.89 | -16.36 | True | True |
| day_type_group | day_type_group=pazar | 264 | 4.429 | 3.775 | 172.59 | 6.65 | False | False |
| day_of_week | day_of_week=0 | 240 | 5.661 | 3.775 | 452.66 | -16.1 | True | True |
| is_day_after_holiday | is_day_after_holiday=False | 1776 | 3.775 | 3.775 | 0.0 | -3.96 | True | True |
| hour_block_x_day_type | hour_block=evening, day_type_group=hafta_ici | 255 | 4.164 | 3.775 | 99.26 | -16.8 | True | False |

### Sürekli-değişken kontrolü (residual × hava)

- `wx_temp_fcst`: Pearson(APE, wx_temp_fcst) = -0.029; bucket MAPE: {'(13.620000000000001, 19.357]': 3.715887197312325, '(19.357, 21.464]': 3.6588924058443744, '(21.464, 24.307]': 4.075415899580852, '(24.307, 28.014]': 3.9142813116218824, '(28.014, 32.971]': 3.5095747876643757}
- `wx_ghi_fcst`: Pearson(APE, wx_ghi_fcst) = 0.066; bucket MAPE: {'(-0.001, 1.429]': 3.4852285807166856, '(1.429, 299.163]': 3.850454623171004, '(299.163, 765.238]': 4.057456629996164, '(765.238, 991.271]': 3.997919687641934}

### Residual ACF (otokorelasyon — döngüsel/kararsız hata sinyali)

- lag_1: 0.721
- lag_24: 0.319

### Segment-conditional SHAP

ATLANDI: --no-shap

### Hipotez kategorisi eşleme notu (mekanik, agent'ın YORUM'unun yerini TUTMAZ)

priority yuksek + systematic_bias=True -> feature_pm/loss_objective adayi; common_bias_direction=True (4 model ayni yone sapiyor) -> ortak eksik sinyal, feature_pm adayi; common_bias_direction=False -> ensemble/meta_model adayi; residual ACF yuksek -> data_quality/target_transform adayi (donemsel/otokorele hata, tek-seferlik feature yetmez).

---

## B) AGENT YORUMU (elle doldurulur — SAYISAL İDDİA İÇEREMEZ)

> Buraya yazılan cümleler yukarıdaki (A) bölümündeki sayılara REFERANS verebilir ama YENİ bir sayı ÜRETEMEZ (L9). Domain-akıl-yürütme soruları (L16): model pik-sıcaklık saatlerini mi kaçırıyor? bu segment sistematik mi rastgele mi sapıyor? 4 model aynı yöne mi sapıyor (ortak eksik sinyal) yoksa dağılıyor mu (ensemble sorunu)? modelin GÖREBİLECEĞİ bir feature var mı, yoksa bilgi eksik mi?

_(doldurulmadı)_

## ARAŞTIRMA GEREKİR (sayısal kanıtsız açık sorular — ayrı bölüm, L16)

_(doldurulmadı)_

