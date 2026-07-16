# DIAGNOSIS — ADM / XGB

> Otomatik üretildi: `campaign/diagnose.py --target ADM XGB` (2026-07-16T14:54:46.913282+00:00). LAB_PLAN.md §P4.

> **KAPSAM (L1)**: Bu rapor YALNIZCA **dev split** (~%60) üzerinde üretilmiştir — gate ve **locked hiçbir biçimde dahil edilmemiştir** (kod-seviyesi garanti: `diagnose.py::_dev_only_origins`, override edilemez). Aşağıdaki tüm sayılar (segment MAPE, bias, SHAP-dışı her şey) yalnızca dev origin'lerinden gelir.

## A) MAKİNE-ÜRETİMİ SAYISAL BULGULAR (agent DEĞİŞTİRMEZ)

Toplam gözlem: 1056 saat (2026-06-05 00:00:00 → 2026-06-27 23:00:00)

### Segment öncelik tablosu (priority = hacim × (segment_MAPE − global_MAPE))

| eksen | en-öncelikli segment | n | segment_MAPE | global_MAPE | priority | bias | sistematik? | 4-model ortak-yön? |
|---|---|---|---|---|---|---|---|---|
| hour_block | hour_block=evening | 220 | 7.477 | 5.659 | 399.92 | 22.17 | True | False |
| day_type_group | day_type_group=hafta_ici | 744 | 5.926 | 5.659 | 198.54 | -5.37 | False | True |
| day_of_week | day_of_week=1 | 144 | 7.738 | 5.659 | 299.34 | -52.63 | True | True |
| is_day_after_holiday | is_day_after_holiday=False | 1056 | 5.659 | 5.659 | 0.0 | -4.31 | False | True |
| hour_block_x_day_type | hour_block=evening, day_type_group=hafta_ici | 155 | 7.91 | 5.659 | 348.95 | 32.17 | True | False |

### Sürekli-değişken kontrolü (residual × hava)

- `wx_temp_fcst`: Pearson(APE, wx_temp_fcst) = 0.173; bucket MAPE: {'(13.620000000000001, 18.221]': 4.550805833370047, '(18.221, 20.629]': 4.894268816028633, '(20.629, 23.593]': 6.036518313494439, '(23.593, 27.136]': 6.570298036344365, '(27.136, 32.971]': 6.24936687540846}
- `wx_ghi_fcst`: Pearson(APE, wx_ghi_fcst) = 0.154; bucket MAPE: {'(-0.001, 6.467]': 4.8565357902098025, '(6.467, 387.721]': 6.011895906756294, '(387.721, 759.354]': 6.001791436846339, '(759.354, 986.004]': 6.575722155800028}

### Residual ACF (otokorelasyon — döngüsel/kararsız hata sinyali)

- lag_1: 0.764
- lag_24: 0.18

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

