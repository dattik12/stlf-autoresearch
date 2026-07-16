"""
04_predict_48h.py — 48 Saatlik Ham Tahmin (GDZ, Full Ensemble)
====================================================================
GDZ_LIVE_PORTING_PLAN.md Faz 4. GDZ'nin KENDİ araştırma motorunu (gbdt_features,
chronos_bridge/chronos_manager) canlı "tüm-geçmişte-eğit → 48h tahmin" desenine
bağlar (ADM'nin DataManager/model_manager'ı DEĞİL — Mimari B). GDZ'nin kendi
backtest script'lerinin (gbdt_backtest.py, catboost_backtest.py) zaten kullandığı
"test penceresinden ÖNCE bir kez eğit, tüm origin'i batch tahmin et" deseni —
canlıda TEK origin (dünün sonu) için birebir uygulanabiliyor, ekstra uyarlama
gerekmedi.

Ufuk terminolojisi (GDZ araştırma T1/T2 ≠ ADM T+1/T+2 isimlendirmesi):
  origin = son actual saat (dün 23:00). GDZ T1 (h=1..24) = BUGÜN (recursive ara
  adım, müşteriye TESLİM EDİLMEZ — henüz gerçekleşmemiş ama Lag24h zinciri için
  gerekli). GDZ T2 (h=25..48) = YARIN = ADM'nin "T+2" karşılığı, müşteri teslim günü.

3'lü GBDT (LGBM+CatBoost+XGB, T1/T2 ayrı) + Chronos (recursive T1→T2,
GDZChronosPipeline.predict_48h_recursive) + basit ortalama ensemble
(GDZ'nin kendi stacking.py'sinin "fallback_mode=avg" — validated production
default — ile aynı felsefe; Rolling Ridge OOF birikince Faz 6'da devreye girer).
Bayram saatlerinde ensemble → sadece-GBDT routing (stacking.py'nin validated
"holiday_route_to_gbdt" bulgusu: T2 MAPE 2.477→2.409, bayram segMAPE 9.18→7.52).

Giriş:  live/data/feature_matrix.parquet
Çıkış:  live/data/raw_predictions.parquet  (YARIN'ın 24 saati + log için BUGÜN)
"""

import sys
import logging
import numpy as np
import pandas as pd
from pathlib import Path

log = logging.getLogger("gdz_live")

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT.parent / "src"))

from config_live_gdz import (
    DATA_DIR, MODELS_DIR, GDZ_CHRONOS_LORA_DIR,
    MODEL_LGBM_PATH, MODEL_CAT_PATH, MODEL_XGB_PATH,
    LOG_ROOT, SKIP_CHRONOS,
)

# STLF-LAB P2 (loglama yükseltmesi, LAB_PLAN.md §P2) — canlı repoya YOK, sadece
# lab kopyasında. campaign/ paketini import edebilmek için LAB kökünü path'e ekle.
sys.path.insert(0, str(ROOT.parent.parent))
from config import RAW_TARGET_COL, CHRONOS_CONTEXT_LENGTH, CHRONOS_USE_COVARIATES
from gbdt_features import build_t1_dataset, build_t2_dataset, apply_recursive_substitution
from gbdt_backtest import LGB_PARAMS
from catboost_backtest import CAT_PARAMS
from weather_fetch import _aggregate_weather_by_province
# ensemble_weights live/src'dedir, gdz/src/'de yok — direkt import
sys.path.insert(0, str(ROOT / "src"))
from ensemble_weights import compute_ensemble_weights
from recency_weight import recency_sample_weight

FEATURE_MATRIX_PATH = DATA_DIR / "feature_matrix.parquet"
RAW_PREDICTIONS_PATH = DATA_DIR / "raw_predictions.parquet"

# XGB: GDZ araştırma tarafında ayrı bir backtest script'i YOK (LGBM+CatBoost
# vardı, XGB bu turda yeni ekleniyor — karşılaştırma dokümanının #1 önerisi).
# LGB_PARAMS/CAT_PARAMS ile benzer karmaşıklıkta (n_estimators~1000, lr=0.03,
# depth~6, subsample/colsample ile GBDT ile aynı regularization felsefesi).
XGB_PARAMS = dict(
    objective="reg:squarederror",
    n_estimators=1000,
    max_depth=6,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.7,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    verbosity=0,
)

# Chronos: zero-shot (adapter_path=None). GDZ'nin kendi eğitilmiş LoRA'sı
# (Output/Model/gdz_chronos_lora) VAR ama chronos_manager.py'nin kendi notu:
# "izole pilot ile doğrulanmadan production'a alınmamalı" — bu yüzden Faz 4
# minimal kapsamında KULLANILMIYOR (bkz. GDZ_LIVE_PORTING_PLAN.md).
CHRONOS_ADAPTER_PATH = None


def _add_gdz_root_path():
    p = str(ROOT.parent)
    if p not in sys.path:
        sys.path.insert(0, p)


def _fit_predict_gbdt(model, X_train, y_train, X_predict, sample_weight=None) -> pd.Series:
    fit_kw = dict(sample_weight=sample_weight) if sample_weight is not None else {}
    model.fit(X_train, y_train, **fit_kw)
    return pd.Series(model.predict(X_predict), index=X_predict.index)


_MODEL_SAVE_PATH = {"LGBM": MODEL_LGBM_PATH, "CAT": MODEL_CAT_PATH, "XGB": MODEL_XGB_PATH}


def _save_gbdt_model(name: str, model) -> None:
    """T2 (yarın, müşteri-teslim) fit'ini diske yaz — run_context.archive_models
    (Faz 6.1) bu dosyaları o run'ın arşivine kopyalar. T1 (bugün, sadece recursive
    ara adım) persist edilmez.

    LGBM için `booster_.save_model(path)` DEĞİL — LightGBM'in C-seviyesi fopen'ı
    OneDrive'ın Unicode/boşluklu yol adında ("İletişim sitesi", "çağatay" vb.)
    "not available for writes" ile patlıyor (canlıda gözlemlendi). ADM'nin
    src/lightgbm_manager.py'sindeki aynı çözüm: model_to_string() + Python'ın
    kendi open()'ı (utf-8). CatBoost/XGBoost'un Python-seviyesi save_model'i
    bu sorunu yaşamıyor (ADM'de üretimde doğrulanmış)."""
    path = _MODEL_SAVE_PATH[name]
    path.parent.mkdir(parents=True, exist_ok=True)
    if name == "LGBM":
        with open(path, "w", encoding="utf-8") as f:
            f.write(model.booster_.model_to_string())
    else:
        model.save_model(str(path))


def train_and_predict_gbdt(feature_df: pd.DataFrame, train_mask: np.ndarray,
                            t1_idx: pd.DatetimeIndex, t2_idx: pd.DatetimeIndex) -> dict:
    """3'lü GBDT (LGBM+CatBoost+XGB), her biri T1 (bugün) + T2 (yarın, recursive
    substitution sonrası) tahmini üretir. Returns {"LGBM_T1_Pred": Series, ...}."""
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    from xgboost import XGBRegressor

    X1, y1 = build_t1_dataset(feature_df)
    X2, y2 = build_t2_dataset(feature_df, include_weather=True)

    train1 = X1[train_mask].dropna()
    y1_train = y1.loc[train1.index]
    train2 = X2[train_mask].dropna()
    y2_train = y2.loc[train2.index]

    print(f"     [GBDT] T1 eğitim: {train1.shape}  |  T2 eğitim: {train2.shape}")

    sw1 = recency_sample_weight(train1.index)
    sw2 = recency_sample_weight(train2.index)

    models = {
        "LGBM": lgb.LGBMRegressor(**LGB_PARAMS),
        "CAT":  CatBoostRegressor(**CAT_PARAMS),
        "XGB":  XGBRegressor(**XGB_PARAMS),
    }

    preds = {}
    t1_preds_for_proxy = []
    for name, model in models.items():
        print(f"     [{name}] T1 fit+predict...")
        t1_pred = _fit_predict_gbdt(model, train1, y1_train, X1.loc[t1_idx], sample_weight=sw1)
        preds[f"{name}_T1_Pred"] = t1_pred
        t1_preds_for_proxy.append(t1_pred)

    t1_proxy = pd.concat(t1_preds_for_proxy, axis=1).mean(axis=1)

    X2_predict_recursive = apply_recursive_substitution(X2.loc[t2_idx], feature_df, t1_proxy)
    for name, model in models.items():
        print(f"     [{name}] T2 fit+predict (recursive substitution uygulandı)...")
        t2_pred = _fit_predict_gbdt(model, train2, y2_train, X2_predict_recursive, sample_weight=sw2)
        preds[f"{name}_T2_Pred"] = t2_pred
        _save_gbdt_model(name, model)

    return preds, t1_proxy


# STLF-LAB P2: training_meta.json sarmalayıcısı (LAB_PLAN.md §P2) — orijinal
# fonksiyonun gövdesine dokunmaz, sadece isim yeniden bağlanır.
try:
    from campaign.training_meta import wrap_train_and_predict_gbdt_gdz
    train_and_predict_gbdt = wrap_train_and_predict_gbdt_gdz(
        train_and_predict_gbdt, lambda: LOG_ROOT,
        build_t1_dataset, build_t2_dataset, recency_sample_weight,
        {"LGBM": LGB_PARAMS, "CAT": CAT_PARAMS, "XGB": XGB_PARAMS},
    )
except Exception as _e:
    print(f"[TrainingMeta] UYARI: P2 sarmalayıcı devreye alınamadı, ham fonksiyon kullanılıyor: {_e}")


def predict_chronos(feature_df: pd.DataFrame, origin_pos: int) -> tuple:
    """GDZ'nin GDZChronosPipeline'ı (zero-shot) — canlı feature_matrix'i panel
    olarak inject eder (statik PARQUET_CACHE okumaz), origin_pos'tan itibaren
    recursive T1→T2 (predict_48h_recursive, GDZ'nin kendi ADM'den uyarlanmış
    recursive mantığı) çağırır.

    Returns: (t1_median: pd.Series, t2_median: pd.Series) — index=t1_idx/t2_idx.
    """
    _add_gdz_root_path()
    from chronos_bridge import prepare_panel_for_chronos
    from chronos_manager import GDZChronosPipeline

    panel = prepare_panel_for_chronos(feature_df, target_col=RAW_TARGET_COL)

    pipe = GDZChronosPipeline(
        adapter_path=CHRONOS_ADAPTER_PATH,
        context_length=CHRONOS_CONTEXT_LENGTH,
        use_covariates=CHRONOS_USE_COVARIATES,
    )
    pipe._panel = panel   # canlı panel inject — _build_panel() (statik dosya) tetiklenmesin

    quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    pred_48h = pipe.predict_48h_recursive(origin_idx=origin_pos, quantile_levels=quantile_levels)

    # STLF-LAB P2 (LAB_PLAN.md §P2): medyana indirgemeden ÖNCE TÜM quantile
    # çıktılarını logla — canlı davranışı DEĞİŞTİRMEZ (best-effort, hata yutulur).
    try:
        from campaign.training_meta import log_chronos_quantiles
        _idx = panel.index[origin_pos: origin_pos + 48]
        log_chronos_quantiles(
            lambda: LOG_ROOT, tenant="GDZ", stage="predict_48h_recursive",
            quantile_levels=quantile_levels, values=pred_48h,
            index=_idx if len(_idx) == pred_48h.shape[0] else None,
            fallback_active=(0.5 not in quantile_levels),
        )
    except Exception as _e:
        print(f"[Chronos] UYARI: quantile log yazılamadı (tahmin etkilenmez): {_e}")

    t1_pred, t2_pred = pipe.split_horizons(pred_48h)
    t1_median = pipe.get_median(t1_pred, quantile_levels)
    t2_median = pipe.get_median(t2_pred, quantile_levels)

    t1_idx = panel.index[origin_pos: origin_pos + 24]
    t2_idx = panel.index[origin_pos + 24: origin_pos + 48]
    return pd.Series(t1_median, index=t1_idx), pd.Series(t2_median, index=t2_idx)


def run() -> dict:
    """Adım 04 — 48h tahmin (GDZ T1=bugün/ara adım, T2=yarın/teslim)."""
    print("\n[04] GDZ 48h tahmin üretiliyor (3-GBDT + Chronos)...")

    feature_df = pd.read_parquet(FEATURE_MATRIX_PATH)
    train_mask = feature_df[RAW_TARGET_COL].notna().to_numpy()
    origin_pos = int(train_mask.sum())

    t1_idx = feature_df.index[origin_pos: origin_pos + 24]
    t2_idx = feature_df.index[origin_pos + 24: origin_pos + 48]
    if len(t1_idx) < 24 or len(t2_idx) < 24:
        raise ValueError(f"Beklenen en az 48h tahmin penceresi, mevcut: T1={len(t1_idx)}h T2={len(t2_idx)}h")

    print(f"     Origin: {feature_df.index[origin_pos - 1]}  |  T1(bugün): {t1_idx[0]}→{t1_idx[-1]}  |  T2(yarın): {t2_idx[0]}→{t2_idx[-1]}")

    gbdt_preds, t1_proxy_gbdt = train_and_predict_gbdt(feature_df, train_mask, t1_idx, t2_idx)

    chronos_ok = True
    if SKIP_CHRONOS:
        # STLF-LAB P6 (§B-L5) — GBDT tek-model kampanyası bu fold'u koşturuyor,
        # Chronos hedef model DEĞİL. VAR OLAN "Chronos çöktü" fallback yoluna
        # (chronos_ok=False, GBDT-only ensemble) kasıtlı olarak düşülür — canlıda
        # SKIP_CHRONOS her zaman False, bu dal orada asla tetiklenmez.
        print("     [Chronos] SKIP_CHRONOS=True (kampanya modu) — atlandı")
        chronos_ok = False
    else:
        try:
            chronos_t1, chronos_t2 = predict_chronos(feature_df, origin_pos)
            gbdt_preds["CHRONOS_T1_Pred"] = chronos_t1
            gbdt_preds["CHRONOS_T2_Pred"] = chronos_t2
            print("     [Chronos] tamamlandı")
        except Exception as e:
            import traceback; traceback.print_exc()
            log.warning(f"[04] CHRONOS_FAILED — GBDT-only ensemble devrede: {e}")
            print(f"     [Chronos] Uyarı: {e} — atlandı, ensemble GBDT-only'ye düşüyor")
            chronos_ok = False

    # ── T2 ensemble (TESLİM) — ters-MAPE ağırlıklı ortalama (2026-07-07
    # kalibrasyon turu, bkz. config_live_gdz.py:DEFAULT_ENSEMBLE_WEIGHTS ve
    # src/ensemble_weights.py — eşit-ortalamayı out-of-sample MAPE'de
    # ölçülebilir şekilde geçiyor). Rolling Ridge, OOF birikince Faz 6'da.
    t2_cols = [c for c in gbdt_preds if c.endswith("_T2_Pred")]
    t2_df = pd.DataFrame({c: gbdt_preds[c] for c in t2_cols}, index=t2_idx)
    model_keys = [c.replace("_T2_Pred", "") for c in t2_cols]

    weight_info = compute_ensemble_weights(model_keys)
    weights = weight_info["weights"]
    ensemble_t2 = sum(t2_df[f"{m}_T2_Pred"] * w for m, w in weights.items())
    print(f"     [Ensemble] T2 ağırlıklar ({weight_info['source']}): "
          f"{ {k: round(v, 3) for k, v in weights.items()} }")

    # Bayram routing (GDZ stacking.py validated bulgu): bayram saatlerinde
    # sadece-GBDT ağırlıklı ortalaması (Chronos hariç) kullan.
    gbdt_t2_cols = [c for c in t2_cols if not c.startswith("CHRONOS")]
    gbdt_model_keys = [m for m in model_keys if m != "CHRONOS"]
    gbdt_weight_info = compute_ensemble_weights(gbdt_model_keys)
    gbdt_weights = gbdt_weight_info["weights"]
    gbdt_only_t2 = sum(t2_df[f"{m}_T2_Pred"] * w for m, w in gbdt_weights.items())
    if "is_religional_holiday" in feature_df.columns:
        holiday_mask = feature_df.loc[t2_idx, "is_religional_holiday"].fillna(0).to_numpy() == 1
        if holiday_mask.any():
            ensemble_t2 = ensemble_t2.copy()
            ensemble_t2.iloc[np.where(holiday_mask)[0]] = gbdt_only_t2.iloc[np.where(holiday_mask)[0]].to_numpy()
            print(f"     [Bayram routing] {int(holiday_mask.sum())} T2 saati sadece-GBDT'ye yönlendirildi")

    t1_cols = [c for c in gbdt_preds if c.endswith("_T1_Pred")]
    t1_df = pd.DataFrame({c: gbdt_preds[c] for c in t1_cols}, index=t1_idx)
    ensemble_t1 = t1_df.mean(axis=1)

    result_df = pd.concat([t1_df, t2_df], axis=0)
    result_df["Ensemble_Pred"] = pd.concat([ensemble_t1, ensemble_t2])
    result_df["horizon_day"] = ["T+1"] * 24 + ["T+2"] * 24
    result_df["Datetime"] = result_df.index
    result_df = result_df.reset_index(drop=True)

    RAW_PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_parquet(RAW_PREDICTIONS_PATH, index=False)

    print(f"     T2(yarın) ensemble ortalama: {ensemble_t2.mean():.1f} MWh  |  kayıt: {RAW_PREDICTIONS_PATH.name}")

    return {
        "status": "ok",
        "n_predict": len(result_df),
        "chronos_ok": chronos_ok,
        "t2_ensemble_mean": round(float(ensemble_t2.mean()), 2),
    }


if __name__ == "__main__":
    result = run()
    print(result)
