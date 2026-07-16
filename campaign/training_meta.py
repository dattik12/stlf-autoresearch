# -*- coding: utf-8 -*-
"""
training_meta.py — STLF-LAB P2: loglama yukseltmesi.

LAB_PLAN.md SS-P2. Fold/run basina model basina training_meta.json (best_iteration,
train window, n_samples, sample-weight ozeti, feature list hash, fit suresi,
kutuphane surumleri) + Chronos icin TUM quantile ciktilarini parquet'e + fallback
bayragi.

Bu modul canli koda DOKUNMAZ — tenant pipeline dosyalarindaki entegrasyon noktalari
(bkz. adm live/pipeline/04_predict_48h.py, adm live/src/chronos_manager.py,
gdz talep/live/pipeline/04_predict_48h.py) SADECE bu moduldeki fonksiyonlari
cagiran, kucuk ve try/except ile korunan ekler icerir (LAB_PLAN.md SS-P2:
"_predict_recursive/train_and_predict_gbdt seviyesinde SARMALAYICI ile, canli
diff'i minimum"). Hicbir capture fonksiyonu HATA FIRLATMAZ — meta yazimi
basarisiz olursa tahmin/egitim akisi ETKILENMEZ (04_predict_48h.py'nin kendi
"_safe_frozen_meta" / sessiz-fallback felsefesiyle ayni prensip).
"""
from __future__ import annotations

import hashlib
import json
import time
import importlib.metadata as _im
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# yardimcilar
# ---------------------------------------------------------------------------

def _lib_versions(*names: str) -> dict:
    out = {}
    for n in names:
        try:
            out[n] = _im.version(n)
        except Exception:
            out[n] = None
    return out


def _feature_hash(cols) -> str:
    joined = "|".join(sorted(str(c) for c in cols))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def _weight_summary(weights) -> dict:
    try:
        w = np.asarray(weights, dtype=float)
        if w.size == 0:
            return {"n": 0}
        return {
            "n": int(w.size),
            "mean": float(w.mean()),
            "std": float(w.std()),
            "min": float(w.min()),
            "max": float(w.max()),
        }
    except Exception as e:
        return {"error": str(e)}


def _submodel_meta(m) -> dict:
    """sklearn-API GBDT model (xgb/lgbm/cat) -> best_iteration PROXY'si.

    NOT (yaklaşıklık): manager katmanlari (model_manager.py/lightgbm_manager.py/
    catboost_manager.py) erken-durdurma ile bulunan best_iteration'i TUM veriyle
    refit ETMEK icin kullaniyor (ENABLE_GBDT_REFIT) — refit sirasinda
    n_estimators/iterations parametresi DOGRUDAN best_iteration'a esitleniyor,
    early-stopping olmadan yeniden fit ediliyor. Bu yuzden refit SONRASI modelin
    kendi .best_iteration/.best_iteration_ ozniteligi bos donuyor; gercek
    best_iteration degeri get_params()'daki n_estimators/iterations'tan okunur.
    """
    try:
        params = m.get_params()
    except Exception:
        params = {}
    n_est = params.get("n_estimators", params.get("iterations"))
    return {
        "class": type(m).__name__,
        "library": type(m).__module__.split(".")[0],
        "n_estimators_effective_best_iteration_proxy": n_est,
    }


def _manager_model_meta(manager_model) -> dict:
    """ADM Hybrid*Model (model_wd_sat/model_we) ya da tek model."""
    if hasattr(manager_model, "model_wd_sat") and hasattr(manager_model, "model_we"):
        return {
            "hybrid_weekend_split": True,
            "weekday_sat_model": _submodel_meta(manager_model.model_wd_sat),
            "weekend_sun_model": _submodel_meta(manager_model.model_we),
        }
    return {"hybrid_weekend_split": False, "model": _submodel_meta(manager_model)}


def _write_json(out_dir: Path, model_name: str, meta: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    out_path = out_dir / f"{model_name}_{ts}.json"
    out_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return out_path


def _log_root_path(log_root_getter: Callable[[], Path]) -> Path:
    return Path(log_root_getter()) / "training_meta"


# ---------------------------------------------------------------------------
# ADM — _predict_recursive sarmalayicisi
# (pipeline/04_predict_48h.py: `_predict_recursive = wrap_predict_recursive_adm(...)`)
# ---------------------------------------------------------------------------

def wrap_predict_recursive_adm(fn: Callable, log_root_getter: Callable[[], Path],
                                raw_target_col: str, recency_weight_fn: Callable):
    """`_predict_recursive(model, feature_df, train_idx, steps, feature_cols)` sarmalar.
    Orijinal fonksiyonun govdesine DOKUNMAZ; cagriyi zamanlar, egitim BITTIKTEN
    SONRA `model.model`'i (artik egitilmis) inceleyip training_meta.json yazar."""

    _CLASS_NAME_TO_MODEL = {
        "ModelManager": "XGB",  # src/model_manager.py — kafa karıştırıcı ama gerçek sınıf adı bu (XGBoost için)
        "LightGBMManager": "LGBM",
        "CatBoostManager": "CAT",
    }

    def inner(model, feature_df, train_idx, steps, feature_cols, *a, **kw):
        model_name = _CLASS_NAME_TO_MODEL.get(type(model).__name__, type(model).__name__)
        t0 = time.perf_counter()
        result = fn(model, feature_df, train_idx, steps, feature_cols, *a, **kw)
        fit_seconds = round(time.perf_counter() - t0, 3)
        try:
            weights = recency_weight_fn(train_idx)
            meta = {
                "tenant": "ADM",
                "model_name": model_name,
                "n_samples": int(len(train_idx)),
                "train_window": {
                    "start": str(train_idx.min()) if len(train_idx) else None,
                    "end": str(train_idx.max()) if len(train_idx) else None,
                },
                "n_features": len(feature_cols),
                "feature_list_hash": _feature_hash(feature_cols),
                "n_recursive_steps": len(steps),
                "fit_seconds_incl_recursive_predict": fit_seconds,
                "sample_weight_summary": _weight_summary(weights),
                "library_versions": _lib_versions("xgboost", "lightgbm", "catboost", "scikit-learn"),
                "captured_at": datetime.now(timezone.utc).isoformat(),
                **_manager_model_meta(model.model),
            }
            _write_json(_log_root_path(log_root_getter), model_name, meta)
        except Exception as e:
            print(f"     [TrainingMeta] UYARI: meta yazilamadi ({model_name}): {e}")
        return result

    inner.__wrapped__ = fn
    inner.__name__ = getattr(fn, "__name__", "wrapped")
    return inner


# ---------------------------------------------------------------------------
# GDZ — train_and_predict_gbdt sarmalayicisi
# (pipeline/04_predict_48h.py: `train_and_predict_gbdt = wrap_train_and_predict_gbdt_gdz(...)`)
# ---------------------------------------------------------------------------

def wrap_train_and_predict_gbdt_gdz(fn: Callable, log_root_getter: Callable[[], Path],
                                     build_t1_dataset: Callable, build_t2_dataset: Callable,
                                     recency_weight_fn: Callable, params_by_model: dict):
    """`train_and_predict_gbdt(feature_df, train_mask, t1_idx, t2_idx)` sarmalar.
    GDZ mimarisinde egitim verisi (train1/train2) ve sample-weight (sw1/sw2)
    fonksiyon ICI yerel degisken — DISARIDAN erisilemiyor. Bu yuzden govdeye
    DOKUNMADAN, zaten import edilmis PURE fonksiyonlari (build_t1_dataset/
    build_t2_dataset/recency_sample_weight, feature_df'in DETERMINISTIK
    fonksiyonlari) sarmalayicidan TEKRAR cagirip AYNI degerleri yeniden turetir
    (ucuz — agir egitim degil, sadece feature/weight hesabi; orijinal fonksiyon
    zaten kendi icinde bir kez cagirdigi icin toplam ekstra maliyet kucuk).
    GDZ'de HPO/early-stopping YOK (B5) — best_iteration kavrami gecerli degil,
    params.json'daki sabit n_estimators/iterations aynen rapor edilir."""

    def inner(feature_df, train_mask, t1_idx, t2_idx, *a, **kw):
        t0 = time.perf_counter()
        result = fn(feature_df, train_mask, t1_idx, t2_idx, *a, **kw)
        fit_seconds = round(time.perf_counter() - t0, 3)
        try:
            X1, _y1 = build_t1_dataset(feature_df)
            X2, _y2 = build_t2_dataset(feature_df, include_weather=True)
            train1 = X1[train_mask].dropna()
            train2 = X2[train_mask].dropna()
            sw1 = recency_weight_fn(train1.index)
            sw2 = recency_weight_fn(train2.index)
            lib_versions = _lib_versions("xgboost", "lightgbm", "catboost", "scikit-learn")
            for model_name, params in params_by_model.items():
                meta = {
                    "tenant": "GDZ",
                    "model_name": model_name,
                    "hpo": "YOK (audit B5) — sabit parametre, early stopping yok",
                    "static_params": dict(params),
                    "n_estimators_effective_best_iteration_proxy": params.get("n_estimators", params.get("iterations")),
                    "n_samples_t1": int(len(train1)),
                    "n_samples_t2": int(len(train2)),
                    "train_window_t1": {"start": str(train1.index.min()) if len(train1) else None,
                                         "end": str(train1.index.max()) if len(train1) else None},
                    "train_window_t2": {"start": str(train2.index.min()) if len(train2) else None,
                                         "end": str(train2.index.max()) if len(train2) else None},
                    "n_features_t1": len(X1.columns),
                    "n_features_t2": len(X2.columns),
                    "feature_list_hash_t1": _feature_hash(X1.columns),
                    "feature_list_hash_t2": _feature_hash(X2.columns),
                    "fit_seconds_total_all_models_t1_and_t2": fit_seconds,
                    "sample_weight_summary_t1": _weight_summary(sw1),
                    "sample_weight_summary_t2": _weight_summary(sw2),
                    "library_versions": lib_versions,
                    "captured_at": datetime.now(timezone.utc).isoformat(),
                    "_caveat": "fit_seconds tum 3 model + T1/T2 icin TEK toplam olcum "
                               "(GDZ mimarisinde per-model/per-horizon ayri zamanlama "
                               "icin train_and_predict_gbdt govdesine ek hook gerekir)",
                }
                _write_json(_log_root_path(log_root_getter), model_name, meta)
        except Exception as e:
            print(f"     [TrainingMeta] UYARI: GDZ GBDT meta yazilamadi: {e}")
        return result

    inner.__wrapped__ = fn
    inner.__name__ = getattr(fn, "__name__", "wrapped")
    return inner


# ---------------------------------------------------------------------------
# Chronos — TUM quantile ciktilarini parquet'e + fallback bayragi
# ---------------------------------------------------------------------------

def log_chronos_quantiles(log_root_getter: Callable[[], Path], tenant: str, stage: str,
                           quantile_levels: list, values: np.ndarray,
                           index=None, fallback_active: bool = False,
                           fallback_reason: str | None = None) -> None:
    """`values`: (n_rows, n_quantiles) numpy array — median'a indirgenmeden ONCE
    cagrilmali (bkz. entegrasyon noktalari). Parquet + kucuk bir fallback-flag
    JSON sidecar'i yazar. HATA FIRLATMAZ (caller try/except ile sarmali cagirir)."""
    out_dir = Path(log_root_getter()) / "chronos_quantiles"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")

    values = np.asarray(values, dtype=np.float64)
    cols = [str(q) for q in quantile_levels] if quantile_levels else [f"q{i}" for i in range(values.shape[1])]
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    df = pd.DataFrame(values[:, :len(cols)], columns=cols)
    if index is not None and len(index) == len(df):
        df.insert(0, "ds", pd.DatetimeIndex(index))

    base = f"{tenant}_{stage}_{ts}"
    df.to_parquet(out_dir / f"{base}.parquet", index=False)

    sidecar = {
        "tenant": tenant,
        "stage": stage,
        "quantile_levels": quantile_levels,
        "n_rows": int(values.shape[0]),
        "n_quantiles": int(values.shape[1]),
        "fallback_active": bool(fallback_active),
        "fallback_reason": fallback_reason,
        "captured_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / f"{base}.json").write_text(
        json.dumps(sidecar, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
