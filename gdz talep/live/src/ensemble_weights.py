"""
ensemble_weights.py — T2 ensemble ağırlık kalibrasyonu (GDZ, 2026-07-07 turu)
====================================================================
Faz 4'ün eşit-ortalama (%25 her model) ensemble'ını değiştirir. 90-günlük
out-of-sample doğrulama (bkz. config_live_gdz.py:DEFAULT_ENSEMBLE_WEIGHTS
yorumu) ters-MAPE ağırlıklandırmanın eşit-ağırlığa göre küçük ama tutarlı
bir kazanç sağladığını, Chronos-ağırlıklı şemaların ise belirgin kötü
olduğunu gösterdi.

compute_ensemble_weights(): monitoring.duckdb'deki forecast_log_v +
actuals_log_v'yi (T2/yarın, son ROLLING_WEIGHT_LOOKBACK_DAYS gün) join edip
per-model MAPE'den ters-MAPE ağırlık hesaplar — leak-safe (sadece GEÇMİŞ
loglanmış tahminler + gerçekleşmiş actuals). Yeterli satır (>=
ROLLING_WEIGHT_MIN_ROWS) birikmeden DEFAULT_ENSEMBLE_WEIGHTS'e (statik,
2026-07-07 backtest'inden) düşer — canlı loglama 2026-07-07'de başladığı
için ilk ~14 gün fallback kullanılacak.
"""
from __future__ import annotations

import logging
import numpy as np
import pandas as pd

import config_live_gdz as C

log = logging.getLogger("gdz_live")

MODEL_PRED_COLS = {"LGBM": "y_pred_lgbm", "CAT": "y_pred_cat", "XGB": "y_pred_xgb", "CHRONOS": "y_pred_chronos"}


def _inverse_mape_weights(mape_by_model: dict) -> dict:
    inv = {m: 1.0 / v for m, v in mape_by_model.items() if v and np.isfinite(v) and v > 0}
    if not inv:
        return {}
    s = sum(inv.values())
    return {m: inv.get(m, 0.0) / s for m in mape_by_model}


def compute_ensemble_weights(available_models: list[str]) -> dict:
    """Returns {model_key: weight, ...} normalize edilmiş (sadece
    available_models üzerinde, örn. Chronos başarısızsa GBDT-only
    renormalize), + 'source': 'rolling'|'default'."""
    weights = None
    n_rows = 0
    try:
        import duckdb
        if C.MONITORING_DB.exists():
            con = duckdb.connect(str(C.MONITORING_DB), read_only=True)
            try:
                cutoff = pd.Timestamp.now() - pd.Timedelta(days=C.ROLLING_WEIGHT_LOOKBACK_DAYS)
                pred_cols = ", ".join(f"f.{c}" for c in MODEL_PRED_COLS.values())
                df = con.execute(
                    f"SELECT a.y_actual, {pred_cols} FROM forecast_log_v f "
                    f"JOIN actuals_log_v a ON f.edas_id = a.edas_id AND f.target_ts = a.target_ts "
                    f"WHERE f.horizon_day = 'T2_yarin' AND f.target_ts >= ? AND a.y_actual IS NOT NULL",
                    [cutoff],
                ).fetchdf()
            finally:
                con.close()
            n_rows = len(df)
            if n_rows >= C.ROLLING_WEIGHT_MIN_ROWS:
                mape_by_model = {}
                for m, col in MODEL_PRED_COLS.items():
                    d = df[[col, "y_actual"]].dropna()
                    if len(d) < C.ROLLING_WEIGHT_MIN_ROWS // 2:
                        continue
                    mape_by_model[m] = float(
                        np.mean(np.abs((d["y_actual"] - d[col]) / (d["y_actual"] + 1e-6))) * 100
                    )
                weights = _inverse_mape_weights(mape_by_model)
    except Exception as e:
        log.warning(f"[EnsembleWeights] rolling hesap başarısız, default'a düşülüyor: {e}")
        weights = None

    if weights:
        source = "rolling"
        print(f"     [Ensemble] Ağırlıklar ROLLING ({n_rows} satır, son {C.ROLLING_WEIGHT_LOOKBACK_DAYS} gün): "
              f"{ {k: round(v, 3) for k, v in weights.items()} }")
    else:
        weights = dict(C.DEFAULT_ENSEMBLE_WEIGHTS)
        source = "default"
        print(f"     [Ensemble] Ağırlıklar DEFAULT ({n_rows} satır, yetersiz — eşik {C.ROLLING_WEIGHT_MIN_ROWS}): "
              f"{weights}")

    available_set = set(available_models)
    filtered = {m: w for m, w in weights.items() if m in available_set}
    total = sum(filtered.values())
    if total <= 0:
        n = len(available_models)
        filtered = {m: 1.0 / n for m in available_models}
    else:
        filtered = {m: w / total for m, w in filtered.items()}

    return {"weights": filtered, "source": source, "n_rows": n_rows}
