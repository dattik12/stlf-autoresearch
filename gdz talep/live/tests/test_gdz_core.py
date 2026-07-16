"""
test_gdz_core.py — GDZ pipeline koruma testleri
====================================================
Bias correction, recency weighting, config integrity.
Calistirmak icin: pytest tests/ -v
"""
from __future__ import annotations
import sys, math, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT.parent / "src"))
from config_live_gdz import (
    ENSEMBLE_BIAS_CORRECTION_T1_MWH,
    ENSEMBLE_BIAS_CORRECTION_T2_MWH,
    ENSEMBLE_BIAS_WEEKEND_SCALE_T1,
    ENSEMBLE_BIAS_WEEKEND_SCALE_T2,
    ENSEMBLE_BIAS_SUNDAY_SCALE_T1,
    ENSEMBLE_BIAS_SUNDAY_SCALE_T2,
    ENABLE_RECENCY_WEIGHTING,
    RECENCY_HALFLIFE_DAYS,
    DEFAULT_ENSEMBLE_WEIGHTS,
)
from recency_weight import recency_sample_weight


# ── Helper: load pipeline modules ──────────────────────────────────────────

PIPELINE_DIR = ROOT.parent / "pipeline"


def _load_step(name: str):
    path = PIPELINE_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── 1. Bias correction day_type computation ───────────────────────────────

def _compute_gdz_day_type(datetime_series):
    """05_postprocess.py'deki mantigin aynisi — test icin kopya."""
    dt = pd.DatetimeIndex(datetime_series)
    dow = dt.dayofweek
    types = np.full(len(dt), "hafta_ici", dtype=object)
    types[dow == 5] = "cumartesi"
    types[dow == 6] = "pazar"
    return types


def test_day_type_weekday():
    types = _compute_gdz_day_type(pd.Series(pd.date_range("2026-07-06", periods=5, freq="h")))
    assert "hafta_ici" in types
    assert "cumartesi" not in types[:5]
    assert "pazar" not in types[:5]


def test_day_type_saturday():
    dt = pd.Timestamp("2026-07-11")  # 2026-07-11 = Saturday
    types = _compute_gdz_day_type(pd.Series([dt]))
    assert types[0] == "cumartesi"


def test_day_type_sunday():
    dt = pd.Timestamp("2026-07-12")  # Sunday
    types = _compute_gdz_day_type(pd.Series([dt]))
    assert types[0] == "pazar"


# ── 2. GDZ bias values ────────────────────────────────────────────────────

def _apply_gdz_bias(is_t2: list, day_types: list):
    """GDZ post-process bias correction — config'deki degerlerle."""
    bias_arr = np.where(is_t2, ENSEMBLE_BIAS_CORRECTION_T2_MWH, ENSEMBLE_BIAS_CORRECTION_T1_MWH)
    is_sunday = np.array([dt == "pazar" for dt in day_types])
    is_weekend = np.array([dt in ("cumartesi", "pazar") for dt in day_types])
    scale_t1 = np.where(is_sunday, ENSEMBLE_BIAS_SUNDAY_SCALE_T1,
                        np.where(is_weekend, ENSEMBLE_BIAS_WEEKEND_SCALE_T1, 1.0))
    scale_t2 = np.where(is_sunday, ENSEMBLE_BIAS_SUNDAY_SCALE_T2,
                        np.where(is_weekend, ENSEMBLE_BIAS_WEEKEND_SCALE_T2, 1.0))
    bias_scale = np.where(is_t2, scale_t2, scale_t1)
    return bias_arr * bias_scale


def test_gdz_bias_weekday_t1():
    bias = _apply_gdz_bias([False], ["hafta_ici"])
    assert math.isclose(bias[0], ENSEMBLE_BIAS_CORRECTION_T1_MWH, abs_tol=0.01)


def test_gdz_bias_weekday_t2():
    bias = _apply_gdz_bias([True], ["hafta_ici"])
    assert math.isclose(bias[0], ENSEMBLE_BIAS_CORRECTION_T2_MWH, abs_tol=0.01)


def test_gdz_bias_saturday_t1():
    bias = _apply_gdz_bias([False], ["cumartesi"])
    expected = ENSEMBLE_BIAS_CORRECTION_T1_MWH * ENSEMBLE_BIAS_WEEKEND_SCALE_T1
    assert math.isclose(bias[0], expected, abs_tol=0.01)


def test_gdz_bias_saturday_t2():
    bias = _apply_gdz_bias([True], ["cumartesi"])
    expected = ENSEMBLE_BIAS_CORRECTION_T2_MWH * ENSEMBLE_BIAS_WEEKEND_SCALE_T2
    assert math.isclose(bias[0], expected, abs_tol=0.01)


def test_gdz_bias_sunday_t1():
    bias = _apply_gdz_bias([False], ["pazar"])
    expected = ENSEMBLE_BIAS_CORRECTION_T1_MWH * ENSEMBLE_BIAS_SUNDAY_SCALE_T1
    assert math.isclose(bias[0], expected, abs_tol=0.01)


def test_gdz_bias_sunday_t2():
    bias = _apply_gdz_bias([True], ["pazar"])
    expected = ENSEMBLE_BIAS_CORRECTION_T2_MWH * ENSEMBLE_BIAS_SUNDAY_SCALE_T2
    assert math.isclose(bias[0], expected, abs_tol=0.01)


# ── 3. GDZ recency weighting ──────────────────────────────────────────────

def test_gdz_recency_shape():
    dates = pd.date_range("2025-07-01", periods=100, freq="h")
    sw = recency_sample_weight(dates)
    assert sw is not None
    assert len(sw) == 100
    assert sw[0] < sw[-1], f"Eski ornek dusuk agirlik: {sw[0]} < {sw[-1]}"
    assert sw[-1] == 1.0, f"En yeni weight=1: {sw[-1]}"
    assert all(sw >= 0) and all(sw <= 1)


# ── 4. GDZ config integrity ──────────────────────────────────────────────

def test_gdz_default_weights_sum():
    total = sum(DEFAULT_ENSEMBLE_WEIGHTS.values())
    assert math.isclose(total, 1.0, abs_tol=0.01)


def test_gdz_config_bias_non_negative():
    assert ENSEMBLE_BIAS_CORRECTION_T1_MWH >= 0
    assert ENSEMBLE_BIAS_CORRECTION_T2_MWH >= 0
    assert 0 <= ENSEMBLE_BIAS_WEEKEND_SCALE_T1 <= 1
    assert 0 <= ENSEMBLE_BIAS_WEEKEND_SCALE_T2 <= 1
    assert 0 <= ENSEMBLE_BIAS_SUNDAY_SCALE_T1 <= 1
    assert 0 <= ENSEMBLE_BIAS_SUNDAY_SCALE_T2 <= 1
    assert ENABLE_RECENCY_WEIGHTING
    assert RECENCY_HALFLIFE_DAYS == 60


# ── 5. GDZ post-process run smoke test ────────────────────────────────────

def test_gdz_postprocess_imports():
    """05_postprocess modulu import edilebilmeli."""
    mod = _load_step("05_postprocess")
    assert hasattr(mod, "run")
    assert hasattr(mod, "_compute_gdz_day_type")


def test_gdz_postprocess_day_type_from_pipeline():
    """05_postprocess icindeki _compute_gdz_day_type dogru calismali."""
    mod = _load_step("05_postprocess")
    dt = pd.Series(pd.date_range("2026-07-11", periods=48, freq="h"))
    types = mod._compute_gdz_day_type(dt)
    assert len(types) == 48
    # 07-11 = Cumartesi, 07-12 = Pazar
    assert types[0] == "cumartesi"
    assert types[24] == "pazar"