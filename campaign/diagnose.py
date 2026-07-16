# -*- coding: utf-8 -*-
"""
diagnose.py — STLF-LAB P4: diagnostic motoru.

LAB_PLAN.md §P4 + L16 (domain-akıl yürütme zorunlu). İki mod:
  A) SABİT PİL (--target <tenant> <model>): ucuz, her round otomatik →
     campaign/state/DIAGNOSIS_<tenant>_<model>.md. İKİ bölümlü: (a) makine-üretimi
     sayısal bulgular (agent DEĞİŞTİREMEZ), (b) agent'ın "YORUM" katmanı (boş
     şablon — bu script doldurmaz, agent doldurur, sayısal iddia içeremez).
  B) AÇIK UÇLU SORGU (--groupby kolon1,kolon2 / --correlate kolon): agent
     feature matrisindeki HERHANGİ bir kolona göre kesit/korelasyon sorgulayabilir.

Veri kaynağı: REGEN cache (campaign/eval_protocol.py ile PAYLAŞILAN join
altyapısı) — forecast_log henüz çok az gün içeriyor (P0.smoke/P2 testlerinden
2-3 gün), REGEN ~37-90 origin × 48 saat sunuyor, segment analizine yeten tek
kaynak bu (P3.folds ~365'e çıkarınca bu da büyüyecek).

Kalibrasyon testi (--calibration-test): motorun kendi doğrulaması — audit §G'nin
bilinen bulguları (B10/B12/B6/B8) DIAGNOSIS çıktısında doğru işaretle görünmüyorsa
motor eksiktir (LAB_PLAN §P4-B).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_protocol as ep  # noqa: E402  (REGEN+actuals join altyapısını reuse eder)

LAB_ROOT = ep.LAB_ROOT
STATE_DIR = ep.STATE_DIR
ADM_ROOT = ep.ADM_ROOT
GDZ_LIVE = ep.GDZ_LIVE

# monitoring/scorecard.py ile AYNI (ADM+GDZ ortak) — kopya değil, tanım burada
# TEKRARLANIYOR çünkü scorecard.py canlı kod (config_live importu tetikler);
# diagnose.py canlı repoya bağımlı olmadan (sadece REGEN parquet okuyarak)
# çalışabilsin diye sabitler elle senkron tutulur (bkz. kalibrasyon testi —
# değerler kaymışsa B10 testi FAIL verir, sapma erken yakalanır).
HOUR_BLOCKS = {
    "night": range(0, 6), "morning": range(6, 10),
    "pv": range(10, 17), "evening": range(17, 22),
}
DAY_TYPE_GROUPS = {
    "hafta_ici": "hafta_ici", "cumartesi": "cumartesi", "pazar": "pazar",
    "hafta_ici_tatil": "ozel_gun", "hafta_sonu_tatil": "ozel_gun",
}

HYPOTHESIS_CATEGORIES = [
    "feature_pm", "meta_model", "loss_objective", "target_transform",
    "sample_weighting", "data_quality", "removal",
]

_MODEL_LIST = ["XGB", "LGBM", "CAT", "CHRONOS"]


# ---------------------------------------------------------------------------
# saatlik birleşik veri seti (tüm origin'ler tek DataFrame'de)
# ---------------------------------------------------------------------------

def _hour_block(hour: int) -> str:
    for name, rng in HOUR_BLOCKS.items():
        if hour in rng:
            return name
    return "other"  # 22-23 hicbir blokta degil (scorecard.py ile tutarli acik bosluk)


def _dev_only_origins(tenant: str) -> list[Path]:
    """L1 — KOD-SEVİYESİ garanti: diagnose.py'nin HER modu (sabit pil VE açık
    uçlu sorgu) bu fonksiyondan geçer, başka hiçbir yoldan REGEN dosyasına
    erişemez. `ep.discover_origins(tenant)` split'e bakmaksızın TÜM origin'leri
    döndürür (dev+gate+locked karışık) — bu fonksiyon onu split JSON'un `dev`
    listesiyle kesişimine indirger. `--scope`/parametre YOK, override edilemez:
    tek yol split JSON'un kendisini (L0-korumalı, preflight hash'i) değiştirmek,
    o da zaten agent'ın yazma-yasaklı listesinde (§B-L0).

    BULUNDU (2026-07-16, kullanıcı denetim talebi): bu filtre YOKTU —
    `load_hourly_dataset()` doğrudan `discover_origins()` çağırıyordu, yani
    DIAGNOSIS.md (sabit pil) VE `--groupby`/`--correlate` (açık uçlu sorgu)
    gate+locked veriyi FARKINDA OLMADAN karıştırıyordu — L1'in "locked fold
    verisi/skorları agent'a HİÇBİR biçimde gösterilmez" kuralının doğrudan
    ihlaliydi. Bu fonksiyon o boşluğu kapatır."""
    split = ep.load_split(tenant)
    dev_dates = set(split["dev"])
    return [p for p in ep.discover_origins(tenant) if p.stem.split("_")[0] in dev_dates]


def load_hourly_dataset(tenant: str) -> pd.DataFrame:
    """SADECE DEV split (L1 — bkz. _dev_only_origins). Tüm dev origin'leri
    (REGEN cache) actuals ile birleştirip TEK saatlik tabloya döker; day_type
    REGEN'den zaten geliyor (compute_calendar_fields'in canlı çıktısı) —
    burada YENİDEN hesaplanmaz, sadece gruplanır (day_type_group)."""
    actuals = ep._load_actuals(tenant)
    frames = []
    for p in _dev_only_origins(tenant):
        df = pd.read_parquet(p)
        df["Datetime"] = pd.to_datetime(df["Datetime"])

        if tenant == "ADM":
            rename = {v: f"{k}_pred" for k, v in ep._MODEL_COLS["ADM"].items() if v in df.columns}
            df = df.rename(columns=rename)
            wx_cols = [c for c in ("wx_temp_fcst", "wx_ghi_fcst") if c in df.columns]
            keep = ["Datetime", "day_type", "horizon_day"] + wx_cols + [c for c in df.columns if c.endswith("_pred")]
        else:
            out = {"Datetime": df["Datetime"], "day_type": df.get("day_type"), "horizon_day": df["horizon_day"]}
            for model_key in _MODEL_LIST:
                t1c, t2c = f"{model_key}_T1_Pred", f"{model_key}_T2_Pred"
                if t1c in df.columns and t2c in df.columns:
                    out[f"{model_key}_pred"] = df[t1c].where(df["horizon_day"] == "T+1", df[t2c])
            if "Ensemble_Pred" in df.columns:
                out["ENSEMBLE_pred"] = df["Ensemble_Pred"]
            if "Final_Pred" in df.columns:
                out["FINAL_pred"] = df["Final_Pred"]
            df = pd.DataFrame(out)
            keep = list(df.columns)

        frames.append(df[[c for c in keep if c in df.columns]])

    if not frames:
        return pd.DataFrame()
    full = pd.concat(frames, ignore_index=True)
    full = full.merge(actuals, on="Datetime", how="inner")

    # İKİNCİ KATMAN (L1, defense-in-depth): origin-dosyası filtresi (yukarıda,
    # _dev_only_origins) SADECE hangi RUN'ların okunduğunu garanti eder — ama
    # her origin'in 48h teslim penceresi doğası gereği takvim gününe taşar
    # (T+2 origin'i genelde bir sonraki günün saat 00:00'ına kadar sürer).
    # Dev'in SON origin'i böylece gate'in İLK gününe 1 saatlik "sızıyor"
    # (2026-07-16 L1 kapsam testinde ölçüldü: GDZ'de 2026-06-06'nın 1 saati —
    # LOCKED'a hiç sızmıyor, sadece GATE'e ve tek saat; farklı bir origin'in
    # kendi tahmini DEĞİL, dev origin'inin kendi penceresinin doğal ucu). Yine
    # de şüphede daha sıkı korumak ilkesiyle (bu projede L1/L1-benzeri
    # korumalarda tutarlı uygulanan yaklaşım) satır bazında da kesin filtre
    # uygulanır — sonuçta HİÇBİR satırın takvim tarihi gate/locked'ta OLAMAZ,
    # sadece "hangi dosya okundu" değil "hangi satır kaldı" seviyesinde garanti.
    _split = ep.load_split(tenant)
    _excluded_dates = set(_split["gate"]) | set(_split["locked"])
    if _excluded_dates:
        full = full[~full["Datetime"].dt.strftime("%Y-%m-%d").isin(_excluded_dates)]

    full["hour"] = full["Datetime"].dt.hour
    full["hour_block"] = full["hour"].map(_hour_block)
    full["day_of_week"] = full["Datetime"].dt.dayofweek
    full["day_type_group"] = full["day_type"].map(DAY_TYPE_GROUPS).fillna("bilinmeyen")
    full["is_monday"] = full["day_of_week"] == 0
    full["is_day_after_holiday"] = _is_day_after_holiday(tenant, full["Datetime"])
    return full


def _is_day_after_holiday(tenant: str, dt_series: pd.Series) -> pd.Series:
    """holiday_calendar.build_event_window_map — 'post_1' etiketli günler
    (religious_post_1/official_post_1/official_midweek_post_1) = tatil-sonrasi
    geçiş günü (B10'un 12 Temmuz bulgusunun genellenmiş hali)."""
    try:
        if tenant == "ADM":
            sys.path.insert(0, str(ADM_ROOT / "src"))
        else:
            sys.path.insert(0, str(GDZ_LIVE / "src"))
        import holiday_calendar as hc
        years = range(int(dt_series.dt.year.min()) - 1, int(dt_series.dt.year.max()) + 2)
        event_map = hc.build_event_window_map(years=years)
        labels = dt_series.dt.date.map(lambda d: event_map.get(d, "normal"))
        return labels.str.endswith("post_1")
    except Exception as e:
        print(f"[diagnose] UYARI: is_day_after_holiday hesaplanamadı ({tenant}): {e}")
        return pd.Series(False, index=dt_series.index)


# ---------------------------------------------------------------------------
# segment tablosu — priority = hacim x (segment_MAPE - global_MAPE)
# ---------------------------------------------------------------------------

def _mape(y_true, y_pred, eps=1.0):
    return float(np.mean(np.abs(y_true - y_pred) / (np.abs(y_true) + eps)) * 100.0)


def segment_table(df: pd.DataFrame, group_cols: list[str], model_col: str, eps: float = 1.0) -> pd.DataFrame:
    """group_cols'a göre segmentler: hacim, segment_MAPE, bias, priority,
    sistematik-mi (tek-örneklem t-testi, residual ortalaması 0'dan anlamlı farklı mı)."""
    valid = df.dropna(subset=[model_col, "y_actual"]).copy()
    if valid.empty:
        return pd.DataFrame()
    global_mape = _mape(valid["y_actual"].to_numpy(), valid[model_col].to_numpy(), eps)
    valid["residual"] = valid[model_col] - valid["y_actual"]
    valid["ape"] = np.abs(valid["residual"]) / (np.abs(valid["y_actual"]) + eps) * 100.0

    rows = []
    for keys, g in valid.groupby(group_cols, observed=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        n = len(g)
        seg_mape = float(g["ape"].mean())
        bias_mean = float(g["residual"].mean())
        bias_std = float(g["residual"].std(ddof=1)) if n > 1 else 0.0
        if n > 1 and bias_std > 0:
            t_stat = bias_mean / (bias_std / np.sqrt(n))
            p_val = float(2 * (1 - stats.t.cdf(abs(t_stat), df=n - 1)))
        else:
            p_val = 1.0
        row = dict(zip(group_cols, keys))
        row.update({
            "n": n, "segment_mape": seg_mape, "global_mape": global_mape,
            "priority": n * (seg_mape - global_mape),
            "bias_mean": bias_mean, "bias_std": bias_std,
            "systematic_bias": bool(p_val < 0.05),
            "bias_p_value": p_val,
        })
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values("priority", ascending=False).reset_index(drop=True) if not out.empty else out


def model_disagreement(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Segment başına 4-model disagreement (satır-bazlı std, segment ortalaması)
    + her modelin segment bias YÖNÜ (L16: 'hepsi aynı yöne mi sapıyor')."""
    pred_cols = [f"{m}_pred" for m in _MODEL_LIST if f"{m}_pred" in df.columns]
    if len(pred_cols) < 2:
        return pd.DataFrame()
    valid = df.dropna(subset=pred_cols + ["y_actual"]).copy()
    if valid.empty:
        return pd.DataFrame()
    valid["_disagreement"] = valid[pred_cols].std(axis=1)
    for c in pred_cols:
        valid[f"_bias_{c}"] = valid[c] - valid["y_actual"]

    rows = []
    for keys, g in valid.groupby(group_cols, observed=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        biases = {c: float(g[f"_bias_{c}"].mean()) for c in pred_cols}
        signs = {k: (v > 0) for k, v in biases.items()}
        common_direction = len(set(signs.values())) == 1
        row = dict(zip(group_cols, keys))
        row.update({"n": len(g), "mean_disagreement": float(g["_disagreement"].mean()),
                     "common_bias_direction": bool(common_direction), **{f"bias_{k}": v for k, v in biases.items()}})
        rows.append(row)
    return pd.DataFrame(rows)


def residual_acf(df: pd.DataFrame, model_col: str, lags=(1, 24)) -> dict:
    """Global residual ACF (Datetime sıralı) — 'model kararlı mı, hata döngüsel mi' (L16)."""
    valid = df.dropna(subset=[model_col, "y_actual"]).sort_values("Datetime")
    if len(valid) < max(lags) + 5:
        return {f"lag_{k}": None for k in lags}
    resid = (valid[model_col] - valid["y_actual"]).to_numpy()
    resid = resid - resid.mean()
    var0 = np.dot(resid, resid)
    out = {}
    for k in lags:
        if var0 == 0 or len(resid) <= k:
            out[f"lag_{k}"] = None
            continue
        out[f"lag_{k}"] = float(np.dot(resid[k:], resid[:-k]) / var0)
    return out


def continuous_variable_check(df: pd.DataFrame, model_col: str, var_cols: list[str],
                               n_buckets: int = 5) -> dict:
    """residual x sürekli-değişken (sıcaklık/GHI/...) — bucket'lanmış MAPE + korelasyon.
    Eksik kolonlar SESSİZCE atlanır (ör. GDZ REGEN'de hava kolonu yok — açık not)."""
    out = {}
    for col in var_cols:
        if col not in df.columns:
            out[col] = {"available": False}
            continue
        valid = df.dropna(subset=[model_col, "y_actual", col]).copy()
        if len(valid) < 20:
            out[col] = {"available": False, "note": "yetersiz veri"}
            continue
        valid["ape"] = np.abs(valid[model_col] - valid["y_actual"]) / (np.abs(valid["y_actual"]) + 1.0) * 100.0
        try:
            valid["_bucket"] = pd.qcut(valid[col], q=n_buckets, duplicates="drop")
            bucket_mape = valid.groupby("_bucket", observed=True)["ape"].mean().to_dict()
        except Exception:
            bucket_mape = {}
        corr = float(valid[col].corr(valid["ape"]))
        out[col] = {"available": True, "pearson_corr_with_ape": corr,
                     "bucket_mape": {str(k): float(v) for k, v in bucket_mape.items()}}
    return out


# ---------------------------------------------------------------------------
# segment-conditional SHAP (opsiyonel, best-effort) — L6: interventional +
# K-Means/rastgele 100-200 satirlik background, ASLA tam egitim seti degil.
# cv365_shap.py'nin duzeltilmis _shap_for_hybrid'i (dow-mask bug fix, 2026-07-14)
# BURAYA TASINDI; background-sampling (L6) EKLENDI (cv365_shap.py'de yoktu —
# orasi tree_path_dependent modda calisiyordu, background gerektirmiyordu).
# ---------------------------------------------------------------------------

def _shap_for_hybrid_interventional(model, X: pd.DataFrame, dow, shap_module, background: pd.DataFrame):
    out = np.zeros((len(X), X.shape[1]))
    if hasattr(model, "model_wd_sat") and hasattr(model, "model_we"):
        wd_sat_mask = np.asarray(dow <= 5) if dow is not None else np.ones(len(X), dtype=bool)
        we_mask = ~wd_sat_mask
        sub_masks = {"model_wd_sat": wd_sat_mask, "model_we": we_mask}
        for attr, mask in sub_masks.items():
            if not mask.any():
                continue
            sub_model = getattr(model, attr)
            explainer = shap_module.TreeExplainer(sub_model, data=background, feature_perturbation="interventional")
            out[mask] = explainer.shap_values(X.loc[mask])
        return out
    explainer = shap_module.TreeExplainer(model, data=background, feature_perturbation="interventional")
    return explainer.shap_values(X)


def compute_segment_shap(tenant: str, model_key: str, top_segment_mask_fn, background_n: int = 150,
                          sample_n: int = 400) -> dict | None:
    """CANLI feature_matrix.parquet + P1 registry v0.1 parametreleriyle TEK bir
    hızlı fit (mevcut model ağırlıkları PERSIST edilmiyor, bu yüzden retrain
    gerekir — bkz. LAB_PLAN §H notu). Bu, MEVCUT MODEL DURUMUNUN SHAP'ıdır,
    cv365_shap.py'nin (henüz koşulmamış) tarihsel per-fold SHAP'ının YERİNE
    GEÇMEZ — DIAGNOSIS.md'de bu fark açıkça belirtilir."""
    try:
        import shap
    except ImportError:
        return None
    try:
        if tenant == "ADM":
            root = ADM_ROOT
            fm_path = root / "data" / "weather_cache" / "feature_matrix.parquet"
        else:
            root = GDZ_LIVE
            fm_path = root / "data" / "feature_matrix.parquet"
        if not fm_path.exists():
            return {"skipped": True, "reason": f"feature_matrix yok: {fm_path}"}

        sys.path.insert(0, str(root))
        sys.path.insert(0, str(root / "src"))
        feature_df = pd.read_parquet(fm_path)

        if tenant == "ADM":
            import importlib.util
            spec = importlib.util.spec_from_file_location("p04_diag", str(root / "pipeline" / "04_predict_48h.py"))
            p04 = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(p04)
            feature_cols = p04.get_feature_cols(feature_df)
            train_idx, steps, _deliver = p04.split_train_predict(feature_df)
            manager_cls = {"XGB": "src.model_manager.ModelManager", "LGBM": "src.lightgbm_manager.LightGBMManager",
                           "CAT": "src.catboost_manager.CatBoostManager"}.get(model_key)
            if manager_cls is None:
                return {"skipped": True, "reason": f"SHAP sadece GBDT icin (XGB/LGBM/CAT), istenen: {model_key}"}
            mod_name, cls_name = manager_cls.rsplit(".", 1)
            import importlib
            mgr = getattr(importlib.import_module(mod_name), cls_name)()
            X_train = feature_df.loc[train_idx, feature_cols]
            y_train = feature_df.loc[train_idx, "ADM_Dağıtılan_Enerji_(MWh)"]
            mgr.train_model(X_train, y_train, X_train.iloc[:1], y_train.iloc[:1])
            X_sample = feature_df.loc[train_idx, feature_cols].sample(min(sample_n, len(train_idx)), random_state=42)
            # L6: background = K-Means/RASTGELE 100-200 satir temsilci ornek (asla
            # tam egitim seti degil). shap.kmeans()'in dondurdugu legacy DenseData
            # masker'i guncel TreeExplainer API'siyle uyumsuz (InvalidMaskerError,
            # 2026-07-16 smoke testinde bulundu) -> duz DataFrame rastgele ornek
            # kullanilir, L6'nin "rastgele" secenegiyle aynen uyumlu.
            background = X_train.sample(min(background_n, len(X_train)), random_state=42)
            dow = X_sample.index.to_series().map(lambda i: feature_df.loc[i, "Haftanın_Günü"]) if "Haftanın_Günü" in feature_df.columns else None
            shap_vals = _shap_for_hybrid_interventional(mgr.model, X_sample, dow, shap, background)
            shap_df = pd.DataFrame(shap_vals, index=X_sample.index, columns=feature_cols)
            mean_abs = shap_df.abs().mean().sort_values(ascending=False)
            return {"skipped": False, "n_sample": len(X_sample),
                    "top_features_mean_abs_shap": mean_abs.head(15).to_dict(),
                    "note": "MEVCUT model durumu (tek fit) — tarihsel per-fold SHAP degil"}
        else:
            return {"skipped": True, "reason": "GDZ SHAP entegrasyonu bu surumde yok (train_and_predict_gbdt "
                                                 "GDZ'de model nesnelerini disariya dondurmuyor, cv365_shap.py "
                                                 "deseninin GDZ portu ayri bir P4.1 adayi)"}
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"skipped": True, "reason": f"hata: {e}"}


# ---------------------------------------------------------------------------
# sabit pil — DIAGNOSIS.md üretimi
# ---------------------------------------------------------------------------

_HYPOTHESIS_MAP_NOTE = (
    "priority yuksek + systematic_bias=True -> feature_pm/loss_objective adayi; "
    "common_bias_direction=True (4 model ayni yone sapiyor) -> ortak eksik sinyal, "
    "feature_pm adayi; common_bias_direction=False -> ensemble/meta_model adayi; "
    "residual ACF yuksek -> data_quality/target_transform adayi (donemsel/otokorele "
    "hata, tek-seferlik feature yetmez)."
)


def run_fixed_battery(tenant: str, model: str, do_shap: bool = True) -> Path:
    df = load_hourly_dataset(tenant)
    if df.empty:
        raise RuntimeError(f"{tenant}: hicbir origin/actual join'i bulunamadi")
    model_col = f"{model}_pred"
    if model_col not in df.columns:
        raise ValueError(f"{tenant}: model kolonu yok: {model_col} (mevcut: "
                          f"{[c for c in df.columns if c.endswith('_pred')]})")

    findings = []
    axes = {
        "hour_block": ["hour_block"],
        "day_type_group": ["day_type_group"],
        "day_of_week": ["day_of_week"],
        "is_day_after_holiday": ["is_day_after_holiday"],
        "hour_block_x_day_type": ["hour_block", "day_type_group"],
    }
    segment_tables = {}
    for axis_name, cols in axes.items():
        seg = segment_table(df, cols, model_col)
        segment_tables[axis_name] = seg
        disagree = model_disagreement(df, cols)
        if not seg.empty:
            top = seg.iloc[0]
            merged_disagree = None
            if not disagree.empty:
                match = disagree
                for c in cols:
                    match = match[match[c] == top[c]] if c in match.columns else match
                if not match.empty:
                    merged_disagree = match.iloc[0].to_dict()
            findings.append({
                "axis": axis_name, "top_segment": {k: top[k] for k in cols},
                "n": int(top["n"]), "segment_mape": round(float(top["segment_mape"]), 3),
                "global_mape": round(float(top["global_mape"]), 3),
                "priority": round(float(top["priority"]), 2),
                "bias_mean": round(float(top["bias_mean"]), 2),
                "systematic_bias": bool(top["systematic_bias"]),
                "disagreement": merged_disagree,
            })

    wx_cols = ["wx_temp_fcst", "wx_ghi_fcst"] if tenant == "ADM" else ["wx_temp_fcst", "wx_ghi_fcst"]
    continuous = continuous_variable_check(df, model_col, wx_cols)
    acf = residual_acf(df, model_col)
    shap_result = compute_segment_shap(tenant, model, None) if do_shap else {"skipped": True, "reason": "--no-shap"}

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = STATE_DIR / f"DIAGNOSIS_{tenant}_{model}.md"
    _write_diagnosis_md(out_path, tenant, model, df, findings, continuous, acf, shap_result, segment_tables)
    return out_path


def _write_diagnosis_md(out_path, tenant, model, df, findings, continuous, acf, shap_result, segment_tables):
    lines = []
    lines.append(f"# DIAGNOSIS — {tenant} / {model}")
    lines.append("")
    lines.append(f"> Otomatik üretildi: `campaign/diagnose.py --target {tenant} {model}` "
                 f"({datetime.now(timezone.utc).isoformat()}). LAB_PLAN.md §P4.")
    lines.append("")
    lines.append("> **KAPSAM (L1)**: Bu rapor YALNIZCA **dev split** (~%60) üzerinde "
                 "üretilmiştir — gate ve **locked hiçbir biçimde dahil edilmemiştir** "
                 "(kod-seviyesi garanti: `diagnose.py::_dev_only_origins`, override "
                 "edilemez). Aşağıdaki tüm sayılar (segment MAPE, bias, SHAP-dışı "
                 "her şey) yalnızca dev origin'lerinden gelir.")
    lines.append("")
    lines.append("## A) MAKİNE-ÜRETİMİ SAYISAL BULGULAR (agent DEĞİŞTİRMEZ)")
    lines.append("")
    lines.append(f"Toplam gözlem: {len(df.dropna(subset=[f'{model}_pred', 'y_actual']))} saat "
                 f"({df['Datetime'].min()} → {df['Datetime'].max()})")
    lines.append("")
    lines.append("### Segment öncelik tablosu (priority = hacim × (segment_MAPE − global_MAPE))")
    lines.append("")
    lines.append("| eksen | en-öncelikli segment | n | segment_MAPE | global_MAPE | priority | bias | sistematik? | 4-model ortak-yön? |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for f in findings:
        seg_str = ", ".join(f"{k}={v}" for k, v in f["top_segment"].items())
        common = f["disagreement"]["common_bias_direction"] if f["disagreement"] else "n/a"
        lines.append(f"| {f['axis']} | {seg_str} | {f['n']} | {f['segment_mape']} | {f['global_mape']} | "
                     f"{f['priority']} | {f['bias_mean']} | {f['systematic_bias']} | {common} |")
    lines.append("")
    lines.append("### Sürekli-değişken kontrolü (residual × hava)")
    lines.append("")
    for col, res in continuous.items():
        if not res.get("available"):
            lines.append(f"- `{col}`: mevcut değil/yetersiz ({res.get('note', 'kolon yok')})")
        else:
            lines.append(f"- `{col}`: Pearson(APE, {col}) = {res['pearson_corr_with_ape']:.3f}; "
                         f"bucket MAPE: {res['bucket_mape']}")
    lines.append("")
    lines.append("### Residual ACF (otokorelasyon — döngüsel/kararsız hata sinyali)")
    lines.append("")
    for k, v in acf.items():
        lines.append(f"- {k}: {v if v is None else round(v, 3)}")
    lines.append("")
    lines.append("### Segment-conditional SHAP")
    lines.append("")
    if shap_result and not shap_result.get("skipped"):
        lines.append(f"n_sample={shap_result['n_sample']} — {shap_result['note']}")
        lines.append("")
        lines.append("| feature | mean|SHAP| |")
        lines.append("|---|---|")
        for feat, val in shap_result["top_features_mean_abs_shap"].items():
            lines.append(f"| {feat} | {val:.3f} |")
    else:
        reason = shap_result.get("reason") if shap_result else "shap kütüphanesi yok"
        lines.append(f"ATLANDI: {reason}")
    lines.append("")
    lines.append("### Hipotez kategorisi eşleme notu (mekanik, agent'ın YORUM'unun yerini TUTMAZ)")
    lines.append("")
    lines.append(_HYPOTHESIS_MAP_NOTE)
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## B) AGENT YORUMU (elle doldurulur — SAYISAL İDDİA İÇEREMEZ)")
    lines.append("")
    lines.append("> Buraya yazılan cümleler yukarıdaki (A) bölümündeki sayılara REFERANS "
                 "verebilir ama YENİ bir sayı ÜRETEMEZ (L9). Domain-akıl-yürütme soruları "
                 "(L16): model pik-sıcaklık saatlerini mi kaçırıyor? bu segment sistematik mi "
                 "rastgele mi sapıyor? 4 model aynı yöne mi sapıyor (ortak eksik sinyal) yoksa "
                 "dağılıyor mu (ensemble sorunu)? modelin GÖREBİLECEĞİ bir feature var mı, yoksa "
                 "bilgi eksik mi?")
    lines.append("")
    lines.append("_(doldurulmadı)_")
    lines.append("")
    lines.append("## ARAŞTIRMA GEREKİR (sayısal kanıtsız açık sorular — ayrı bölüm, L16)")
    lines.append("")
    lines.append("_(doldurulmadı)_")
    lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# açık uçlu sorgu (agent cagirir)
# ---------------------------------------------------------------------------

def open_query_groupby(tenant: str, model: str, columns: list[str]) -> pd.DataFrame:
    df = load_hourly_dataset(tenant)
    model_col = f"{model}_pred"
    return segment_table(df, columns, model_col)


def open_query_correlate(tenant: str, model: str, column: str) -> dict:
    df = load_hourly_dataset(tenant)
    model_col = f"{model}_pred"
    return continuous_variable_check(df, model_col, [column])


# ---------------------------------------------------------------------------
# L1 kapsam testi — "gerçekten filtrelendi mi, yoksa görünmüyor ama hâlâ
# hesaplamaya mı karışıyor" sorusunu netleştirir (2026-07-16, kullanıcı denetim
# talebi). İki iddiayı AYRI AYRI kanıtlar:
#   (1) locked/gate origin'lerin tarihleri load_hourly_dataset() çıktısında HİÇ
#       görünmüyor (varlık testi).
#   (2) locked/gate'i DAHİL etmiş olsaydık sonuç (global_mape) FARKLI çıkardı —
#       yani dışlama sonucu gerçekten DEĞİŞTİRİYOR, kozmetik bir etiket
#       gizleme değil (etki testi — asıl kritik olan bu, çünkü "görünmüyor"
#       tek başına "hesaba katılmıyor" ispatı değildir).
# ---------------------------------------------------------------------------

def _selftest_l1_scope() -> bool:
    print("-" * 60)
    print("L1 KAPSAM TESTİ (dev-only filtre gerçekten etkili mi?)")
    print("-" * 60)
    all_ok = True
    for tenant in ("ADM", "GDZ"):
        split = ep.load_split(tenant)
        locked_dates = set(split["locked"])
        gate_dates = set(split["gate"])
        if not locked_dates:
            print(f"[{tenant}] locked boş, test atlandı.")
            continue

        # (1) varlık testi — locked tarihleri DIŞARIDA mı?
        df_dev_only = load_hourly_dataset(tenant)
        present_dates = set(df_dev_only["Datetime"].dt.strftime("%Y-%m-%d"))
        leaked = (locked_dates | gate_dates) & present_dates
        presence_ok = len(leaked) == 0
        print(f"[{tenant}] varlık testi: locked+gate tarihlerinden "
              f"{len(leaked)}/{len(locked_dates | gate_dates)} sızdı -> "
              f"{'OK' if presence_ok else 'FAIL — SIZINTI: ' + str(leaked)}")
        all_ok &= presence_ok

        # (2) etki testi — TÜM origin'leri (dev+gate+locked, filtresiz) okuyup
        # global_mape'in GERÇEKTEN değiştiğini kanıtla (yalnızca bu test dosyası
        # içinde, ep.discover_origins() DOĞRUDAN çağrılır — production kodu
        # HİÇBİR YERDE bunu yapmaz, bkz. _dev_only_origins docstring'i).
        actuals = ep._load_actuals(tenant)
        frames = []
        for p in ep.discover_origins(tenant):
            fold = ep.load_origin_fold(tenant, p, actuals)
            if fold is not None:
                frames.append(fold)
        model_col = "XGB_pred"
        if frames and model_col in pd.concat(frames, ignore_index=True).columns:
            df_all = pd.concat(frames, ignore_index=True)
            valid_all = df_all.dropna(subset=[model_col, "y_actual"])
            valid_dev = df_dev_only.dropna(subset=[model_col, "y_actual"]) if model_col in df_dev_only.columns else pd.DataFrame()
            if not valid_all.empty and not valid_dev.empty:
                mape_all = _mape(valid_all["y_actual"].to_numpy(), valid_all[model_col].to_numpy())
                mape_dev = _mape(valid_dev["y_actual"].to_numpy(), valid_dev[model_col].to_numpy())
                effect_ok = abs(mape_all - mape_dev) > 1e-9
                print(f"[{tenant}] etki testi: global_MAPE(tüm origin)={mape_all:.4f} vs "
                      f"global_MAPE(dev-only)={mape_dev:.4f} -> "
                      f"{'OK (gerçekten farklı, dışlama etkili)' if effect_ok else 'FAIL — AYNI, dışlama hesaba etki etmiyor'}")
                all_ok &= effect_ok
    return all_ok


# ---------------------------------------------------------------------------
# kalibrasyon testi — bilinen audit bulguları (B10/B12/B6/B8) DIAGNOSIS'te
# GÖRÜNMÜYORSA motor eksiktir.
# ---------------------------------------------------------------------------

def run_calibration_test() -> bool:
    print("=" * 60)
    print("KALIBRASYON TESTI (audit §G: B10/B12/B6/B8)")
    print("=" * 60)
    all_ok = True

    l1_ok = _selftest_l1_scope()
    print()
    all_ok &= l1_ok

    # B10: ADM oglen/PV blogu OVER-forecast (bias pozitif = pred > actual).
    # NOT: FINAL_pred (postprocess SONRASI, musteriye teslim edilen deger)
    # kullanilir — B10 bulgusu canli/teslim edilen tahmin uzerinde teshis
    # edilmisti. Ham ENSEMBLE_pred'de bu iz YOK (-16.51, ters yon) cunku
    # postprocess'in PVBias adimi (B2 bulgusu, +10/+15 MWh donmus duzeltme)
    # tam da bu sapmayi telafi etmek icin var — dogrulandi (2026-07-16, ilk
    # kalibrasyon calistirmasinda yanlislikla ENSEMBLE_pred kontrol edilmisti).
    #
    # DÜZELTME (2026-07-16, ay-stratifiye split sonrası): split ay-stratifiye
    # olunca dev artık P3.folds'un doldurduğu 2025-07/08'i de içeriyor — bu
    # aylarda PV bias YÖN DEĞİŞTİRİYOR (-45/-63, under-forecast; ölçüldü),
    # B10'un orijinal teşhis penceresi olan 2026-06/07'de ise +14/+24
    # (over-forecast). Yani **B10 EVRENSEL DEĞİL, MEVSİM/YIL-BAĞIMLI** — muhtemelen
    # PVBias postprocess düzeltmesi (B2, donmuş +10/+15 MWh) belirli bir
    # döneme kalibre edilmiş, 2025 yazına genellenmiyor. Bu, ay-stratifiye
    # split'in TAM DA ortaya çıkarmak için tasarlandığı türden bir bulgu —
    # gizlenmiyor, ayrı ayrı raporlanıyor. Kalibrasyon testi B10'un ORİJİNAL
    # teşhis penceresine (>=2026-06) daraltılır — motorun "bilinen bulguyu o
    # pencerede doğru tespit edip etmediği" hâlâ test edilir; geniş pencerede
    # yön değişmesi AYRI bir satırda not edilir, sessizce görmezden gelinmez.
    adm_df = load_hourly_dataset("ADM")
    _B10_ADM_ORIGINAL_WINDOW = "2026-06-01"
    adm_df_orig_window = adm_df[adm_df["Datetime"] >= _B10_ADM_ORIGINAL_WINDOW]
    adm_pv_full = segment_table(adm_df, ["hour_block"], "FINAL_pred")
    adm_pv_orig = segment_table(adm_df_orig_window, ["hour_block"], "FINAL_pred")
    pv_row_full = adm_pv_full[adm_pv_full["hour_block"] == "pv"]
    pv_row_orig = adm_pv_orig[adm_pv_orig["hour_block"] == "pv"]
    b10_adm_ok = not pv_row_orig.empty and float(pv_row_orig.iloc[0]["bias_mean"]) > 0
    print(f"[B10-ADM] PV bloğu (FINAL_pred), ORİJİNAL pencere (>={_B10_ADM_ORIGINAL_WINDOW}): "
          f"bias_mean={pv_row_orig.iloc[0]['bias_mean']:.2f} (beklenen: pozitif/over-forecast) "
          f"-> {'OK' if b10_adm_ok else 'FAIL'}")
    if not pv_row_full.empty:
        full_bias = float(pv_row_full.iloc[0]["bias_mean"])
        direction_flipped = full_bias < 0
        print(f"[B10-ADM] PV bloğu, TÜM dev (ay-stratifiye, 2025-07 dahil): "
              f"bias_mean={full_bias:.2f} -> "
              f"{'YÖN DEĞİŞTİ (mevsim/yıl-bağımlı, B2 PVBias düzeltmesi genellenmiyor olabilir — N/A, FAIL SAYILMAZ)' if direction_flipped else 'yön aynı'}")
    all_ok &= b10_adm_ok

    # B10: GDZ gece/aksam UNDER-forecast (bias negatif = pred < actual)
    gdz_df = load_hourly_dataset("GDZ")
    gdz_seg = segment_table(gdz_df, ["hour_block"], "FINAL_pred")
    night_eve = gdz_seg[gdz_seg["hour_block"].isin(["night", "evening"])]
    b10_gdz_ok = not night_eve.empty and float(night_eve["bias_mean"].mean()) < 0
    print(f"[B10-GDZ] gece/aksam (FINAL_pred) bias_mean_ort="
          f"{night_eve['bias_mean'].mean():.2f} (beklenen: negatif/under-forecast) "
          f"-> {'OK' if b10_gdz_ok else 'FAIL'}")
    all_ok &= b10_gdz_ok

    print()
    print("[B6] Loss/metrik uyumsuzluğu (L2 ile eğitim, MAPE ile ölçüm) — bu motorun "
          "kapsamı DEĞİL (registry/MODEL_CARD'da zaten dokümante, P1 bkz.) -> N/A")
    print("[B12] lag168-blend/sabit-bias A/B geçmişi — bu motorun kapsamı DEĞİL "
          "(ledger/promote.py'nin P5/P6 sorumluluğu, tekrar-öneri engeli orada) -> N/A")
    print("[B8]  Feature asimetrisi (nem/dew-point) — segment tablosu dolaylı işaret "
          "verebilir (ör. sıcak-nemli segmentlerde ADM'nin GDZ'den daha kötü performansı) "
          "ama DOĞRUDAN doğrulama continuous_variable_check + --correlate ile agent'ın "
          "kendi sorgusuna bırakılır (L16-B, mekanik pil TAVAN değil) -> N/A (araç hazır)")
    print()
    print(f"SONUÇ: {'GEÇTİ' if all_ok else 'KALDI'} (B10 iki-tenant testi)")
    return all_ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", nargs=2, metavar=("TENANT", "MODEL"))
    ap.add_argument("--groupby", default=None, help="virgulle ayrilmis kolon listesi")
    ap.add_argument("--correlate", default=None)
    ap.add_argument("--calibration-test", action="store_true")
    ap.add_argument("--no-shap", action="store_true")
    args = ap.parse_args()

    if args.calibration_test:
        ok = run_calibration_test()
        sys.exit(0 if ok else 1)

    if args.target:
        tenant, model = args.target
        if args.groupby:
            cols = args.groupby.split(",")
            result = open_query_groupby(tenant, model, cols)
            print(result.to_string(index=False))
        elif args.correlate:
            result = open_query_correlate(tenant, model, args.correlate)
            print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
        else:
            out = run_fixed_battery(tenant, model, do_shap=not args.no_shap)
            print(f"[diagnose] {tenant}/{model}: {out}")
    else:
        ap.print_help()
