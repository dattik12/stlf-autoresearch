# -*- coding: utf-8 -*-
"""
cv365_shap.py — F1.B-dev TASLAK (2026-07-14, HENÜZ UÇTAN UCA ÇALIŞTIRILIP
DOĞRULANMADI — gece koşusundan önce en az 1-2 origin'lik smoke test şart).

MODEL_AUDIT_VE_OPTIMIZASYON_PLANI_2026-07-13.md §E-F1.B spesifikasyonu:
GBDT-only (Chronos YOK) 365 günlük stride=7 cross-validation + TreeSHAP.

Yöntem:
  - Origin'ler: son 365 günde 7 günde bir (~52 origin).
  - Her origin'de `asof_regen.py`'nin sandbox altyapısı reuse edilir (config_live
    yollarını izole `_asof_sandbox/`a yönlendirir — GERÇEK master/model/output
    dosyalarına DOKUNULMAZ, K0/K3 ile aynı güvenlik deseni).
  - 03_build_features fresh-exec edilir (asof_regen.regen_one ile AYNI desen).
  - 04_predict_48h.py'nin split_train_predict/get_feature_cols/_predict_recursive
    fonksiyonları DOĞRUDAN import edilip reuse edilir (kod tekrarı yok) — ama
    train_and_predict_gbdt() yerine burada YEREL bir sürüm var çünkü SHAP için
    eğitilmiş model NESNELERİNE (mm/lgbm/cat) ihtiyaç var, 04'ün orijinali
    sadece tahmin Series'i döndürüyor.
  - Chronos YOK (bilinçli — GBDT-only kapsam, plan §E-F1.B).
  - Her modelin Hybrid{XGB,LightGBM,CatBoost}Model sarmalayıcısı iki alt-model
    taşır (model_wd_sat: Pzt-Cmt, model_we: Cmt-Paz) — SHAP, satırın gün-tipine
    göre DOĞRU alt-modelden hesaplanır (shap.TreeExplainer, batch bazında).

Kayıt (uzun format, parquet):
  - predictions: origin, datetime, horizon(T+1/T+2), model, y_pred, y_true
  - shap: origin, datetime, model, feature, shap_value
  - fold_meta: origin, target_date, wx_temp_actual_vs_synth_note (bkz. NOT aşağıda)

NOT (perfect-prog sınırlaması): `_build_synth_fc` GERÇEKLEŞEN (weather_history
reanalysis) hava kullanıyor — yani bu CV'nin hava hatası SIFIRDIR (perfect-prog).
Bu, F1.B'nin planladığı "perfect-prog açığı ölçümü" (plan §E-F1.B) bulgusuyla
TUTARLI bir sınırlama, hata değil: gerçek canlı hava-tahmin hatasının SHAP
üzerindeki etkisini bu CV YAKALAMAZ, sadece model/feature davranışını yakalar.
fold_meta bu notu satır satır taşır (wx_is_perfect_prog=True sabit).

Kullanım (TAM KOŞU — gece, kullanıcı başlatır):
    python experiments/cv365_shap.py --stride 7 --lookback-days 365 \
        > logs/cv365_shap.log 2>&1

Smoke test (1 origin, hızlı doğrulama):
    python experiments/cv365_shap.py --smoke

Analiz (koşu sonrası, ucuz, TODO — F1.B verisi gelince doldurulacak):
    python experiments/cv365_shap.py --analyze
"""
from __future__ import annotations

import argparse
import sys
import time
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import config_live as C
import asof_regen as AR  # sandbox altyapısı reuse (_enter_sandbox/_exit_sandbox/_build_synth_fc/_horizon_for)

PRED_OUT = ROOT / "data" / "cv365_predictions.parquet"
SHAP_OUT = ROOT / "data" / "cv365_shap.parquet"
FOLD_META_OUT = ROOT / "data" / "cv365_fold_meta.parquet"

MODEL_LABELS = ["XGB", "LGBM", "CAT"]


def _origin_dates(lookback_days: int, stride: int) -> list[str]:
    """Son `lookback_days` günde `stride` gün aralıklarla origin (target=T+2 teslim
    günü) listesi. En güncel tam gün master'daki son actual - 3 (T+0/T+1/T+2 bloğu
    için pay bırakmak amacıyla)."""
    master = pd.read_parquet(C.MASTER_PARQUET, columns=[C.RAW_DATE_COL])
    last_actual = pd.to_datetime(master[C.RAW_DATE_COL]).max().normalize()
    latest_origin = last_actual - pd.Timedelta(days=3)
    earliest_origin = latest_origin - pd.Timedelta(days=lookback_days)
    dates = pd.date_range(earliest_origin, latest_origin, freq=f"{stride}D")
    return [d.strftime("%Y-%m-%d") for d in dates]


def _get_feature_matrix_via_fresh_exec():
    """asof_regen.regen_one ile AYNI desen: 03_build_features'ı sandbox'lanmış
    config_live ile fresh-exec eder, feature_matrix.parquet'i okur."""
    spec = importlib.util.spec_from_file_location("p03_build_features", str(ROOT / "pipeline" / "03_build_features.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = mod.run()
    if res.get("status") != "ok":
        raise RuntimeError(f"03_build_features basarisiz: {res}")

    feature_matrix_path = C.DATA_DIR / "weather_cache" / "feature_matrix.parquet"
    return pd.read_parquet(feature_matrix_path)


def _train_gbdt_with_shap(feature_df, train_idx, steps, feature_cols) -> tuple[dict, dict]:
    """04_predict_48h.train_and_predict_gbdt ile AYNI eğitim mantığı (recursive,
    weekend split dahil) ama eğitilmiş model NESNELERİNİ de döndürür (SHAP için).

    Returns:
        preds: {model_label: pd.Series(pred, index=all_pred_idx)}
        shap_by_model: {model_label: pd.DataFrame(index=all_pred_idx, columns=feature_cols)}
    """
    spec = importlib.util.spec_from_file_location("p04_predict_48h", str(ROOT / "pipeline" / "04_predict_48h.py"))
    p04 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p04)

    from src.model_manager import ModelManager
    from src.lightgbm_manager import LightGBMManager

    all_pred_idx = steps[0]
    for s in steps[1:]:
        all_pred_idx = all_pred_idx.append(s)

    preds: dict[str, pd.Series] = {}
    fitted: dict[str, object] = {}

    print("     [XGB] recursive egitim...")
    mm = ModelManager()
    xgb_pred = p04._predict_recursive(mm, feature_df, train_idx, steps, feature_cols)
    preds["XGB"] = pd.Series(xgb_pred, index=all_pred_idx)
    fitted["XGB"] = mm.model

    print("     [LGBM] recursive egitim...")
    lgbm = LightGBMManager()
    lgbm_pred = p04._predict_recursive(lgbm, feature_df, train_idx, steps, feature_cols)
    preds["LGBM"] = pd.Series(lgbm_pred, index=all_pred_idx)
    fitted["LGBM"] = lgbm.model

    try:
        from src.catboost_manager import CatBoostManager
        print("     [CAT] recursive egitim...")
        cat = CatBoostManager()
        cat_pred = p04._predict_recursive(cat, feature_df, train_idx, steps, feature_cols)
        preds["CAT"] = pd.Series(cat_pred, index=all_pred_idx)
        fitted["CAT"] = cat.model
    except Exception as e:
        print(f"     [CAT] atlandi: {e}")

    # TreeSHAP: son recursive adımdaki (t+1/t+2 dahil TÜM tahmin satırları) X
    # matrisi üzerinden — feature_df'in SON HALİ (recursive lag güncellemeleri
    # dahil) kullanılmalı; _predict_recursive bunu döndürmüyor, o yüzden burada
    # KABA bir yaklaşım kullanılıyor: son adımın girişindeki X_step'leri
    # yeniden hesaplamak yerine, ilk (T+0 valid-lag) X_train'i + tahmin
    # satırlarının HAM feature_df'teki (recursive güncelleme UYGULANMAMIŞ)
    # halini kullanıyoruz. BU BİR YAKLAŞIKLIK — T+2 satırlarının lag feature'ları
    # gerçek recursive-güncellenmiş değerlerle SHAP hesaplanmıyor demek. TODO
    # (gece koşusundan önce): _predict_recursive'i df_rec'i de döndürecek
    # şekilde ufak bir imza değişikliğiyle genişlet (backward-compatible,
    # tuple döndür), sonra SHAP'i df_rec üzerinden al.
    X_shap = feature_df.loc[all_pred_idx, feature_cols]

    shap_by_model: dict[str, pd.DataFrame] = {}
    try:
        import shap
    except ImportError:
        print("     [SHAP] shap kutuphanesi kurulu degil, SHAP adimi atlaniyor.")
        return preds, shap_by_model

    dow = X_shap.index.dayofweek if isinstance(X_shap.index, pd.DatetimeIndex) else None
    for label, model in fitted.items():
        try:
            shap_vals = _shap_for_hybrid(model, X_shap, feature_cols, dow, shap)
            if shap_vals is not None:
                shap_by_model[label] = pd.DataFrame(shap_vals, index=X_shap.index, columns=feature_cols)
        except Exception as e:
            import traceback
            print(f"     [SHAP] {label} icin hesaplanamadi, atlaniyor: {e}")
            traceback.print_exc()

    return preds, shap_by_model


def _shap_for_hybrid(model, X: pd.DataFrame, feature_cols: list[str], dow, shap_module) -> np.ndarray | None:
    """Hybrid{XGB,LightGBM,CatBoost}Model (model_wd_sat/model_we) veya tekil
    model için satır-bazlı doğru alt-modelden TreeSHAP. Sonuç: (n_rows, n_features)."""
    out = np.zeros((len(X), len(feature_cols)))

    if hasattr(model, "model_wd_sat") and hasattr(model, "model_we"):
        if dow is None:
            sub_masks = {"model_wd_sat": np.ones(len(X), dtype=bool)}
        else:
            # NOT (bug, 2026-07-14): `dow` (Index) .values'a sahip ama `dow <= 5`
            # karşılaştırma SONUCU pandas Index'te DAİMA duz numpy.ndarray döner
            # (Index'in kendisi degil) -- eski kod yanlış nesnede hasattr
            # kontrolü yapıp SONUCA .values uyguluyordu, ndarray'de .values
            # olmadığı için AttributeError patlıyordu. np.asarray hem Index hem
            # ndarray hem Series için güvenli.
            wd_sat_mask = np.asarray(dow <= 5)
            we_mask = ~wd_sat_mask
            sub_masks = {"model_wd_sat": wd_sat_mask, "model_we": we_mask}
        for attr, mask in sub_masks.items():
            if not mask.any():
                continue
            sub_model = getattr(model, attr)
            explainer = shap_module.TreeExplainer(sub_model)
            sv = explainer.shap_values(X.loc[mask])
            out[mask] = sv
        return out
    else:
        explainer = shap_module.TreeExplainer(model)
        return explainer.shap_values(X)


def run_origin(target_date: str) -> dict:
    """Tek origin: sandbox'a gir, feature matrisi kur, GBDT-only egit+SHAP al,
    sandbox'tan çık. asof_regen.regen_one() ile AYNI güvenlik deseni (K0/K3):
    GERÇEK dosyalar hiç açılıp üzerine yazılmaz."""
    last_actual_date, horizon = AR._horizon_for(target_date)
    print(f"\n=== CV365 origin {target_date} (last_actual<={last_actual_date}) ===")

    real_master_path = C.MASTER_PARQUET
    real_weather_fc_path = C.WEATHER_FC_PARQUET
    real_oof_path = C.OOF_HISTORY_PATH

    master = pd.read_parquet(real_master_path)
    master[C.RAW_DATE_COL] = pd.to_datetime(master[C.RAW_DATE_COL])
    trunc = master[master[C.RAW_DATE_COL] <= pd.Timestamp(last_actual_date)].copy()

    synth = AR._build_synth_fc(horizon, real_weather_fc_path)

    AR._enter_sandbox()
    try:
        trunc.to_parquet(C.MASTER_PARQUET, index=False)
        synth.to_parquet(C.WEATHER_FC_PARQUET, index=False)
        if real_oof_path.exists():
            oof = pd.read_parquet(real_oof_path)
            oof["date"] = pd.to_datetime(oof["date"])
            oof_trunc = oof[oof["date"] <= pd.Timestamp(last_actual_date)].copy()
            oof_trunc.to_parquet(C.OOF_HISTORY_PATH, index=False)

        feature_df = _get_feature_matrix_via_fresh_exec()

        spec = importlib.util.spec_from_file_location("p04b", str(ROOT / "pipeline" / "04_predict_48h.py"))
        p04 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(p04)

        train_idx, steps, deliver = p04.split_train_predict(feature_df)
        feature_cols = p04.get_feature_cols(feature_df)

        preds, shap_by_model = _train_gbdt_with_shap(feature_df, train_idx, steps, feature_cols)

        # gercek (T+1/T+2) satirlar icin y_true — master'daki (sandbox'lanmis
        # DEGIL, ORIJINAL) actual'lardan.
        actual_master = pd.read_parquet(real_master_path)
        actual_master[C.RAW_DATE_COL] = pd.to_datetime(actual_master[C.RAW_DATE_COL])
        actual_idx = actual_master.set_index(
            pd.to_datetime(actual_master[C.RAW_DATE_COL]) + pd.to_timedelta(actual_master[C.RAW_HOUR_COL], unit="h")
        )[C.RAW_TARGET_COL]

        deliver_idx = deliver[0].append(deliver[1]) if len(deliver) > 1 else deliver[0]
        horizon_label = pd.Series(
            ["T+1"] * len(deliver[0]) + (["T+2"] * len(deliver[1]) if len(deliver) > 1 else []),
            index=deliver_idx,
        )

        pred_records = []
        for label, pred_series in preds.items():
            pred_deliver = pred_series.reindex(deliver_idx)
            for ts, y_pred in pred_deliver.items():
                y_true = actual_idx.get(ts, np.nan)
                pred_records.append({
                    "origin": target_date, "datetime": ts, "horizon": horizon_label.get(ts),
                    "model": label, "y_pred": float(y_pred) if pd.notna(y_pred) else np.nan,
                    "y_true": float(y_true) if pd.notna(y_true) else np.nan,
                })

        shap_records = []
        for label, shap_df in shap_by_model.items():
            shap_deliver = shap_df.reindex(deliver_idx)
            for ts, row in shap_deliver.iterrows():
                for feat, val in row.items():
                    if pd.notna(val):
                        shap_records.append({"origin": target_date, "datetime": ts, "model": label,
                                              "feature": feat, "shap_value": float(val)})

        fold_meta = [{
            "origin": target_date, "target_date": target_date,
            "wx_is_perfect_prog": True, "n_pred_rows": len(deliver_idx),
            "n_feature_cols": len(feature_cols),
        }]

        return {"status": "ok", "pred_records": pred_records, "shap_records": shap_records, "fold_meta": fold_meta}
    finally:
        AR._exit_sandbox()


def run_full_cv(lookback_days: int, stride: int) -> None:
    origins = _origin_dates(lookback_days, stride)
    print(f"[CV365] {len(origins)} origin ({origins[0]}..{origins[-1]}, stride={stride}g)")

    all_pred, all_shap, all_meta = [], [], []
    t0 = time.time()
    for i, origin in enumerate(origins):
        t_origin_start = time.time()
        try:
            res = run_origin(origin)
        except Exception as e:
            print(f"  [{i+1}/{len(origins)}] {origin}: HATA — {e}")
            continue
        if res["status"] == "ok":
            all_pred.extend(res["pred_records"])
            all_shap.extend(res["shap_records"])
            all_meta.extend(res["fold_meta"])
        dt = time.time() - t_origin_start
        print(f"  [{i+1}/{len(origins)}] {origin}: tamam ({dt:.0f}s)")

    total_min = (time.time() - t0) / 60
    print(f"\n[CV365] Toplam sure: {total_min:.1f} dk ({total_min/max(len(origins),1):.2f} dk/origin)")

    if all_pred:
        pd.DataFrame(all_pred).to_parquet(PRED_OUT, index=False)
        print(f"  Yazildi: {PRED_OUT} ({len(all_pred)} satir)")
    if all_shap:
        pd.DataFrame(all_shap).to_parquet(SHAP_OUT, index=False)
        print(f"  Yazildi: {SHAP_OUT} ({len(all_shap)} satir)")
    if all_meta:
        pd.DataFrame(all_meta).to_parquet(FOLD_META_OUT, index=False)
        print(f"  Yazildi: {FOLD_META_OUT} ({len(all_meta)} satir)")


def run_smoke() -> None:
    """1 origin ile hizli mekanizma dogrulamasi (gece kosusundan ONCE calistirilmali)."""
    master = pd.read_parquet(C.MASTER_PARQUET, columns=[C.RAW_DATE_COL])
    last_actual = pd.to_datetime(master[C.RAW_DATE_COL]).max().normalize()
    target = (last_actual - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    print(f"[SMOKE] tek origin: {target}")
    res = run_origin(target)
    print(f"[SMOKE] status={res['status']}, pred_records={len(res.get('pred_records', []))}, "
          f"shap_records={len(res.get('shap_records', []))}")


def run_analyze() -> None:
    """TODO (F1.B calistiktan sonra doldurulacak): global/segment SHAP ozeti,
    zaman-ici SHAP drifti, sicaklik dependence (CDD/HDD kink), |SHAP|~=0 pruning
    aday listesi, perfect-prog acigi olcumu (plan SS E-F1.B, kapi G-E girdisi)."""
    if not SHAP_OUT.exists() or not PRED_OUT.exists():
        print("Once run_full_cv() calistirilmali (cv365_predictions.parquet / cv365_shap.parquet yok).")
        return
    shap_df = pd.read_parquet(SHAP_OUT)
    pred_df = pd.read_parquet(PRED_OUT)
    print("[ANALYZE] TODO: bu mod henuz doldurulmadi — F1.B gercek verisiyle birlikte yazilacak.")
    print(f"  shap satir: {len(shap_df)}, pred satir: {len(pred_df)}")
    global_shap = shap_df.groupby(["model", "feature"])["shap_value"].apply(lambda s: s.abs().mean())
    print("  Global |SHAP| ilk 15 (tum modeller):")
    print(global_shap.sort_values(ascending=False).head(15))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=7)
    ap.add_argument("--lookback-days", type=int, default=365)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        run_smoke()
    elif args.analyze:
        run_analyze()
    else:
        run_full_cv(args.lookback_days, args.stride)
