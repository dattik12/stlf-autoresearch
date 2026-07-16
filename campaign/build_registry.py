# -*- coding: utf-8 -*-
"""
build_registry.py — STLF-LAB P1: v0.1 model registry uretimi.

LAB_PLAN.md SS-P1: her (tenant, model) kombinasyonu icin
models_registry/{adm,gdz}/{xgboost,lgbm,cat,chronos}/v0.1/ altina 4 dosya:
  params.json          - ETKIN hiperparametreler (base fallback + HPO JSON merge'u)
  training_regime.json - MAX_TRAIN_SIZE, recency halflife, early-stopping, weekend-split,
                         refit, objective (config sabitlerinden OTOMATIK okunur)
  feature_list.txt     - tenant feature matrisinden kolon+dtype dump
  MODEL_CARD.md        - kimlik + egitim duzeni + BILINEN ZAYIFLIKLAR (audit SS-G) + acik sorular

Registry bu script tarafindan URETILIR, elle yazilmaz (LAB_PLAN.md SS-P1).
v0.1 = bugunku canli koddan STATIK anlik goruntu (artefakt/model dosyasi yok,
sadece parametre+config+dokumantasyon). v0.2+ kampanya kazanimlariyla dogar.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

LAB_ROOT = Path(__file__).resolve().parent.parent
ADM_ROOT = LAB_ROOT / "adm live"
GDZ_ROOT = LAB_ROOT / "gdz talep"
GDZ_LIVE = GDZ_ROOT / "live"
REGISTRY_ROOT = LAB_ROOT / "models_registry"
AUDIT_DOC = "MODEL_AUDIT_VE_OPTIMIZASYON_PLANI_2026-07-13.md (SS-G)"

VERSION = "v0.1"


# ---------------------------------------------------------------------------
# yardimcilar
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def _write_feature_list(parquet_path: Path, out_path: Path) -> None:
    if not parquet_path.exists():
        out_path.write_text(
            f"# UYARI: {parquet_path} bulunamadi, feature listesi uretilemedi.\n"
            f"# once ilgili tenant'ta bir walkforward/backtest kosusu yapip tekrar calistir.\n",
            encoding="utf-8",
        )
        print(f"  [UYARI] feature matrix yok: {parquet_path}")
        return
    df = pd.read_parquet(parquet_path)
    lines = [
        f"# kaynak: {parquet_path.relative_to(LAB_ROOT)}",
        f"# satir: {len(df)}  |  kolon: {len(df.columns)}",
        "# kolon\tdtype",
        "",
    ]
    for col in df.columns:
        lines.append(f"{col}\t{df[col].dtype}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(LAB_ROOT))
    except ValueError:
        return str(p)


# ---------------------------------------------------------------------------
# ADM config sabitleri — dogrudan config_live.py'den import edilir (statik
# kopyalama degil; script her calistiginda o anki canli config'i okur).
# ---------------------------------------------------------------------------

def _load_adm_config():
    sys.path.insert(0, str(ADM_ROOT))
    import config_live as cfg  # type: ignore
    return cfg


def _load_gdz_config():
    sys.path.insert(0, str(GDZ_LIVE))
    sys.path.insert(0, str(GDZ_ROOT))
    import config_live_gdz as cfg  # type: ignore
    return cfg


# ---------------------------------------------------------------------------
# ADM base (fallback) hiperparametreler — kaynak: src/model_manager.py:67,
# src/lightgbm_manager.py:72, src/catboost_manager.py:88. Bunlar HPO JSON'u
# bulunamazsa kullanilan varsayilanlardir; JSON varsa .update() ile UZERINE
# yazilir (asagidaki _adm_merge ayni sirayi izler).
# ---------------------------------------------------------------------------

ADM_XGB_BASE = {
    "n_estimators": 1000, "learning_rate": 0.09931882542569642, "max_depth": 4,
    "subsample": 0.7828662239525903, "colsample_bytree": 0.574383187490635,
    "min_child_weight": 13, "reg_alpha": 8.924757905144489, "reg_lambda": 2.005839273119691,
    "objective": "reg:squarederror", "eval_metric": "mae", "enable_categorical": True,
    "early_stopping_rounds": 50, "n_jobs": -1,
}
ADM_LGBM_BASE = {
    "n_estimators": 2000, "objective": "regression", "n_jobs": -1, "random_state": 42,
    "verbose": -1, "importance_type": "gain", "learning_rate": 0.0895602324603589,
    "num_leaves": 40, "max_depth": 4, "min_child_samples": 33,
    "subsample": 0.6702191322327771, "colsample_bytree": 0.6740711121764694,
    "reg_alpha": 1.003975348777657, "reg_lambda": 6.587716807268391,
}
ADM_CAT_BASE = {
    "iterations": 1500, "learning_rate": 0.1308660259549872, "depth": 6,
    "l2_leaf_reg": 2, "random_strength": 1.5130937203539108,
    "bagging_temperature": 0.6835231104564964, "min_data_in_leaf": 16,
    "loss_function": "MAE", "eval_metric": "MAPE", "random_seed": 42,
    "verbose": 100, "early_stopping_rounds": 50, "allow_writing_files": False,
}

# ---------------------------------------------------------------------------
# GDZ sabit (HPO'suz) hiperparametreler — kaynak: live/pipeline/04_predict_48h.py:62
# (XGB), src/gbdt_backtest.py:58 (LGB), src/catboost_backtest.py:34 (CAT).
# B5: GDZ hic HPO gormedi; bu degerler elle/benzer-karmasiklikta secilmis
# sabitlerdir, JSON merge'u YOK, early_stopping YOK (sabit 1000/1500 agac).
# ---------------------------------------------------------------------------

GDZ_XGB_PARAMS = {
    "objective": "reg:squarederror", "n_estimators": 1000, "max_depth": 6,
    "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.7,
    "reg_alpha": 0.1, "reg_lambda": 1.0, "random_state": 42, "verbosity": 0,
}
GDZ_LGBM_PARAMS = {
    "objective": "regression", "n_estimators": 1000, "num_leaves": 63,
    "learning_rate": 0.03, "feature_fraction": 0.7, "bagging_fraction": 0.8,
    "bagging_freq": 5, "min_child_samples": 20, "verbosity": -1,
}
GDZ_CAT_PARAMS = {
    "loss_function": "MAE", "eval_metric": "MAPE", "iterations": 1000,
    "depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 3.0,
    "random_seed": 42, "verbose": False,
}


def _adm_merge(base: dict, general_file: Path, weekend_file: Path) -> dict:
    wd = dict(base)
    wd.update(_load_json(general_file))
    we = dict(wd)
    we.update(_load_json(weekend_file))
    return {
        "weekday_sat_model": wd,
        "weekend_sun_model": we,
        "_source": {
            "base_fallback": "src/*_manager.py train_model() icindeki sabit default (HPO JSON bulunamazsa kullanilir)",
            "general_json": _rel(general_file) if general_file.exists() else f"YOK ({_rel(general_file)})",
            "weekend_json": _rel(weekend_file) if weekend_file.exists() else f"YOK ({_rel(weekend_file)})",
            "merge_deseni": "params = base.copy(); params.update(general_json); weekend = params.copy(); weekend.update(weekend_json)",
        },
    }


# ---------------------------------------------------------------------------
# MODEL_CARD icerikleri — audit SS-G bulgularindan o modele dusenler.
# ---------------------------------------------------------------------------

KNOWN_WEAKNESSES = {
    "xgboost": [
        "B5: HPO izlenemez SageMaker kalintisi (uretim tarihi/CV tanimi yok); "
        "weekend-split JSON'lari general ile hemen hemen ayni (ADM). GDZ tarafinda "
        "HIC HPO yok, parametreler elle/benzer-karmasiklikta secilmis, early stopping yok.",
        "B6: Loss/metrik uyumsuzlugu — L2 (kosullu ortalama) ile egitilip MAPE "
        "(medyan-yanlisi) ile olculuyor; gece saatlerindeki sistematik sapmanin ve "
        "'+MWh bias' yamalarinin olasi kokeni.",
        "B8: Feature asimetrisi (ADM'de nem yok, GDZ'de var; perfect-prog uyumsuzlugu "
        "iki tenantta da mevcut; ADM COLS_TO_DROP tum sin/cos'lari dusuruyor).",
    ],
    "lgbm": [
        "B5: HPO izlenemez SageMaker kalintisi (ADM); GDZ hic HPO gormedi.",
        "B6: Loss/metrik uyumsuzlugu (L2/MAPE). ADM reg_alpha/reg_lambda (~1.0/6.6) "
        "HPO'da yeniden aransin diye not edilmis (audit'te '45/35 asiri agresif' "
        "orjinal notu farkli bir HPO turuna ait olabilir — v0.1 params.json'daki "
        "gercek deger burada aynen yansitildi, tutarsizlik varsa arastir).",
        "B8: Feature asimetrisi (yukarida XGB ile ayni).",
    ],
    "cat": [
        "B5: HPO izlenemez SageMaker kalintisi (ADM); GDZ hic HPO gormedi.",
        "B7: Egitim duzeni ADM'de nispeten saglam (early-stop + best-iter refit + "
        "recency half-life + 22k cap) — CAT'in loss=MAE/eval=MAPE hizalamasi diger "
        "GBDT'lere gore daha az riskli, ama HPO gecmisi hala izlenemez.",
        "B8: Feature asimetrisi (yukarida XGB ile ayni).",
    ],
    "chronos": [
        "B1: Adaptif ensemble katmanlari (Rolling Ridge/inverse-MAPE) HIC devreye "
        "girmedi — canli fiilen statik agirlikta calisiyor, Chronos'un ensemble'daki "
        "gercek katkisi bu yuzden dogrulanmamis.",
        "B15 (GDZ): ensemble_weights.py rolling-agirlik sorgusu horizon_day='T2_yarin' "
        "filtreliyor ama gercek uretici 'T+1'/'T+2' yaziyor — isim uyusmazligi "
        "yuzunden GDZ rolling ensemble agirligina ASLA gecmiyor, DEFAULT'ta kaliyor.",
        "L5 (LAB kurali): Chronos retrain/inference AGIR (CUDA'da bile) — GBDT "
        "tek-model kampanyalarinda Chronos hic kosulmaz, kendi kampanyasi dusuk "
        "rung butcesiyle ayri ele alinir.",
    ],
}

COMMON_WEAKNESSES = [
    "B10: 12 Temmuz post-mortem — iki tenant FARKLI kok neden (ADM oglen/PV blogu "
    "over-forecast; GDZ gece/aksam under-forecast). Ensemble/bias cozumleri "
    "tenant-basina ayri degerlendirilmeli.",
    "B12: lag168-blend (ADM) ve sabit saatlik bias-correction (GDZ) walkforward "
    "A/B'de KAYBETTI — tekrar denenmesin (ledger-dedup ornegi).",
    "B13: master.parquet'teki Milli_Bayram kolonu 2018/2019/2023/2024'te gercek "
    "milli bayramlari flaglemiyor (Secim_Gunu'nun kopyasi); canli/forecast "
    "satirlarinda hep 0 — feature matrisi bu bug'i tasiyor olabilir.",
    "B14: Ramazan/Kurban gun-numarasi egitim (master) ile canli/forecast "
    "(_backfill_calendar_columns) arasinda SISTEMATIK FARKLI konvansiyon "
    "kullaniyor (train/serve skew) — 2018-2022 gecis saatlerinde dogrulandi.",
]

OPEN_QUESTIONS = {
    "xgboost": "HPO'nun hangi CV/tarih araligi uzerinde kosuldugu bilinmiyor — "
               "yeniden-HPO oncesi mevcut skorun gecerliligi supheli.",
    "lgbm": "ADM reg_alpha/reg_lambda buyuklugunun kasitli mi yoksa HPO "
            "gurultusu mu oldugu belirsiz.",
    "cat": "CAT'in loss/eval hizalamasi digerlerinden iyi olmasina ragmen "
           "neden hala B10'daki tenant-spesifik sapmalardan etkilendigi acik.",
    "chronos": "LoRA adaptorun (ADM) zero-shot'a (GDZ) karsi gercek katkisi "
               "izole A/B ile hic olculmedi (kampanya P6.0 oncelik kuyrugunda "
               "GDZ-Chronos/ADM-Chronos en sona birakildi, bkz. LAB_PLAN.md SS-C).",
}


def _write_model_card(out_path: Path, tenant: str, model_key: str, regime: dict) -> None:
    weaknesses = KNOWN_WEAKNESSES.get(model_key, []) + COMMON_WEAKNESSES
    weakness_md = "\n".join(f"- {w}" for w in weaknesses)
    lines = f"""# MODEL_CARD — {tenant} / {model_key} / {VERSION}

> Otomatik uretildi: `campaign/build_registry.py` (LAB_PLAN.md SS-P1). Elle duzenlenmez —
> bir sonraki registry surumu (v0.2+) kampanya kazanimlariyla dogar.

## Kimlik
- Tenant: **{tenant}**
- Model ailesi: **{model_key}**
- Registry versiyonu: **{VERSION}** (v0.1 = canli koddan statik anlik goruntu, artefakt/agirlik dosyasi yok)
- Kaynak: `{AUDIT_DOC}`, `LAB_PLAN.md` SS-P1

## Egitim duzeni (ozet — ayrinti icin training_regime.json)
- MAX_TRAIN_SIZE: {regime.get("max_train_size")}
- Recency half-life (gun): {regime.get("recency_halflife_days")} (aktif: {regime.get("recency_weighting_enabled")})
- Early stopping: {regime.get("early_stopping")}
- Weekend split: {regime.get("weekend_split")}
- Refit (best-iteration'da tum veriyle): {regime.get("refit")}
- Objective/loss: {regime.get("objective")}

## Bilinen zayifliklar (audit SS-G'den bu modele dusenler)
{weakness_md}

## Acik sorular
- {OPEN_QUESTIONS.get(model_key, "yok")}
"""
    out_path.write_text(lines, encoding="utf-8")


# ---------------------------------------------------------------------------
# training_regime.json uretimi (config sabitlerinden okunur)
# ---------------------------------------------------------------------------

def _adm_training_regime(cfg, model_key: str) -> dict:
    weekend_flag = {
        "xgboost": getattr(cfg, "ENABLE_WEEKEND_SPLIT_XGB", None),
        "lgbm": getattr(cfg, "ENABLE_WEEKEND_SPLIT_LGBM", None),
        "cat": getattr(cfg, "ENABLE_WEEKEND_SPLIT_CAT", None),
    }[model_key]
    objective = {"xgboost": "reg:squarederror (L2)", "lgbm": "regression (L2)", "cat": "MAE"}[model_key]
    return {
        "tenant": "ADM",
        "model": model_key,
        "max_train_size": getattr(cfg, "MAX_TRAIN_SIZE", None),
        "recency_weighting_enabled": getattr(cfg, "ENABLE_RECENCY_WEIGHTING", None),
        "recency_halflife_days": getattr(cfg, "RECENCY_HALFLIFE_DAYS", None),
        "early_stopping": "early_stopping_rounds=50 (params.json'da)",
        "weekend_split": weekend_flag,
        "refit": getattr(cfg, "ENABLE_GBDT_REFIT", None),
        "objective": objective,
        "hpo_params_suffix": getattr(cfg, "HPO_PARAMS_SUFFIX", None),
        "fast_mode": getattr(cfg, "FAST_MODE", None),
        "_source": "config_live.py (dinamik import ile okundu)",
    }


def _adm_training_regime_chronos(cfg) -> dict:
    return {
        "tenant": "ADM",
        "model": "chronos",
        "model_id": getattr(cfg, "CHRONOS_MODEL_ID", None),
        "context_length": getattr(cfg, "CHRONOS_CONTEXT_LENGTH", None),
        "adapter_path": _rel(Path(getattr(cfg, "CHRONOS_ADAPTER_PATH"))) if getattr(cfg, "CHRONOS_ADAPTER_PATH", None) else None,
        "adapter_type": "LoRA (fine-tuned, canlida kullaniliyor)",
        "refit": "gunluk (her origin icin yeniden context'ten tahmin, agirlik guncellemesi yok)",
        "_source": "config_live.py (dinamik import ile okundu)",
    }


def _gdz_training_regime(cfg, model_key: str) -> dict:
    objective = {"xgboost": "reg:squarederror (L2)", "lgbm": "regression (L2)", "cat": "MAE"}[model_key]
    return {
        "tenant": "GDZ",
        "model": model_key,
        "max_train_size": getattr(cfg, "MAX_TRAIN_SIZE", None),
        "recency_weighting_enabled": getattr(cfg, "ENABLE_RECENCY_WEIGHTING", None),
        "recency_halflife_days": getattr(cfg, "RECENCY_HALFLIFE_DAYS", None),
        "early_stopping": "YOK (B5 — sabit 1000/1000/1000 agac, HPO/erken-durdurma gormedi)",
        "weekend_split": "backtest script'lerinde opsiyonel parametre (varsayilan False); "
                          "production 04_predict_48h.py bunu kullanmiyor (tek model)",
        "refit": "yok (early-stopping olmadigi icin 'best-iteration'a refit' kavrami gecerli degil; "
                 "her origin icin tek seferlik egitim)",
        "objective": objective,
        "warmup_period": getattr(cfg, "WARMUP_PERIOD", None),
        "test_size": getattr(cfg, "TEST_SIZE", None),
        "_source": "config.py + config_live_gdz.py (dinamik import ile okundu)",
    }


def _gdz_training_regime_chronos(cfg) -> dict:
    return {
        "tenant": "GDZ",
        "model": "chronos",
        "model_id": getattr(cfg, "CHRONOS_MODEL_ID", None),
        "context_length": getattr(cfg, "CHRONOS_CONTEXT_LENGTH", None),
        "adapter_path": None,
        "adapter_type": "zero-shot (LoRA adaptoru VAR ama 'izole pilotla dogrulanmadan "
                        "production'a alinmadi' notuyla KULLANILMIYOR — bkz. 04_predict_48h.py)",
        "use_covariates": getattr(cfg, "CHRONOS_USE_COVARIATES", None),
        "t2_lag_strategy": getattr(cfg, "CHRONOS_T2_LAG_STRATEGY", None),
        "refit": "gunluk (her origin icin yeniden context'ten tahmin, agirlik guncellemesi yok)",
        "_source": "config.py (dinamik import ile okundu)",
    }


# ---------------------------------------------------------------------------
# ana akis
# ---------------------------------------------------------------------------

def build_adm():
    print("[ADM] config okunuyor...")
    cfg = _load_adm_config()
    suffix = getattr(cfg, "HPO_PARAMS_SUFFIX", "") or ""
    feature_matrix = ADM_ROOT / "data" / "weather_cache" / "feature_matrix.parquet"

    specs = {
        "xgboost": (ADM_XGB_BASE, "xgb"),
        "lgbm": (ADM_LGBM_BASE, "lgbm"),
        "cat": (ADM_CAT_BASE, "cat"),
    }
    for model_key, (base, file_prefix) in specs.items():
        print(f"[ADM/{model_key}] registry uretiliyor...")
        general = ADM_ROOT / f"best_params_{file_prefix}_general{suffix}.json"
        weekend = ADM_ROOT / f"best_params_{file_prefix}_weekend{suffix}.json"
        out_dir = REGISTRY_ROOT / "adm" / model_key / VERSION
        out_dir.mkdir(parents=True, exist_ok=True)

        _write_json(out_dir / "params.json", _adm_merge(base, general, weekend))
        regime = _adm_training_regime(cfg, model_key)
        _write_json(out_dir / "training_regime.json", regime)
        _write_feature_list(feature_matrix, out_dir / "feature_list.txt")
        _write_model_card(out_dir / "MODEL_CARD.md", "ADM", model_key, regime)

    print("[ADM/chronos] registry uretiliyor...")
    out_dir = REGISTRY_ROOT / "adm" / "chronos" / VERSION
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "params.json", {
        "model_id": getattr(cfg, "CHRONOS_MODEL_ID", None),
        "context_length": getattr(cfg, "CHRONOS_CONTEXT_LENGTH", None),
        "adapter_path": _rel(Path(getattr(cfg, "CHRONOS_ADAPTER_PATH"))) if getattr(cfg, "CHRONOS_ADAPTER_PATH", None) else None,
        "adapter_type": "LoRA (fine-tuned)",
        "_source": "config_live.py",
    })
    regime = _adm_training_regime_chronos(cfg)
    _write_json(out_dir / "training_regime.json", regime)
    _write_feature_list(feature_matrix, out_dir / "feature_list.txt")
    _write_model_card(out_dir / "MODEL_CARD.md", "ADM", "chronos", regime)


def build_gdz():
    print("[GDZ] config okunuyor...")
    cfg = _load_gdz_config()
    feature_matrix = GDZ_LIVE / "data" / "feature_matrix.parquet"

    specs = {
        "xgboost": GDZ_XGB_PARAMS,
        "lgbm": GDZ_LGBM_PARAMS,
        "cat": GDZ_CAT_PARAMS,
    }
    for model_key, params in specs.items():
        print(f"[GDZ/{model_key}] registry uretiliyor...")
        out_dir = REGISTRY_ROOT / "gdz" / model_key / VERSION
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_json(out_dir / "params.json", {
            "model": dict(params),
            "_source": {
                "xgboost": "live/pipeline/04_predict_48h.py:62 (XGB_PARAMS)",
                "lgbm": "src/gbdt_backtest.py:58 (LGB_PARAMS)",
                "cat": "src/catboost_backtest.py:34 (CAT_PARAMS)",
            }[model_key],
            "hpo": "YOK (B5) — elle/benzer-karmasiklikta secilmis sabitler, HPO JSON'u yok",
        })
        regime = _gdz_training_regime(cfg, model_key)
        _write_json(out_dir / "training_regime.json", regime)
        _write_feature_list(feature_matrix, out_dir / "feature_list.txt")
        _write_model_card(out_dir / "MODEL_CARD.md", "GDZ", model_key, regime)

    print("[GDZ/chronos] registry uretiliyor...")
    out_dir = REGISTRY_ROOT / "gdz" / "chronos" / VERSION
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "params.json", {
        "model_id": getattr(cfg, "CHRONOS_MODEL_ID", None),
        "context_length": getattr(cfg, "CHRONOS_CONTEXT_LENGTH", None),
        "adapter_path": None,
        "adapter_type": "zero-shot",
        "_source": "config.py",
    })
    regime = _gdz_training_regime_chronos(cfg)
    _write_json(out_dir / "training_regime.json", regime)
    _write_feature_list(feature_matrix, out_dir / "feature_list.txt")
    _write_model_card(out_dir / "MODEL_CARD.md", "GDZ", "chronos", regime)


def main() -> None:
    REGISTRY_ROOT.mkdir(exist_ok=True)
    build_adm()
    build_gdz()
    print()
    print("=" * 60)
    print("REGISTRY OZETI")
    print("=" * 60)
    n = 0
    for p in sorted(REGISTRY_ROOT.rglob("MODEL_CARD.md")):
        print(f"  [OK] {p.relative_to(LAB_ROOT)}")
        n += 1
    print(f"Toplam: {n}/8 model kartı uretildi.")


if __name__ == "__main__":
    main()
