# -*- coding: utf-8 -*-
"""
eval_protocol.py — STLF-LAB P3: eval protokolü (planın kalbi).

LAB_PLAN.md §P3 + §B (L0/L1/L2/L7). Bu dosya ve ürettiği split JSON'ları
kampanya agent'ının YAZMA-YASAKLI listesindedir (L0) — `verify_lock()` her
round başında (preflight.py, P6.0) bu dosyanın + split JSON'un SHA256 hash'ini
kontrol eder; değiştiyse round GEÇERSİZ sayılır.

Locked fold'a bu modül YÜKLER ama agent'a SIZDIRMAZ — locked veriye erişim
SADECE `judge.py` üzerinden, SADECE GEÇTİ/KALDI olarak (L1, Hakem deseni).
Bu dosyadaki fonksiyonlar locked split'i DÖNDÜREBİLİR (ör. `load_fold_table`)
ama çağıran taraf (agent/kampanya kodu) locked bölümü ASLA doğrudan okumamalı
— bu disiplin judge.py'nin kendisi dışında hiçbir yerde locked veriyi
MAPE/DM gibi sayısal bir çıktıya DÖNÜŞTÜRMEMEKLE sağlanır.

DURUM (2026-07-16, P3 ilk teslim): fold envanteri şu an KÜÇÜK — ADM 37, GDZ 90
origin (mevcut REGEN cache). P3.folds (ayrı, gece koşuları ile ~365/tenant'a
çıkaracak düğüm) HENÜZ TAMAMLANMADI. Bu yüzden burada üretilen split PRELIMINARY
olarak işaretlenir (split JSON'da `"preliminary": true`) — P3.folds bitince
split YENİDEN üretilmeli (bilinçli, insan onaylı bir adım; otomatik
büyümez — L0 "üretim sonrası READ-ONLY" bunun için var, sessiz genişleme
locked/gate sızıntısı riski taşır).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CAMPAIGN_DIR = Path(__file__).resolve().parent
LAB_ROOT = CAMPAIGN_DIR.parent
STATE_DIR = CAMPAIGN_DIR / "state"

ADM_ROOT = LAB_ROOT / "adm live"
GDZ_LIVE = LAB_ROOT / "gdz talep" / "live"

TENANTS = ("ADM", "GDZ")


# ---------------------------------------------------------------------------
# fold envanteri — REGEN cache'ten origin kesfi + actuals join
# ---------------------------------------------------------------------------

def _regen_glob(tenant: str):
    if tenant == "ADM":
        return sorted((ADM_ROOT / "output").rglob("*_models_REGEN.parquet"))
    if tenant == "GDZ":
        return sorted((GDZ_LIVE / "output").rglob("*_models_REGEN.parquet"))
    raise ValueError(f"bilinmeyen tenant: {tenant}")


def discover_origins(tenant: str) -> list[Path]:
    """Mevcut REGEN cache'inden origin dosya listesi (kronolojik)."""
    return _regen_glob(tenant)


def _load_actuals(tenant: str) -> pd.DataFrame:
    """master parquet'ten Datetime + y_actual (tek kolon)."""
    if tenant == "ADM":
        df = pd.read_parquet(ADM_ROOT / "data" / "master.parquet",
                              columns=["Tarih", "Saat", "ADM_Dağıtılan_Enerji_(MWh)"])
        dt = pd.to_datetime(df["Tarih"]) + pd.to_timedelta(df["Saat"], unit="h")
        out = pd.DataFrame({"Datetime": dt, "y_actual": df["ADM_Dağıtılan_Enerji_(MWh)"].to_numpy()})
    else:
        df = pd.read_parquet(LAB_ROOT / "gdz talep" / "Input" / "GDZ_MASTER.parquet")
        out = pd.DataFrame({"Datetime": pd.to_datetime(df["Tarih"]),
                             "y_actual": df["GDZ- Dağıtılan Enerji (MWh)"].to_numpy()})
    return out.dropna(subset=["y_actual"]).drop_duplicates(subset=["Datetime"])


_MODEL_COLS = {
    "ADM": {
        "XGB": "XGB_Pred", "LGBM": "LGBM_Pred", "CAT": "CAT_Pred", "CHRONOS": "CHRONOS_Pred",
        "ENSEMBLE": "Ensemble_Pred", "FINAL": "Final_Pred",
    },
    "GDZ": {
        # GDZ REGEN'de model kolonlari T1/T2 ayri (horizon_day ile birlesik okunur,
        # bkz. load_origin_fold — burada sadece isim eslemesi).
        "XGB": "XGB", "LGBM": "LGBM", "CAT": "CAT", "CHRONOS": "CHRONOS",
        "ENSEMBLE": "Ensemble_Pred", "FINAL": "Final_Pred",
    },
}


def load_origin_fold(tenant: str, regen_path: Path, actuals: pd.DataFrame) -> pd.DataFrame | None:
    """Tek origin'in REGEN + actual join'i. Kolonlar normalize edilir:
    Datetime, horizon_day, lead_time_h, y_actual, <MODEL>_pred (XGB/LGBM/CAT/CHRONOS/ENSEMBLE/FINAL).
    Actual bulunamayan satirlar (henuz gerceklesmemis saatler) DUSER."""
    df = pd.read_parquet(regen_path)
    df["Datetime"] = pd.to_datetime(df["Datetime"])

    if tenant == "ADM":
        rename = {v: f"{k}_pred" for k, v in _MODEL_COLS["ADM"].items() if v in df.columns}
        df = df.rename(columns=rename)
        keep = ["Datetime", "horizon_day", "lead_time_h"] + [c for c in df.columns if c.endswith("_pred")]
        df = df[[c for c in keep if c in df.columns]]
    else:
        # GDZ: XGB_T1_Pred/XGB_T2_Pred vb. -> tek 'XGB_pred' kolonuna coalesce
        # (T1=bugun/ara-adim non-deliverable, T2=yarin/teslim — horizon_day zaten
        # satir bazinda T+1/T+2 olarak isaretli, coalesce bilgi kaybetmez).
        out = {"Datetime": df["Datetime"], "horizon_day": df["horizon_day"]}
        for model_key in ("XGB", "LGBM", "CAT", "CHRONOS"):
            t1c, t2c = f"{model_key}_T1_Pred", f"{model_key}_T2_Pred"
            if t1c in df.columns and t2c in df.columns:
                out[f"{model_key}_pred"] = df[t1c].where(df["horizon_day"] == "T+1", df[t2c])
        if "Ensemble_Pred" in df.columns:
            out["ENSEMBLE_pred"] = df["Ensemble_Pred"]
        if "Final_Pred" in df.columns:
            out["FINAL_pred"] = df["Final_Pred"]
        df = pd.DataFrame(out)

    merged = df.merge(actuals, on="Datetime", how="inner")
    if merged.empty:
        return None
    merged.insert(0, "origin_date", regen_path.stem.split("_")[0])
    return merged


def _mape_loss(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1.0) -> float:
    return float(np.mean(np.abs(y_true - y_pred) / (np.abs(y_true) + eps)) * 100.0)


def build_fold_table(tenant: str, horizon: str | None = None) -> pd.DataFrame:
    """Her origin icin, her model icin origin-duzeyi skaler MAPE kaybi.
    `horizon`: None -> T+1&T+2 birlikte (48h); "T+1" / "T+2" -> tek horizon.
    Donen tablo: origin_date, model, mape, n_hours (DM testinin/bootstrap'in
    girdisi — origin sirasina gore kronolojik).
    """
    actuals = _load_actuals(tenant)
    rows = []
    for p in discover_origins(tenant):
        fold = load_origin_fold(tenant, p, actuals)
        if fold is None or fold.empty:
            continue
        if horizon is not None:
            fold = fold[fold["horizon_day"] == horizon]
            if fold.empty:
                continue
        model_cols = [c for c in fold.columns if c.endswith("_pred")]
        for c in model_cols:
            valid = fold[["y_actual", c]].dropna()
            if valid.empty:
                continue
            rows.append({
                "origin_date": fold["origin_date"].iloc[0],
                "model": c.replace("_pred", ""),
                "mape": _mape_loss(valid["y_actual"].to_numpy(), valid[c].to_numpy()),
                "n_hours": len(valid),
            })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table["origin_date"] = pd.to_datetime(table["origin_date"])
    return table.sort_values(["origin_date", "model"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# split (kronolojik dev/gate/locked) + L0 hash kilidi
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_split(tenant: str, dev_frac: float = 0.60, gate_frac: float = 0.25,
               locked_frac: float = 0.15, preliminary: bool = True) -> dict:
    """Origin'leri KRONOLOJIK sıraya göre dev/gate/locked'a böler (rastgele DEĞİL —
    zaman serisi sızıntısını önlemek için locked HER ZAMAN en yeni dilim).
    Split JSON diske yazılır ve `campaign/state/eval_lock.json`'a bu dosyanın +
    eval_protocol.py'nin SHA256 hash'i kaydedilir (L0)."""
    assert abs(dev_frac + gate_frac + locked_frac - 1.0) < 1e-6
    origins = sorted({p.stem.split("_")[0] for p in discover_origins(tenant)})
    n = len(origins)
    if n < 10:
        raise ValueError(f"{tenant}: split icin cok az origin ({n}) — P3.folds bekleniyor")

    n_dev = int(round(n * dev_frac))
    n_gate = int(round(n * gate_frac))
    dev = origins[:n_dev]
    gate = origins[n_dev:n_dev + n_gate]
    locked = origins[n_dev + n_gate:]

    split = {
        "tenant": tenant,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "preliminary": preliminary,
        "n_origins_total": n,
        "dev": dev, "gate": gate, "locked": locked,
        "fractions": {"dev": dev_frac, "gate": gate_frac, "locked": locked_frac},
        "note": ("PRELIMINARY split — P3.folds (~365/tenant hedef) tamamlanmadan "
                 "once uretildi, kucuk N ile protokolu dogrulamak icindir. "
                 "P3.folds bitince BILINCLI olarak yeniden uretilmeli.") if preliminary else "",
    }
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    split_path = STATE_DIR / f"split_{tenant.lower()}.json"
    split_path.write_text(json.dumps(split, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _update_lock(tenant, split_path)
    return split


def _update_lock(tenant: str, split_path: Path) -> None:
    lock_path = STATE_DIR / "eval_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else {}
    lock[tenant] = {
        "eval_protocol_sha256": _sha256_file(Path(__file__)),
        "split_sha256": _sha256_file(split_path),
        "split_path": str(split_path.relative_to(LAB_ROOT)),
        "locked_at": datetime.now(timezone.utc).isoformat(),
    }
    lock_path.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def verify_lock(tenant: str) -> bool:
    """L0 — her round basinda cagrilir (preflight.py). eval_protocol.py VEYA
    split JSON degistiyse False doner (round GECERSIZ)."""
    lock_path = STATE_DIR / "eval_lock.json"
    if not lock_path.exists():
        return False
    lock = json.loads(lock_path.read_text(encoding="utf-8")).get(tenant)
    if not lock:
        return False
    split_path = LAB_ROOT / lock["split_path"]
    if not split_path.exists():
        return False
    return (_sha256_file(Path(__file__)) == lock["eval_protocol_sha256"]
            and _sha256_file(split_path) == lock["split_sha256"])


def load_split(tenant: str) -> dict:
    split_path = STATE_DIR / f"split_{tenant.lower()}.json"
    if not split_path.exists():
        raise FileNotFoundError(f"split yok: {split_path} — once make_split() calistir")
    return json.loads(split_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Diebold-Mariano testi (paired, HAC/Newey-West varyans, Harvey-Leybourne-Newbold
# kucuk-orneklem duzeltmesi) — L9: naif t-test YASAK.
# ---------------------------------------------------------------------------

def _hac_long_run_variance(d: np.ndarray, max_lag: int | None = None) -> float:
    """Newey-West HAC uzun-donem varyans tahmini, Bartlett cekirdegi."""
    T = len(d)
    if max_lag is None:
        max_lag = max(1, int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0))))
    max_lag = min(max_lag, T - 1)
    d_c = d - d.mean()
    gamma0 = float(np.dot(d_c, d_c) / T)
    v = gamma0
    for k in range(1, max_lag + 1):
        w_k = 1.0 - k / (max_lag + 1.0)
        gamma_k = float(np.dot(d_c[k:], d_c[:-k]) / T)
        v += 2.0 * w_k * gamma_k
    return v


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, h: int = 1,
                     max_lag: int | None = None) -> dict:
    """Paired DM testi: H0 = a ve b'nin beklenen kaybi ESIT.
    d_t = loss_a_t - loss_b_t; negatif ortalama -> a, b'den DAHA IYI (kayip dusuk).
    Kucuk-orneklem (Harvey/Leybourne/Newbold 1997) duzeltmesi uygulanir — T kucuk
    oldugunda (bugunku fold sayimiz gibi) asimptotik normal yaklasim iyimser kalir."""
    a = np.asarray(loss_a, dtype=float)
    b = np.asarray(loss_b, dtype=float)
    if len(a) != len(b):
        raise ValueError("loss_a/loss_b ayni uzunlukta olmali (paired)")
    T = len(a)
    if T < 5:
        raise ValueError(f"DM testi icin en az 5 gozlem gerekir, {T} var")
    d = a - b
    d_bar = float(d.mean())
    long_run_var = _hac_long_run_variance(d, max_lag=max_lag)
    if long_run_var <= 0:
        return {"dm_stat": 0.0, "p_value": 1.0, "mean_diff": d_bar, "n": T, "note": "long_run_var<=0 (dejenere)"}

    dm_raw = d_bar / np.sqrt(long_run_var / T)
    # HLN kucuk-orneklem duzeltmesi
    hln_factor = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    dm_stat = dm_raw * hln_factor
    p_value = float(2 * (1 - stats.t.cdf(abs(dm_stat), df=T - 1)))
    return {
        "dm_stat": float(dm_stat), "p_value": p_value, "mean_diff": d_bar,
        "n": T, "a_better": bool(d_bar < 0 and p_value < 0.05),
        "b_better": bool(d_bar > 0 and p_value < 0.05),
    }


# ---------------------------------------------------------------------------
# blok-bootstrap SE (tau — Ladder gate esigi) — komsu-gun korelasyonunu hesaba katar
# ---------------------------------------------------------------------------

def block_bootstrap_se(series: np.ndarray, block_size: int | None = None,
                        n_boot: int = 2000, seed: int = 42) -> float:
    """Moving block bootstrap ile ortalamanin standart hatasi. Blok boyu
    verilmezse T^(1/3) kuralina yakin, komsu-gun korelasyonunu (hava/takvim
    ortak sinyali) kapsayacak kucuk bir varsayilan kullanilir."""
    x = np.asarray(series, dtype=float)
    T = len(x)
    if block_size is None:
        block_size = max(2, int(round(T ** (1.0 / 3.0))))
    block_size = min(block_size, T)
    rng = np.random.default_rng(seed)
    n_blocks_needed = int(np.ceil(T / block_size))
    max_start = T - block_size
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks_needed)
        sample = np.concatenate([x[s:s + block_size] for s in starts])[:T]
        boot_means[i] = sample.mean()
    return float(boot_means.std(ddof=1))


def compute_tau(tenant: str, baseline_col: str = "ENSEMBLE", horizon: str | None = None,
                 n_boot: int = 2000, seed: int = 42) -> dict:
    """Ladder gate esigi (tau) — kampanya basinda BIR KEZ hesaplanir, donar.
    Baseline modelin GATE dilimindeki origin-duzeyi MAPE serisinin blok-bootstrap
    SE'sidir. Gate JSON'a yazilir (`campaign/state/tau_<tenant>.json`)."""
    split = load_split(tenant)
    table = build_fold_table(tenant, horizon=horizon)
    gate_dates = set(pd.to_datetime(split["gate"]))
    baseline = table[(table["model"] == baseline_col) & (table["origin_date"].isin(gate_dates))]
    if len(baseline) < 5:
        raise ValueError(f"{tenant}: gate diliminde {baseline_col} icin yeterli origin yok ({len(baseline)})")
    tau = block_bootstrap_se(baseline["mape"].to_numpy(), n_boot=n_boot, seed=seed)
    result = {
        "tenant": tenant, "baseline_col": baseline_col, "horizon": horizon,
        "n_gate_origins": len(baseline), "tau": tau,
        "computed_at": datetime.now(timezone.utc).isoformat(),
        "frozen": True,
    }
    tau_path = STATE_DIR / f"tau_{tenant.lower()}.json"
    tau_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def load_tau(tenant: str) -> float:
    tau_path = STATE_DIR / f"tau_{tenant.lower()}.json"
    if not tau_path.exists():
        raise FileNotFoundError(f"tau yok: {tau_path} — once compute_tau() calistir")
    return json.loads(tau_path.read_text(encoding="utf-8"))["tau"]


# ---------------------------------------------------------------------------
# Ladder gate — kazanmadikca SESSIZ (adaptive-data-analysis korumasi)
# ---------------------------------------------------------------------------

def ladder_gate(candidate_mape: np.ndarray, best_mape: np.ndarray, tau: float) -> dict:
    """Aday, mevcut en-iyiyi GATE diliminde tau'dan fazla gecmedikce sonuc
    ACIKLANMAZ — sadece {"passed": False} doner (kesin sayi/DM istatistigi YOK,
    tekrar-deneme ile bilgi sizdirmayi onlemek icin). Gectiyse DM testiyle
    dogrulanir ve iyilesme miktari da rapor edilir."""
    delta = float(np.mean(best_mape) - np.mean(candidate_mape))  # pozitif = aday daha iyi
    if delta <= tau:
        return {"passed": False}
    dm = diebold_mariano(candidate_mape, best_mape)
    return {
        "passed": bool(dm.get("a_better", False)),
        "delta_mape": delta,
        "tau": tau,
        "dm_p_value": dm["p_value"],
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="eval_protocol.py smoke-test CLI")
    ap.add_argument("--tenant", required=True, choices=TENANTS)
    ap.add_argument("--make-split", action="store_true")
    ap.add_argument("--compute-tau", action="store_true")
    args = ap.parse_args()

    if args.make_split:
        s = make_split(args.tenant)
        print(f"[split] {args.tenant}: dev={len(s['dev'])} gate={len(s['gate'])} locked={len(s['locked'])} "
              f"(preliminary={s['preliminary']})")
    if args.compute_tau:
        t = compute_tau(args.tenant)
        print(f"[tau] {args.tenant}: tau={t['tau']:.4f} (n_gate={t['n_gate_origins']})")
