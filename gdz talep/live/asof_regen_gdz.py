"""asof_regen_gdz.py — F0.3 (2026-07-14): ADM `asof_regen.py`'nin sandbox
izolasyon deseninin GDZ portu.
====================================================================================
NEDEN: `backtest_walkforward_gdz.py` şu ana kadar GERÇEK `GDZ_MASTER.parquet`'i
in-place kesip GERÇEK model/output dosyalarının üzerine yazıyor, sonunda
`_backup()/_restore()` ile geri yüklüyordu — ADM'nin 2026-07-06 master.parquet
korupsiyon olayıyla BİREBİR AYNI risk deseni (bkz. ADM `asof_regen.py` docstring'i,
MODEL_AUDIT_VE_OPTIMIZASYON_PLANI_2026-07-13.md K3). Bu modül o deseni ADM'nin
kanıtlanmış sandbox yaklaşımıyla değiştirir: config_live_gdz niteliklerinin
(GERÇEK master/weather_fc/model/output yolları) bu script'in ömrü boyunca izole
bir `_asof_sandbox_gdz/` alt ağacına yönlendirilmesi — pipeline modülleri (03-06)
HER `regen_one()` çağrısında importlib ile taze exec edildiği için
`from config_live_gdz import X` satırları o an config_live_gdz üzerinde ne varsa
onu okur. Donmuş/salt-okunur kaynaklar (WEATHER_HISTORY_PARQUET, Chronos adapter)
HİÇ yönlendirilmez.

GDZ'ye ÖZGÜ farklar (ADM'den):
  - `GDZ_MASTER_PARQUET` LIVE_DIR altında DEĞİL (`GDZ_ROOT/Input/`) — DELIVERY_ROOT
    gibi özel-durum olarak sabit bir sandbox alt klasörüne yönlendirilir.
  - `WEATHER_HISTORY_PARQUET`/`WEATHER_FC_PARQUET` de GDZ_ROOT/Output altında ama
    bu ikisi regen_one() tarafından HİÇ YAZILMIYOR (okunan tek şey
    WEATHER_HISTORY_PARQUET, salt-okunur; yazılan dosya `DATA_DIR/weather_fc_live.parquet`
    — DATA_DIR redirect'i zaten kapsıyor) — ayrıca yönlendirmeye gerek yok.
  - Model dosyaları (`MODEL_XGB_PATH` vb.) config_live_gdz.py'de MODÜL-SEVİYESİNDE
    (import anında) hesaplanıyor VE pipeline `04_predict_48h.py` bunları DOĞRUDAN
    config'ten import ediyor (ADM'nin FEATURE_MATRIX_PATH gibi pipeline-içi yerel
    yeniden hesaplama deseni GDZ'de model yolları için YOK) — bu yüzden
    `_REDIRECT_ATTRS`'a AÇIKÇA eklenmeleri ŞART, yoksa canlı GDZ modelleri
    backtest sırasında sessizce üzerine yazılır.
  - `write_forecast_log()`'a F0.3 ile eklenen `postproc_path`/`source` parametreleri
    (bkz. src/forecast_logger.py) kullanılır — sandbox'taki postprocessed_predictions.parquet
    kopyasından okunur, canlı DATA_DIR'daki (muhtemelen bayat/ilgisiz) dosyadan DEĞİL.

Kullanım (doğrudan, tek origin test):
    python asof_regen_gdz.py 2026-07-08
"""
from __future__ import annotations
import sys
import shutil
import time
import importlib.util
from pathlib import Path
import pandas as pd
import numpy as np

LIVE_DIR = Path(__file__).parent
sys.path.insert(0, str(LIVE_DIR)); sys.path.insert(0, str(LIVE_DIR / "src"))
import config_live_gdz as C

SANDBOX = LIVE_DIR / "data" / "_asof_sandbox_gdz"   # git-ignored, tek kullanımlık izole alan


def _rmtree_retry(path: Path, attempts: int = 8, delay_s: float = 1.5) -> None:
    """bkz. adm live/asof_regen.py:_rmtree_retry — OneDrive senkron kilidi aynı
    riski burada da taşıyor (bu klasör de OneDrive-senkronlu). Best-effort:
    tüm denemeler başarısız olursa uyarı basıp devam eder (sandbox tek-kullanımlık,
    kalıntı zararsız)."""
    last_err: OSError | None = None
    for i in range(attempts):
        try:
            shutil.rmtree(path)
            return
        except OSError as e:
            last_err = e
            time.sleep(delay_s * (i + 1))
    print(f"     [uyari] sandbox temizligi basarisiz (OneDrive kilidi olasi), devam ediliyor: {last_err}")


# Regen sırasında YAZILAN (mutasyona uğrayan) nitelikler — sandbox'a yönlendirilir.
# GDZ_MASTER_PARQUET ve DELIVERY_ROOT özel-durum (LIVE_DIR altında değil).
_REDIRECT_ATTRS = [
    "DATA_DIR",
    "MODELS_DIR", "MODEL_LGBM_PATH", "MODEL_CAT_PATH", "MODEL_XGB_PATH",
    "MODEL_STACKER_T1_PATH", "MODEL_STACKER_T2_PATH",
    "OUTPUT_DIR", "ARCHIVE_DIR",
]

_originals: dict[str, Path] = {}


def _sandbox_path(real_path: Path) -> Path:
    rel = Path(real_path).relative_to(C.LIVE_DIR)
    return SANDBOX / rel


def _enter_sandbox() -> None:
    """config_live_gdz niteliklerini sandbox yollarına yönlendirir — ADM
    `asof_regen.py:_enter_sandbox` ile aynı desen, GDZ'nin LIVE_DIR-dışı özel
    yollarıyla (GDZ_MASTER_PARQUET, DELIVERY_ROOT) genişletilmiş."""
    if SANDBOX.exists():
        _rmtree_retry(SANDBOX)
    for d in ["data/weather_cache", "models", "output/archive", "Input"]:
        (SANDBOX / d).mkdir(parents=True, exist_ok=True)

    for name in _REDIRECT_ATTRS:
        real = getattr(C, name)
        _originals[name] = real
        sandboxed = _sandbox_path(real)
        sandboxed.parent.mkdir(parents=True, exist_ok=True)
        setattr(C, name, sandboxed)

    # Özel durumlar (LIVE_DIR altında değil):
    for name, sub in [("GDZ_MASTER_PARQUET", Path("Input") / "GDZ_MASTER.parquet"),
                       ("DELIVERY_ROOT", Path("delivery"))]:
        real = getattr(C, name)
        _originals[name] = real
        sandboxed = SANDBOX / sub
        sandboxed.parent.mkdir(parents=True, exist_ok=True)
        setattr(C, name, sandboxed)


def _exit_sandbox() -> None:
    for name, real in _originals.items():
        setattr(C, name, real)
    _originals.clear()


def _horizon_for(target_date: str) -> tuple[str, list[pd.Timestamp]]:
    """GDZ pipeline: origin = son actual, 48h prediction origin+1'den başlar.
    T1 origin_day+1'i, T2 origin_day+2'yi kapsar. last_actual = target_date-1,
    T2'nin target_date'i kapsamasını garantiler. (backtest_walkforward_gdz.py'den
    değişmeden taşındı.)"""
    tgt = pd.Timestamp(target_date)
    last_actual = (tgt - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    ld = pd.Timestamp(last_actual)
    horizon_dates = [ld + pd.Timedelta(days=d) for d in range(1, 4)]
    return last_actual, horizon_dates


def _build_synth_fc(horizon_dates: list[pd.Timestamp], weather_history_path: Path) -> pd.DataFrame:
    """GERÇEKLEŞEN (weather_history reanalysis) havadan perfect-prog sentetik
    forecast — backtest_walkforward_gdz.py'den değişmeden taşındı."""
    wh = pd.read_parquet(weather_history_path)  # DatetimeIndex
    idx = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in horizon_dates for h in range(24)])
    common_cols = wh.columns.tolist()
    exist = wh.reindex(idx)
    for c in common_cols:
        exist[c] = exist[c].interpolate(limit_direction="both")
    return exist


def regen_one(target_date: str) -> dict:
    """Tek gün, tam sandbox izolasyonlu. GERÇEK GDZ_MASTER.parquet/model/output
    dosyaları bu fonksiyon çalışırken ASLA açılıp üzerine yazılmaz."""
    last_actual, horizon = _horizon_for(target_date)
    print(f"\n=== GDZ REGEN {target_date}  (last_actual<={last_actual}) ===")

    real_master_path = C.GDZ_MASTER_PARQUET
    real_weather_history_path = C.WEATHER_HISTORY_PARQUET  # salt-okunur, yönlendirilmez
    real_output_dir = C.OUTPUT_DIR

    master = pd.read_parquet(real_master_path)
    master["Tarih"] = pd.to_datetime(master["Tarih"])
    trunc = master[master["Tarih"] <= pd.Timestamp(last_actual)].copy()
    print(f"     master kesildi: {len(trunc)} satir (son {trunc['Tarih'].max().date()})")

    synth = _build_synth_fc(horizon, real_weather_history_path)
    print(f"     synth weather_fc: {len(synth)} satir")

    models_out = None
    _enter_sandbox()
    try:
        trunc.to_parquet(C.GDZ_MASTER_PARQUET, index=False)
        weather_fc_live = C.DATA_DIR / "weather_fc_live.parquet"
        weather_fc_live.parent.mkdir(parents=True, exist_ok=True)
        synth.to_parquet(weather_fc_live, index=True)

        for modname in ["03_build_features", "04_predict_48h", "05_postprocess", "06_deliver"]:
            # Pipeline adımları gdz/src'yi sys.path'e ekliyor, bu live/src'yi
            # gölgeliyor — her fresh-exec'te live/src'yi öne al (mevcut
            # backtest_walkforward_gdz.py'deki ayni duzeltme).
            sys.path.insert(0, str(LIVE_DIR / "src"))
            spec = importlib.util.spec_from_file_location(f"p{modname}", str(LIVE_DIR / "pipeline" / f"{modname}.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if modname == "06_deliver":
                res = mod.run(target_date=target_date, issue_date=last_actual)
            else:
                res = mod.run()
            print(f"     [{modname}] ok")

        # sandbox ciktisini gercek output/'a *_REGEN olarak kopyala (ADM
        # asof_regen.py:regen_one ile ayni desen) — write_forecast_log() bu
        # kopyayi postproc_path ile okuyacak, canli/bayat dosyayi degil.
        from output_paths import dated_output_path

        sandbox_postproc = C.DATA_DIR / "postprocessed_predictions.parquet"
        models_out = dated_output_path(real_output_dir, target_date, f"{target_date}_models_REGEN.parquet", create=True)
        if sandbox_postproc.exists():
            shutil.copy2(str(sandbox_postproc), str(models_out))

    finally:
        _exit_sandbox()

    return {"target": target_date, "models_path": str(models_out) if models_out else None}


if __name__ == "__main__":
    targets = sys.argv[1:] or ["2026-07-08"]
    for t in targets:
        result = regen_one(t)
        print(result)
