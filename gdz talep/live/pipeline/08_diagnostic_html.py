"""
08_diagnostic_html.py — GDZ interaktif diagnostic (7 sekme, Chart.js)
Ince kabuk: GDZ kolonlarini kanonik isimlere map eder ve ADM'deki
ortak src/diagnostic_core.py motorunu cagirir. Boylece iki EDAS
birebir ayni sekme/mantik/render'i paylasir.

Pipeline sozlesmesi: run() -> dict. Standalone: python pipeline/08_diagnostic_html.py
"""
import sys, os, re, json
import pandas as pd, numpy as np
from pathlib import Path
from datetime import date, timedelta

GDZ = Path(__file__).parent.parent
ADM = GDZ.parent.parent / "adm live"
sys.path.insert(0, str(GDZ)); sys.path.insert(0, str(GDZ / "src"))
sys.path.insert(0, str(ADM / "src"))          # ortak diagnostic_core + output_paths
import config_live_gdz as C
import diagnostic_core as core
from diagnostic_support import load_hourly_performance, load_model_signals
from output_paths import dated_output_path, glob_output_files, resolve_output_file

TEMP = "IZMIR_Merkez_app_temp_actual"
GHI = "IZMIR_Merkez_GHI_W_m2"
CLOUD = "IZMIR_Merkez_cloud_actual"
WIND = "IZMIR_Merkez_wind_speed_actual"
EDAS = "GDZ"


def _mean_columns(frame, contains, excludes=()):
    columns = [c for c in frame.columns
               if all(token.lower() in c.lower() for token in contains)
               and not any(token.lower() in c.lower() for token in excludes)]
    return frame[columns].apply(pd.to_numeric, errors='coerce').mean(axis=1) if columns else pd.Series(np.nan, index=frame.index)


def _aggregate_weather(frame):
    out = pd.DataFrame(index=frame.index)
    out['temp'] = _mean_columns(frame, ('app_temp_actual',))
    out['ghi'] = _mean_columns(frame, ('GHI_W_m2',))
    out['cloud'] = _mean_columns(frame, ('cloud_actual',))
    out['humidity'] = _mean_columns(frame, ('humidity_actual',))
    out['wind'] = _mean_columns(frame, ('wind_speed_actual',), excludes=('gust',))
    out['precip'] = _mean_columns(frame, ('precip_actual',))
    return out


def run():
    # DELIVERY_ROOT ADM+GDZ ortak; GDZ dosya adi "GDZ_forecast_..." ile baslar
    # (bkz. config_live_gdz.OUTPUT_FILENAME_TEMPLATE) — ADM'nin "ADM_forecast_..."
    # dosyalariyla asla karismaz.
    fc_files = [f for f in glob_output_files(C.DELIVERY_ROOT, C.OUTPUT_FILENAME_TEMPLATE.format(date="*"))
                if '_REGEN' not in f.name]
    fc_date = None
    for p in sorted(fc_files, reverse=True):
        m = re.search(r'(\d{4}-\d{2}-\d{2})', p.name)
        if m: fc_date = m.group(1); break
    if not fc_date:
        print("HATA: GDZ forecast yok")
        return {"status": "error", "reason": "no forecast"}
    TODAY = date.fromisoformat(fc_date)
    print(f"[{EDAS}] Diagnostic: {fc_date}")

    # ── Master + hava gecmisi → kanonik merged ───────────────────────
    m = pd.read_parquet(C.GDZ_MASTER_PARQUET)
    m['Tarih'] = pd.to_datetime(m['Tarih'])
    m['dt'] = m['Tarih'].dt.normalize(); m['h'] = m['Tarih'].dt.hour
    wh = pd.read_parquet(C.WEATHER_HISTORY_PARQUET).reset_index()
    tscol = wh.columns[0]
    wh['dt'] = pd.to_datetime(wh[tscol]).dt.normalize(); wh['h'] = pd.to_datetime(wh[tscol]).dt.hour
    weather = _aggregate_weather(wh)
    weather['dt'] = wh['dt']; weather['h'] = wh['h'].astype(int)
    merged = m.merge(weather, on=['dt', 'h'], how='left')

    can = pd.DataFrame({
        'dt': merged['dt'], 'h': merged['h'].astype(int),
        'load': merged[C.GDZ_RAW_TARGET_COL], 'temp': merged['temp'],
        'ghi': merged['ghi'], 'cloud': merged['cloud'],
        'humidity': merged['humidity'], 'wind': merged['wind'],
        'precip': merged['precip'],
    })

    # ── Ozel gunler: GDZ master'inda yok → holidays lib ile turet ────
    try:
        import holidays
        hol = holidays.Turkey(years=range(2018, TODAY.year + 2))
        can['special'] = can['dt'].dt.date.map(lambda d: hol.get(d))
    except Exception as e:
        print(f"  holidays uyari: {e}")
    print(f"  Merged: {len(can)} satir")

    # ── FC ───────────────────────────────────────────────────────────
    fc = None
    fp = resolve_output_file(C.DELIVERY_ROOT, C.OUTPUT_FILENAME_TEMPLATE.format(date=fc_date))
    if fp.exists():
        try:
            fc = pd.read_excel(fp, sheet_name="Tahmin").set_index("Saat")["Tahmin_MWh"].reindex(range(24)).tolist()
        except Exception as e:
            print(f"  FC uyari: {e}")

    # ── FC hava ──────────────────────────────────────────────────────
    fc_wx = {}
    try:
        wfc = pd.read_parquet(C.DATA_DIR / "weather_fc_live.parquet").reset_index()
        ts = wfc.columns[0]
        wfc['dt'] = pd.to_datetime(wfc[ts]).dt.normalize(); wfc['h'] = pd.to_datetime(wfc[ts]).dt.hour
        tw = wfc[wfc['dt'] == pd.Timestamp(TODAY).normalize()].set_index('h').sort_index()
        if len(tw) > 12:
            aggregated = _aggregate_weather(tw).reindex(range(24))
            for key in ('temp', 'ghi', 'cloud', 'humidity', 'wind', 'precip'):
                if aggregated[key].notna().any():
                    fc_wx[key] = aggregated[key].tolist()
            if fc_wx: print(f"  WX FC: {len(tw)} saat")
    except Exception as e:
        print(f"  WX FC uyari: {e}")

    # ── Son gunler MAPE (teslim tahmin vs actuals_log) ───────────────
    last7 = []
    logdir = Path(os.environ.get('LOCALAPPDATA', '')) / 'gdz_live_logs' / 'actuals_log' / 'edas_id=GDZ'
    for i in range(1, 15):
        ds = str(TODAY - timedelta(days=i))
        fp = resolve_output_file(C.DELIVERY_ROOT, C.OUTPUT_FILENAME_TEMPLATE.format(date=ds))
        if not fp.exists(): continue
        try:
            pred = pd.read_excel(fp, sheet_name="Tahmin").set_index("Saat")["Tahmin_MWh"]
            ap = logdir / f"target_date={ds}.parquet"
            if ap.exists():
                a = pd.read_parquet(ap); a['h'] = pd.to_datetime(a['target_ts']).dt.hour
                av = a.dropna(subset=['y_actual']).groupby('h')['y_actual'].last()
            else:
                key = pd.Timestamp(ds).normalize()
                av = (can[can['dt'] == key].dropna(subset=['load'])
                      .groupby('h')['load'].last())
            c = pred.index.intersection(av.index)
            av2 = pd.to_numeric(av.reindex(c), errors='coerce').to_numpy(dtype=float)
            fv2 = pd.to_numeric(pred.reindex(c), errors='coerce').to_numpy(dtype=float)
            msk = (av2 > 0) & ~np.isnan(av2) & ~np.isnan(fv2)
            if msk.sum() > 12:
                last7.append([ds, round(float(np.mean(np.abs((av2[msk] - fv2[msk]) / av2[msk])) * 100), 2)])
        except Exception:
            pass
    last7.reverse()

    # ── Compute + render (ADM ile ayni motor) ────────────────────────
    model_signals = load_model_signals(C.FORECAST_LOG_DIR, EDAS, fc_date)
    hourly_performance = load_hourly_performance(
        C.FORECAST_LOG_DIR, C.ACTUALS_LOG_DIR, EDAS, fc_date,
    )
    data = core.compute(
        can, fc, fc_wx, fc_date, EDAS,
        model_signals=model_signals, hourly_performance=hourly_performance,
    )
    html = core.render(data, "GDZ STLF DIAGNOSTIC", last7=last7)
    OUT = dated_output_path(C.DELIVERY_ROOT, fc_date, f"diagnostic_gdz_{fc_date}.html", create=True)
    OUT.write_text(html, 'utf-8')
    DATA_OUT = dated_output_path(C.DELIVERY_ROOT, fc_date, f"diagnostic_gdz_{fc_date}.json", create=True)
    DATA_OUT.write_text(json.dumps({**data, "L7": last7}, ensure_ascii=False, indent=2), encoding="utf-8")
    rec_n = sum(1 for r in data['REC'] if r['exp'] is not None)
    print(f"SAVED: {OUT} ({len(html)} bytes) | CP={len(data['CP'])} SN={len(data['SN'])} REC={rec_n} L7={len(last7)}")
    return {"status": "ok", "file": str(OUT), "data_file": str(DATA_OUT), "date": fc_date,
            "cp": len(data['CP']), "rec": rec_n, "mape_days": len(last7)}


if __name__ == "__main__":
    run()
