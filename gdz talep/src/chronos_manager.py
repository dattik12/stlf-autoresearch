# -*- coding: utf-8 -*-
"""
GDZ Chronos-2 Manager
=====================
Model yükleme, predict wrapper, T+1/T+2 horizon ayrıştırma.
ADM'nin chronos_manager.py'sinden uyarlanmıştır.

Kullanım:
    pipe = GDZChronosPipeline(add_weather=True)
    pipe.load_model()
    pred_48h = pipe.predict_48h(origin_idx=70000)
    print(pipe.evaluate_horizon(pred_48h, actual_48h))
"""

import os
import sys
import numpy as np
import pandas as pd
from typing import Optional

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from config import (
    RAW_TARGET_COL, PARQUET_CACHE, WARMUP_PERIOD,
    CHRONOS_CONTEXT_LENGTH, CHRONOS_USE_COVARIATES,
)


class GDZChronosPipeline:
    """GDZ için Chronos-2 pipeline wrapper."""

    def __init__(
        self,
        model_id: str = "amazon/chronos-2",
        add_weather: bool = False,
        context_length: int = 2048,
        use_covariates: bool = True,
        add_yearly_covariates: bool = False,
        adapter_path: Optional[str] = None,
        device_map: Optional[str] = None,
    ):
        self.model_id = model_id
        self.add_weather = add_weather
        self.context_length = context_length
        self.use_covariates = use_covariates
        self.add_yearly_covariates = add_yearly_covariates
        self.adapter_path = adapter_path
        self._pipeline = None

        if device_map is None:
            try:
                import torch
                self.device_map = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self.device_map = "cpu"
        else:
            self.device_map = device_map

        self._panel = None
        self._target_col = RAW_TARGET_COL

    @property
    def pipeline(self):
        if self._pipeline is None:
            self._load()
        return self._pipeline

    @property
    def panel(self):
        if self._panel is None:
            self._build_panel()
        return self._panel

    def _load(self):
        """Chronos-2 modelini yükle."""
        import torch
        from chronos import BaseChronosPipeline

        torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        print(f"[Chronos] Yükleniyor: {self.model_id}")
        print(f"[Chronos] Device: {self.device_map} | dtype: {torch_dtype}")
        print(f"[Chronos] Context: {self.context_length}h | Covariates: {self.use_covariates}")

        self._pipeline = BaseChronosPipeline.from_pretrained(
            self.model_id,
            device_map=self.device_map,
            torch_dtype=torch_dtype,
        )
        print(f"[Chronos] Model loaded: {self.model_id}")

        # LoRA adaptor (ADM referans projesindeki chronos_manager.py'den port
        # edildi - turkforecast-fm-chronos2-lora-v1 / Model/chronos_lora_turkforecast,
        # ADM/Aydem verisi uzerinde egitilmis. GDZ tamamen farkli sirket/bolge/
        # covariate semasi kullandigi icin dogrudan aktarim GARANTI DEGIL -
        # izole pilot ile dogrulanmadan production'a alinmamali (bkz. plan).
        if self.adapter_path and os.path.isdir(self.adapter_path):
            cfg = os.path.join(self.adapter_path, "adapter_config.json")
            if os.path.isfile(cfg):
                from peft import PeftModel
                print(f"[Chronos] LoRA adaptor yukleniyor: {self.adapter_path}")
                self._pipeline.model = PeftModel.from_pretrained(self._pipeline.model, self.adapter_path)
            else:
                print(f"[Chronos] UYARI: adapter_config.json yok, taban model kullaniliyor: {self.adapter_path}")

    def _build_panel(self):
        """GDZ_PREPARED.parquet'i yükle + kovaryat panelini hazırla."""
        from build_dataset import GDZDataPreparator

        if not os.path.exists(PARQUET_CACHE):
            print(f"[Chronos] Veri seti bulunamadı, build ediliyor...")
            prep = GDZDataPreparator(add_weather=self.add_weather)
            df = prep.run_full_pipeline()
            prep.save()
        else:
            print(f"[Chronos] Veri yükleniyor: {PARQUET_CACHE}")
            df = pd.read_parquet(PARQUET_CACHE)

        from chronos_bridge import prepare_panel_for_chronos
        self._panel = prepare_panel_for_chronos(
            df, target_col=self._target_col, add_yearly_covariates=self.add_yearly_covariates,
        )
        print(f"[Chronos] Panel hazir: {self._panel.shape}")

    def predict_48h(
        self,
        origin_idx: Optional[int] = None,
        context_df: Optional[pd.DataFrame] = None,
        future_df: Optional[pd.DataFrame] = None,
        quantile_levels: list = None,
    ) -> np.ndarray:
        """
        48 saatlik tahmin üret.
        Returns: (48, 9) array — 48 hour × 9 quantile [0.1, 0.2, ..., 0.9]
        """
        if quantile_levels is None:
            quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

        if context_df is None or future_df is None:
            if origin_idx is None:
                origin_idx = len(self.panel) - 48
            from chronos_bridge import slice_for_prediction
            context_df, future_df = slice_for_prediction(
                self.panel,
                origin_idx=origin_idx,
                prediction_length=48,
                context_length=self.context_length,
                add_yearly_covariates=self.add_yearly_covariates,
            )

        _future = future_df if self.use_covariates else None

        print(f"[Chronos] Predict 48h | context: {len(context_df)} | future: {len(future_df) if _future is not None else 'none'}")
        print(f"[Chronos] Covariates: {list(context_df.columns[:5])}...")

        if hasattr(self.pipeline, 'predict_df'):
            pred_df = self.pipeline.predict_df(
                context_df,
                future_df=_future,
                prediction_length=48,
                quantile_levels=quantile_levels,
                id_column="unique_id",
                timestamp_column="ds",
                target="y",
                validate_inputs=False,
            )
            # Parse output. Chronos-2 predict_df her zaman bir "predictions"
            # (tekil nokta tahmini) kolonu döndürüyor, quantile_levels
            # istenmiş olsa bile — bu yüzden asıl quantile kolonlarını
            # ("0.1".."0.9") önce kontrol etmek şart, yoksa hep "predictions"
            # seçilip gerçek quantile'lar sessizce atlanır.
            q_cols = [str(q) for q in quantile_levels]
            if all(c in pred_df.columns for c in q_cols):
                vals = pred_df[q_cols].values
            elif "predictions" in pred_df.columns:
                vals = pred_df["predictions"].values
            elif "0.5" in pred_df.columns:
                vals = pred_df["0.5"].values.reshape(-1, 1)
            else:
                vals = pred_df.values
        else:
            # Fallback: predict_quantiles
            ctx_array = context_df["y"].values.astype(np.float32)
            quantiles, _ = self.pipeline.predict_quantiles(
                inputs=[ctx_array],
                prediction_length=48,
                quantile_levels=quantile_levels,
            )
            vals = quantiles[0]  # (48, 9)

        vals = np.asarray(vals, dtype=np.float64)
        if vals.ndim == 1:
            vals = vals.reshape(-1, 1)

        # (48, n_quantiles)
        expected_rows = 48
        if vals.shape[0] < expected_rows:
            raise RuntimeError(f"Chronos output {vals.shape[0]} < {expected_rows}")
        return vals[:expected_rows]

    def predict_48h_recursive(
        self,
        origin_idx: int,
        quantile_levels: list = None,
    ) -> np.ndarray:
        """Recursive T+2 stratejisi (ADM referans projesi recursive_evaluator.py'den
        uyarlandı, orada 'non-recursive'e karşı A/B'de kazanan strateji): T1
        önce normal sekilde tahmin edilir; panelin bir KOPYASINDA T1
        pozisyonlarındaki gerçek 'y' bu tahminle değiştirilir, ardından
        y_Lag24h / Mean_Last_3Days_Same_Hour bu güncellenmiş y'den yeniden
        hesaplanır (aksi halde bu kovaryatlar T2 için hâlâ gerçek/bilinmeyen
        değerlere dayanırdı - leakage). T2, bu genişletilmiş context ile
        (context artık T1'in TAHMİNİNİ de kapsıyor) ayrı bir forward pass'te
        tahmin edilir.
        Returns: (48, n_quantiles) - ilk 24 satır T1 (non-recursive), son 24
        satır T2 (recursive).
        """
        if quantile_levels is None:
            quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

        pred_48h_direct = self.predict_48h(origin_idx=origin_idx, quantile_levels=quantile_levels)
        pred_t1 = pred_48h_direct[:24]
        t1_median = self.get_median(pred_t1, quantile_levels)

        panel_rec = self.panel.copy()
        y_col = panel_rec.columns.get_loc('y')
        panel_rec.iloc[origin_idx: origin_idx + 24, y_col] = t1_median
        panel_rec['y_Lag24h'] = panel_rec['y'].shift(24)
        panel_rec['Mean_Last_3Days_Same_Hour'] = (
            (panel_rec['y'].shift(24) + panel_rec['y'].shift(48) + panel_rec['y'].shift(72)) / 3.0
        )
        panel_rec = panel_rec.fillna(0)

        from chronos_bridge import slice_for_prediction
        ctx_df2, fut_df2 = slice_for_prediction(
            panel_rec, origin_idx=origin_idx + 24, prediction_length=24,
            context_length=self.context_length,
        )
        _future2 = fut_df2 if self.use_covariates else None

        pred_df2 = self.pipeline.predict_df(
            ctx_df2, future_df=_future2, prediction_length=24,
            quantile_levels=quantile_levels, id_column="unique_id",
            timestamp_column="ds", target="y", validate_inputs=False,
        )
        q_cols = [str(q) for q in quantile_levels]
        if all(c in pred_df2.columns for c in q_cols):
            vals2 = pred_df2[q_cols].values
        elif "predictions" in pred_df2.columns:
            vals2 = pred_df2["predictions"].values
        elif "0.5" in pred_df2.columns:
            vals2 = pred_df2["0.5"].values.reshape(-1, 1)
        else:
            vals2 = pred_df2.values
        vals2 = np.asarray(vals2, dtype=np.float64)
        if vals2.ndim == 1:
            vals2 = vals2.reshape(-1, 1)
        vals2 = vals2[:24]

        if pred_t1.shape[1] != vals2.shape[1]:
            n = min(pred_t1.shape[1], vals2.shape[1])
            pred_t1 = pred_t1[:, :n]
            vals2 = vals2[:, :n]

        return np.concatenate([pred_t1, vals2], axis=0)

    def split_horizons(self, pred_48h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        T+1:T+24 ve T+25:T+48 horizon'larına ayır.
        Returns: (t1_pred, t2_pred) her biri (24, n_quantiles)
        """
        if pred_48h.shape[0] != 48:
            raise ValueError(f"Expected 48 rows, got {pred_48h.shape[0]}")
        return pred_48h[:24], pred_48h[24:]

    def get_median(self, pred: np.ndarray, quantile_levels: list = None) -> np.ndarray:
        """Quantile matrix'inden median (0.5 quantile) çıkar."""
        if pred.ndim == 1:
            return pred
        if quantile_levels is not None and 0.5 in quantile_levels:
            q_idx = quantile_levels.index(0.5)
            return pred[:, q_idx]
        # fallback: orta kolon
        return pred[:, pred.shape[1] // 2]

    def evaluate_horizon(
        self,
        pred_48h: np.ndarray,
        actual_48h: np.ndarray,
        quantile_levels: list = None,
    ) -> dict:
        """T+1 ve T+2 MAE/RMSE hesapla."""
        t1_pred, t2_pred = self.split_horizons(pred_48h)
        t1_actual = actual_48h[:24]
        t2_actual = actual_48h[24:]

        t1_median = self.get_median(t1_pred, quantile_levels)
        t2_median = self.get_median(t2_pred, quantile_levels)

        from sklearn.metrics import mean_absolute_error, mean_squared_error

        mae_t1 = mean_absolute_error(t1_actual, t1_median)
        mae_t2 = mean_absolute_error(t2_actual, t2_median)
        rmse_t1 = np.sqrt(mean_squared_error(t1_actual, t1_median))
        rmse_t2 = np.sqrt(mean_squared_error(t2_actual, t2_median))

        return {
            "T1_MAE": float(mae_t1),
            "T2_MAE": float(mae_t2),
            "T1_RMSE": float(rmse_t1),
            "T2_RMSE": float(rmse_t2),
            "T1_MAPE": float(np.mean(np.abs((t1_actual - t1_median) / (t1_actual + 1e-6)) * 100)),
            "T2_MAPE": float(np.mean(np.abs((t2_actual - t2_median) / (t2_actual + 1e-6)) * 100)),
        }

    def backtest(
        self,
        n_folds: int = 10,
        stride: int = 48,
        quantile_levels: list = None,
    ) -> pd.DataFrame:
        """
        Rolling origin backtest.
        Her fold: origin_idx'den 48h tahmin → actuals ile karşılaştır.
        Returns: DataFrame with T1/T2 MAE per fold.
        """
        results = []
        max_idx = len(self.panel) - 48

        for fold in range(n_folds):
            origin_idx = max_idx - fold * stride
            if origin_idx < WARMUP_PERIOD:
                break

            try:
                pred_48h = self.predict_48h(origin_idx=origin_idx, quantile_levels=quantile_levels)
                actual_48h = self.panel["y"].iloc[origin_idx: origin_idx + 48].values.astype(np.float64)

                metrics = self.evaluate_horizon(pred_48h, actual_48h, quantile_levels=quantile_levels)
                metrics["fold"] = fold
                metrics["origin"] = self.panel.index[origin_idx]
                results.append(metrics)

                if fold % 5 == 0:
                    print(f"  Fold {fold}: T1_MAE={metrics['T1_MAE']:.1f} T2_MAE={metrics['T2_MAE']:.1f}")
            except Exception as e:
                print(f"  Fold {fold}: ERROR - {e}")
                continue

        df_results = pd.DataFrame(results)
        if len(df_results) > 0:
            print(f"\n[Chronos] Backtest {len(df_results)} fold")
            print(f"  T1 MAE: {df_results['T1_MAE'].mean():.1f} ± {df_results['T1_MAE'].std():.1f}")
            print(f"  T2 MAE: {df_results['T2_MAE'].mean():.1f} ± {df_results['T2_MAE'].std():.1f}  ★FOKUS")

        return df_results


# ============================================================================
# CLI
# ============================================================================
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='GDZ Chronos-2 Test')
    parser.add_argument('--weather', action='store_true', help='Hava durumu ekle')
    parser.add_argument('--folds', type=int, default=5, help='Backtest fold sayisi')
    parser.add_argument('--model', type=str, default="amazon/chronos-2",
                        help='Model ID')
    args = parser.parse_args()

    print("=" * 70)
    print("GDZ CHRONOS-2 TEST")
    print("=" * 70)
    print(f"Model: {args.model}")
    print(f"Weather: {args.weather}")
    print(f"Backtest folds: {args.folds}")

    pipe = GDZChronosPipeline(
        model_id=args.model,
        add_weather=args.weather,
        use_covariates=True,
    )

    print("\n>>> COVARIATE MODE TEST <<<")
    results = pipe.backtest(n_folds=min(args.folds, 10), stride=48)
    if len(results) > 0:
        print(f"\n=== ORTALAMA ===")
        for col in results.columns:
            if col in ["fold", "origin"]:
                continue
            print(f"  {col}: {results[col].mean():.2f}")

    # Covariates OFF comparison
    print("\n>>> NO-COVARIATE MODE TEST <<<")
    pipe_nocov = GDZChronosPipeline(
        model_id=args.model,
        add_weather=args.weather,
        use_covariates=False,
    )
    results_nc = pipe_nocov.backtest(n_folds=min(args.folds, 5), stride=48)
    if len(results_nc) > 0:
        print(f"\n=== ORTALAMA (No Cov) ===")
        for col in results_nc.columns:
            if col in ["fold", "origin"]:
                continue
            print(f"  {col}: {results_nc[col].mean():.2f}")

        # Comparison
        if "T2_MAE" in results.columns and "T2_MAE" in results_nc.columns:
            impr = (results_nc["T2_MAE"].mean() - results["T2_MAE"].mean())
            pct = impr / results_nc["T2_MAE"].mean() * 100
            print(f"\n  Kovaryat kazanci T2: {impr:.1f} MWh ({pct:+.1f}%)")
