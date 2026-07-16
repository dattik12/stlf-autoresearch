"""
Birim test: GDZChronosPipeline.get_median() dogru quantile index'i seciyor mu?
Faz 0.2 DoD: 3 farkli quantile_levels konfigurasyonu icin dogrulama.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from src.chronos_manager import GDZChronosPipeline

pipe = GDZChronosPipeline.__new__(GDZChronosPipeline)  # model/panel yuklemeden test et

# Her satir = saat, her kolon = quantile. Kolon degeri = quantile index'in kendisi
# (ornegin q_idx=1 ise o kolonun degeri hep 1 olmali), boylece hangi kolonun
# secildigini dogrudan okuyabiliyoruz.

cases = [
    ([0.5], 0),
    ([0.1, 0.5, 0.9], 1),
    ([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], 4),
]

for quantile_levels, expected_idx in cases:
    n_q = len(quantile_levels)
    pred = np.tile(np.arange(n_q), (5, 1)).astype(np.float64)  # (5, n_q)
    median = pipe.get_median(pred, quantile_levels=quantile_levels)
    assert np.all(median == expected_idx), (
        f"quantile_levels={quantile_levels}: beklenen index {expected_idx}, "
        f"alinan degerler {median}"
    )
    print(f"OK: quantile_levels={quantile_levels} -> q_idx={expected_idx}")

# 1D input degismeden donmeli
pred_1d = np.array([1.0, 2.0, 3.0])
assert np.array_equal(pipe.get_median(pred_1d), pred_1d)
print("OK: 1D input passthrough")

# quantile_levels verilmeden fallback (orta kolon) calismali
pred_9q = np.tile(np.arange(9), (5, 1)).astype(np.float64)
median_fallback = pipe.get_median(pred_9q)
assert np.all(median_fallback == 4), f"fallback beklenen 4, alinan {median_fallback}"
print("OK: fallback (orta kolon) quantile_levels=None ile")

print("\nTum testler gecti.")
