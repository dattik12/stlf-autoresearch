"""
Faz 2 DoD - Leakage testi: T1/T2 feature setlerinde origin'den sonraki hicbir
timestamp'e referans olmadigini dogrular.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from config import PARQUET_CACHE
from src.gbdt_features import build_t1_dataset, build_t2_dataset, assert_leakage_free

df = pd.read_parquet(PARQUET_CACHE)

X1, y1 = build_t1_dataset(df)
X2, y2 = build_t2_dataset(df)

assert_leakage_free(list(X1.columns), min_safe_lag=24)
print(f"OK: T1 feature seti ({len(X1.columns)} kolon) min-lag>=24 kuralini geciyor.")

assert_leakage_free(list(X2.columns), min_safe_lag=48, allow_recursive=True)
print(f"OK: T2 feature seti ({len(X2.columns)} kolon) min-lag>=48 kuralini geciyor (recursive kolonlar haric).")

# Recursive substitution testi: T1 tahmini olarak sahte (rastgele) bir seri verip
# T2_RECURSIVE_LOAD_COLS'un GERCEKTEN degistigini dogrula.
from src.gbdt_features import apply_recursive_substitution, assert_recursive_substitution_applied
fake_t1_pred = pd.Series(df["GDZ_Dagitilan_Enerji_MWh"].mean(), index=df.index)
X2_after = apply_recursive_substitution(X2.tail(1000), df, fake_t1_pred)
assert_recursive_substitution_applied(X2.tail(1000), X2_after)
print("OK: apply_recursive_substitution T2_RECURSIVE_LOAD_COLS'un tamamini degistiriyor.")

# T2'de hic actual weather kolonu olmamali (forecast weather yok, Faz 2.5 bekliyor)
weather_leaks = [c for c in X2.columns if any(p in c for p in ["IZMIR_", "MANISA_", "GDZ_Mean_", "Temp_", "GHI", "HDD", "CDD"])]
assert not weather_leaks, f"T2 feature setinde actual hava kolonlari var (optimistik/leaky): {weather_leaks}"
print("OK: T2 feature setinde actual hava kolonu yok.")

print(f"\nT1 kolonlari: {list(X1.columns)}")
print(f"\nT2 kolonlari: {list(X2.columns)}")
print("\nTum leakage testleri gecti.")
