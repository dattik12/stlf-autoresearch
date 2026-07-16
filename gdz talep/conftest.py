# test_backtest.py / test_chronos.py / test_cov_comparison.py "test_" adiyla
# baslar ama gercek pytest testi degildir: def test_*() fonksiyonu/assert yok,
# modul seviyesinde agir Chronos-2 backtest/karsilastirma calistiran elle
# calistirilan arastirma scriptleridir (bkz. `python <dosya>.py`). pytest'in
# bunlari yanlislikla toplayip calistirmasini (chronos_bridge import hatasi +
# gereksiz agir GPU/CPU yuku) engellemek icin toplama disi birakiliyor.
collect_ignore = [
    "test_backtest.py",
    "test_chronos.py",
    "test_cov_comparison.py",
]
