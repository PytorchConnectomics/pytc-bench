Card schema v2 and split policy live in `src/pytc_bench/card.py`.
Generate volume metadata with `pytc-bench measure` from pinned sources.
For NISB, install the seven `pin-objects` blocks and their manifests next to the card before measuring.
Use `PYTC_BENCH_CARDS` for scratch overrides and `PYTC_BENCH_DATA` for scratch receipts.
Run real NISB and EMNeuron acceptance on cajal, CPU only, with `nice -n 19`.
Run `pytc-bench check` and `python -m pytest -q -rs`.
Set `PYTC_BENCH_REQUIRE_PARITY=1` for acceptance against the reference checkouts.
The slow tests take `PYTC_BENCH_SNEMI_ZIP` and `PYTC_BENCH_ZEBRAFINCH_DIR`.
