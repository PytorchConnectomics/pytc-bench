Card schema v2 and split policy live in `src/pytc_bench/card.py`.
Generate volume metadata with `pytc-bench measure` from pinned sources.
Run `pytc-bench check` and `python -m pytest -q -rs`.
Set `PYTC_BENCH_REQUIRE_PARITY=1` for acceptance against the reference checkouts.
The slow tests take `PYTC_BENCH_SNEMI_ZIP` and `PYTC_BENCH_ZEBRAFINCH_DIR`.
