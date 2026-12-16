# Run provenance

- Frozen protocol and implementation commit: `54e08a9cd13f88c9508a000e0c9600a8ae5a0f95`.
- Full run after publishing that commit on a branch: Python 3.12.16,
  NumPy 2.5.5, MuJoCo 3.3.7, OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1.
- Tests: 23 passed before full evaluation. No evaluation outcomes were used
  to tune the gate, training, or holdout design.
- 54,000 unique (regime, noise, seed, context, mode, horizon) keys;
  10,800 rows in each compressed regime file. The runner produces an
  aggregate `rows.csv.gz`; the archived file was partitioned by regime without
  changing any row values, then compressed deterministically using mtime=0.
- [report.json](report.json) records configuration, threshold per seed, all
  summary cells and three paired comparisons. [summary.csv](summary.csv)
  is the machine-readable cell table. `SHA256SUMS` covers the raw
  partitions, summary and report. Check with `sha256sum -c SHA256SUMS`.
- Interval is conditional on the three fitted model seeds and defined
  evaluation regimes. Contexts are matched across regimes and noise; the
  interval resamples 100 context IDs as blocks, not individual rows.
- The model-guided proxy removes simulator activation labels but retains
  known nominal first-order filter structure/time constants and command
  history. This does not demonstrate novelty relative to broader online
  system identification or adaptive control literature.
