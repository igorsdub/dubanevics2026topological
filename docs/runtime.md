# Measured run time

One clean-room run of release v1.0.2 on 2026-11-27: MacBook (Apple M2, 8 cores, 16 GB RAM, macOS), uv 0.11.28, just 1.59.0, 8 bootstrap workers. Peak memory was 6.5 GB over the whole compute run. Times are wall-clock from the run logs.

| Step | Recipe | Wall time |
| --- | --- | --- |
| Environment | `uv sync --locked` | 9 s |
| Smoke test | `just toy` | 39 s |
| Download (2.9 GB, network-dependent) | `just fetch-papkou2023` | 35 min |
| Raw conversion | `just make-raw` | 1 min |
| barseqfit export (R 4.1.3) | `just barseq-export` (now `just barseqfit-export`) | 3 min |
| Growth rates, classification, probability scans | (inside `just all`) | 5 min |
| Graph comparisons (default and four variants) | (inside `just all`) | 21 min |
| Landscape products | (inside `just all`) | 7.5 min |
| Bootstrap, Topographer-FDR graph (98,131 vertices, 135 peaks; 10,000 draws) | `just bootstrap-smoothed-tree` | 2 h 32 min (observed draws 51 min at 3.3 draws/s, flat-landscape draws 1 h 40 min at 1.7 draws/s) |
| Bootstrap, Papkou-FDR graph (118,125 vertices, 242 peaks; 10,000 draws) | `just bootstrap-smoothed-tree-by "threshold=published_fdr=by_q=0.05"` | 2 h 55 min (observed draws 41 min at 4.0 draws/s, flat-landscape draws 2 h 13 min at 1.3 draws/s) |
| Leaves, tree layouts, remaining products, tables | (inside `just all`) | about 25 min |
| Figures | `just figures` | 20 min |

## Totals

- A full run (`just all`, both bootstraps) takes about 7.5 hours including the download.
- A run with only the Topographer-FDR bootstrap takes about 4.5 hours including the download. `just all` has no such route: `compute` depends on `bootstrap-draws`, which always runs both bootstraps (`bootstrap-smoothed-tree` and `bootstrap-smoothed-tree-by`). To skip the Papkou-FDR bootstrap, run the recipes by hand. Whether the later stages and figures complete without it has not been checked.

## Notes

- The two bootstraps are 73% of the run. In each, the flat-landscape half dominates.
- `just figures` re-renders every figure on every call (no caching), about 20 min.
- An independent run on a 4-core, 16 GB Linux VM (x86_64) took 19 h 25 min for the compute stages, with a peak memory of 8.1 GB.
- The stages after the bootstraps were timed on a second pass in which earlier stages were cache hits, so "about 25 min" is approximate.
