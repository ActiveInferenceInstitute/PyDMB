Corrected rerun of stages 2 to 6 on the committed simulation `simulation_results_p0.20_n20.json`. It replaces the analysis values in [`outputs-p0.20_n20`](https://github.com/ActiveInferenceInstitute/PyDMB/releases/tag/outputs-p0.20_n20), which stays available as history.

**Why:** the older code had wrong transfer entropy formulas, a low Kraskov estimate, wrong blanket sets in stages 3 to 5, mixed units in stage 4 and inflated bootstrap intervals in stage 2. See #24 to #27.

| Stage | Mean over nodes or pairs | Older code | This rerun |
| --- | --- | --- | --- |
| 2 | Kraskov mutual information (nats) | 0.059 | 0.206 |
| 2 | Transfer entropy (nats) | 4.238 | 0.021 |
| 3 | Mutual information, node and blanket (bits) | 3.208 | 0.655 |
| 3 | Transfer entropy, blanket to node (nats) | 11.166 | 0.017 |
| 4 | Dysfunction index | 0.160 | 0.232 |
| 5 | Dysfunction index | 0.244 | 0.252 |

"Older code" means the code before #24, run on the same simulation. The table averages were computed separately with the same functions.

**Every number is in the repository:** `Network-Dynamics/Outputs/corrected_outputs/p0.20_n20/results.tar.xz` holds all JSON results. The release adds the plots, 475 files in total, listed with sizes and SHA-256 in `release-manifest.tsv` beside it. Without the release, `scripts/rerun_outputs.py` makes the plots again.

Stage 1 plots are not repeated, because the simulation did not change. Nodes without neighbours have no blanket plots.

**Made with:** commit `881eefe0487db857b34d6c23c26e03b0825f134c`, `scripts/rerun_outputs.py`, Python 3.14.6 on Linux, seed 20261223.

**Known limits:** the pipeline is still marked scientifically unqualified. Stage 2 intervals show the spread of each estimator, not its bias, and are too narrow for these autocorrelated series. Its p-values compare repeated subsamples and are not evidence about the network. Binned mutual information in stages 2 to 4 reads above zero even for unrelated series.
