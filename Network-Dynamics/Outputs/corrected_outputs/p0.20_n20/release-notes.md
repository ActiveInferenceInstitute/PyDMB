Corrected rerun of stages 2 to 6 on the committed simulation `simulation_results_p0.20_n20.json`. It replaces the analysis values in [`outputs-p0.20_n20`](https://github.com/ActiveInferenceInstitute/PyDMB/releases/tag/outputs-p0.20_n20), which stays available as history.

**Why:** the older code had wrong transfer entropy formulas, a low Kraskov estimate, wrong blanket sets in stages 3 to 5 and mixed units in stage 4. See #24 and #25.

| Stage | Mean over nodes or pairs | Older code | This release |
| --- | --- | --- | --- |
| 2 | Kraskov mutual information (nats) | 0.059 | 0.206 |
| 2 | Transfer entropy (nats) | 4.238 | 0.021 |
| 3 | Mutual information, node and blanket (bits) | 3.208 | 0.655 |
| 3 | Transfer entropy, blanket to node (nats) | 11.166 | 0.017 |
| 4 | Dysfunction index | 0.160 | 0.232 |
| 5 | Dysfunction index | 0.244 | 0.252 |

"Older code" means the code before #24, run on the same simulation. The table averages were computed separately with the same functions.

**Contents:** 475 files, listed with sizes and SHA-256 in `Network-Dynamics/Outputs/corrected_outputs/p0.20_n20/release-manifest.tsv`. Restore them with `scripts/fetch_release_assets.sh corrected_outputs/p0.20_n20`. Stage 1 plots are not repeated, because the simulation did not change. Nodes without neighbours have no blanket plots.

**Made with:** commit `3303912fff46c4f9b9f671460f4ddbef7d7d21ac`, `scripts/rerun_outputs.py`, Python 3.14.6 on Linux, seed 20261223.

**Known limits:** the pipeline is still marked scientifically unqualified. In stage 2, the bootstrap means and intervals for the Kraskov and binned estimates are biased upward; use the point estimates. Binned mutual information in stages 2 to 4 reads above zero even for unrelated series.
