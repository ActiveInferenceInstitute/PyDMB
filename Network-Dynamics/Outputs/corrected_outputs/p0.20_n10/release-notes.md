Corrected rerun of stages 2 to 6 on the committed simulation `simulation_results_p0.20_n10.json`. It replaces the analysis values in [`outputs-p0.20_n10`](https://github.com/ActiveInferenceInstitute/PyDMB/releases/tag/outputs-p0.20_n10), which stays available as history.

**Why:** the older code had wrong transfer entropy formulas, a low Kraskov estimate, wrong blanket sets in stages 3 to 5 and mixed units in stage 4. See #24 and #25.

| Stage | Mean over nodes or pairs | Older code | This release |
| --- | --- | --- | --- |
| 2 | Kraskov mutual information (nats) | 0.184 | 0.387 |
| 2 | Transfer entropy (nats) | 4.116 | 0.030 |
| 3 | Mutual information, node and blanket (bits) | 3.221 | 0.460 |
| 3 | Transfer entropy, blanket to node (nats) | 11.166 | 0.012 |
| 4 | Dysfunction index | 0.148 | 0.214 |
| 5 | Dysfunction index | 0.162 | 0.305 |

"Older code" means the code before #24, run on the same simulation. The table averages were computed separately with the same functions.

**Contents:** 286 files, listed with sizes and SHA-256 in `Network-Dynamics/Outputs/corrected_outputs/p0.20_n10/release-manifest.tsv`. Restore them with `scripts/fetch_release_assets.sh corrected_outputs/p0.20_n10`. Stage 1 plots are not repeated, because the simulation did not change. Nodes without neighbours have no blanket plots.

**Made with:** commit `3303912fff46c4f9b9f671460f4ddbef7d7d21ac`, `scripts/rerun_outputs.py`, Python 3.14.6 on Linux, seed 20261223.

**Known limits:** the pipeline is still marked scientifically unqualified. In stage 2, the bootstrap means and intervals for the Kraskov and binned estimates are biased upward; use the point estimates. Binned mutual information in stages 2 to 4 reads above zero even for unrelated series.
