# Code recheck — v3.3

The recheck found and fixed the following issues. No author objective or optimization formula changed.

| Finding | Fix | Regression check |
|---|---|---|
| Reusing a report destination could leave old figures and condition reports after removing a condition. | Rebuild reserved plots/ and by_condition/ directories; display only current plots. | Generate a report, rerun with no records, and verify prior condition pages and plots are absent. |
| Direct and transfer results could enter the same plots, Pareto group or quality-matched comparison. | Add experiment type to these groups; include source/configuration labels in figures; split reviewer plots by source. | Two otherwise matched direct/transfer conditions remain separate, with independent Pareto flags and no cross-experiment quality match. |
| Report could use a saved clean judgment although the paired clean edit record was missing. | Require the paired clean edit record, consistent with the metric stage. | Remove the clean record and require a clear error. |
| IP2P launch scripts always used the default manifest. | Accept a custom shared manifest as the first argument, including paths with spaces. | Verify command dispatch for baseline, ablation, target controls and smoke. |

Protected/edit/metric/judgment input records are not deleted by report rebuilding. Old flat input layouts remain readable. Do not place manually created files in the reserved derived-output directories.

Open FLUX_DIRECT_AND_OUTPUT_LAYOUT.html for the current workflow. Exact test results are in TEST_RESULTS.md and docs/test_output.txt. GPU inference, pretrained FLUX behavior, memory fit and research outcomes are not established by CPU tests.
