# v3.16 deep audit and validation

## Results
- 148 general CPU tests passed (66.63 s).
- 3 real pretrained perceptual-metric tests passed (43.41 s): all eight metrics; removal quality provenance; diagnostic metrics with a real small random VAE and a stub CLIP feature model.
- Author source SHA-256 manifest verified unchanged.
- Shell syntax and two-machine dispatch/resume/failure-stop tests passed.
- Code identity compatibility test passed; new retry/report metadata handling preserves valid scientific cache IDs.

## Fixes
1. Shared clean/original assets could remain corrupt on retries. Added atomic verified-copy restoration in generation, editing and removal; valid bytes remain untouched.
2. Image-backed success records missing required image/reference fields could be treated as cached. Such records are now invalid; the dedicated image-only removal cache remains supported.
3. Object metadata repair affected too broad a scope. It now matches the repaired unmasked import configurations and derived records, leaving other quality/masked configurations untouched.
4. Reviewer component tables omitted full/joint controls. They now include them.
5. Report asserted original epsilon results were verified without the original manuscript present. It now states that manuscript verification is required; current experiments remain 8/16.
6. Added machine1_resume.sh and machine2_ablations.sh with the frozen 70/15/15 cohort and clear phase allocation.

## Scientific interpretation
Existing ablation objectives were retained. Analytic KL clamps both variances at 1e-8; author CE clamps predicted variance only. Gradient proportionality holds away from differing numerical floors; a regression test explicitly demonstrates the small-reference-variance difference. Mean-only/variance-only controls freeze objective terms, not actual encoder outputs. No semantic-erasure or CE novelty claim follows from these tests.

PNG recovery remains 13 objects x 8 conditions = 104 new protections plus 16 retained PNG object protections, using reviewlab baseline settings. Historical imported optimizer equivalence is not established and is disclosed in reports. Original input files remain untouched.

## Limits
No full pretrained IP2P/FLUX generation, 24 GB RTX4090 memory trial, or Qwen judge inference was executed here. GPU/runtime/checkpoint access must be exercised on the user's machines. User datasets and current machine results were not available for a live completeness check. Human evaluation is excluded; masked PCA adaptation remains pending; no new below-8 run is added.
