# V3.9 resume update

111 regression tests passed; 3 unchanged pretrained-metric tests deselected. See docs/resume_regression_output.txt and docs/resume_regression_results.xml. A partially completed legacy run retained completed image/JSON bytes unchanged, regenerated only 3 missing/failed outputs, and produced no new work on the next invocation. Actual execution provenance stays distinct from retained cache identity. Tests also reject ambiguous historical protocols and avoid reusing changed settings/runtime. No pretrained GPU inference was run. Author source hashes and compilation pass.

Earlier history follows.

# V3.8 NSFW generation update

108 regression tests passed; 3 pretrained-metric tests deselected (unchanged metric implementation). See docs/nsfw_regression_output.txt and docs/nsfw_regression_results.xml. Four targeted checks cover IP2P checker-disable loader arguments, unchanged FLUX loader arguments, output generation for all eight methods despite legacy flags, settings metadata and resume. Actual installed Diffusers0.35.1 constructor and checker-bypass implementation were inspected. Author source hashes and Python compilation pass. No pretrained GPU inference was run here.

Earlier validation history follows; its filtered-output rejection test is superseded by v3.8.

# V3.7 configuration correction

DiffVax now has one model-agnostic template entry with epsilon null. No attack objective or experiment algorithm was changed. All 14 folder-preparation tests passed, including a new test verifying single-set DiffVax import with no epsilon8/16 duplication. See docs/diffvax_check.txt. The 106-test full-suite result below is from v3.6; the full suite was not rerun for this configuration/documentation correction.

# Validation report — November 26, 2026

**106 tests passed** in 32.64 seconds on v3.6. See docs/test_output.txt and docs/test_results.xml. This includes all eight real metrics. Source checksums, shell syntax, the 800-task direct-FLUX dry run and the empty-results report preview also passed.

## V3.2 checks

- PCA−/PCA+ at epsilon8/16 take real gradients through a small randomly initialized 16-channel VAE posterior; saved budget bounds and resume are checked.
- Mock editing validates direct versus transfer classification and nested report folders with model/method/epsilon labels.
- Old flat records and new nested records are read together.
- Shell dispatch checks all eight direct smoke conditions, full-run default optimization steps, shared revision pins and manifest paths containing spaces.
- Folder labels reject path traversal and distinguish unsafe label collisions.
- The pretrained FLUX model itself was not executed; these tests establish integration behavior, not full-model compatibility, memory fit or protection strength.

## New v3 checks

- Every Gaussian target control takes finite tiny-VAE gradient steps, respects epsilon, and preserves the declared covariance trace. Default zero/I CE control exactly reproduces Hmin output.
- Mean-only/variance-only objective gradients are checked for exclusion of the frozen component.
- Actual JPEG, Gaussian smoothing and resize operations run on image tensors.
- All eight method labels pass the shared removal flow; paired clean caching, original judge references, config-separated reports and resume are checked.
- The unmodified official DiffPure DDPM sampler runs on a real small randomly initialized guided-diffusion model. This validates sampler wiring, not pretrained ImageNet quality or GPU fit.
- Real PIQ/pretrained LPIPS verifies all eight metrics across removal comparisons, including preservation of pre-removal quality metrics.
- Reconstruction diagnostics execute real tiny VAE encode/decode, real randomly initialized tiny CLIP forward passes and real eight-metric calculations. Pretrained CLIP inference itself was not run.
- Blinded human packet generation, real-response schema import, missing-rater handling and strict-majority uncertainty are exercised with explicitly synthetic test ratings.
- Quality matching excludes pairs outside the declared caliper and uses instruction success independently of composite usability.
- The HTML audit contains every reviewer experiment section and marks absent results as absent; original paper epsilon4/8/16/32 evidence is listed separately.


## What ran

- Exact PCA loss values/gradients checked against independent torch.distributions Gaussian KL at v=1 and 1e−8, both directions.
- Hmin, Hmax, PCA− and PCA+ executed real backward passes through a small randomly initialized diffusers AutoencoderKL, for both pixel budgets. Saved PNG limits, deterministic seed behavior, and frozen parameter gradients checked.
- Every ablation configuration executed real tiny-VAE gradients.
- EditShield EOT-C adapter compared exactly against the literal upstream optimization-loop AST with the same seed, VAE and noise scheduler. Outputs matched exactly on CPU float32. This does not verify pretrained bf16 GPU behavior.
- All eight metrics executed using PIQ and downloaded pretrained LPIPS/VGG weights on real image pairs. No metric was mocked or replaced.
- Generation, resume, save/load, paired edit bookkeeping, CSV aggregation, plots and HTML tested together. Editing itself was mocked for orchestration tests; no pretrained diffusion editor was run.
- Uncertain judgments excluded from the definite protection denominator; incompatible/incomplete results not labeled a valid Pareto comparison.
- Corrupted output detection; imported false epsilon declaration rejected; FLUX size arguments checked; simulated safety-filtered outputs recorded as failures, not successful protection.
- Author source files checked byte-for-byte against retrieved repositories and supplied original ImagePatriot code.

## Issues found and fixed

1. PCA author `.view()` fails on channels-last posterior storage when image loading creates a noncontiguous input. The shared loader now supplies contiguous NCHW, as a standard batched loader does; original PCA mathematics/source unchanged.
2. Diffusers FluxKontext adjusts output area to ~1024² by default even when width/height512 are supplied, and resizes conditioning images separately. The shared evaluation adapter now explicitly sets max_area to input area and disables conditioning auto-resize. This is a disclosed 512² evaluation protocol.
3. Missing paired clean edits now cause metric-stage failure rather than silently disappearing from paired metrics. Imported declared budgets are verified; incomplete seed pairs are excluded from Pareto flags.

## Limits

No CUDA GPU is available in this environment. Pretrained DiffPure and pretrained CLIP diagnostics are also unverified; only their stated small-model/integration tests ran. Pretrained IP2P/FLUX generation, bitsandbytes NF4 loading/offload, real Qwen3-VL judgments, end-to-end GPU timing, host-RAM use, and 24GB peak-VRAM fit remain unverified. Run scripts/smoke_gpu.sh plus the FLUX/judge smoke commands before long runs. The tests do not predict research outcomes or establish a quality–robustness advantage.

The CPU test environment used Python3.12, torch2.6.0+cpu, torchvision0.21.0+cpu, diffusers0.35.1, transformers4.57.1 and piq0.8.0. Exact installed packages are recorded in docs/cpu_test_environment.txt; use the CUDA install commands in RUN_GUIDE.md on your machines, not this CPU freeze file. Warnings were upstream matplotlib/pyparsing and torchvision deprecations; no test failed.

## V3.1 regression checks
Conflicting edit judgments and human-quality records are rejected. Human-quality configurations remain separate. Source aliases are normalized and unknown sources are not counted as verified transfer. The primary instruction endpoint is tested independently of output usability. See CODE_AUDIT_AND_WORKFLOW.html for the full review-to-code mapping.

## V3.3 recheck
Seven additional regression cases cover stale-report rebuilding, missing clean-pair rejection, independent direct/transfer comparison groups, and custom manifests in four IP2P scripts. Author source hashes, Python compilation, all shell syntax and the regenerated empty report preview pass. See RECHECK_V3_3.html.

## V3.4 folder preparation
Eight new tests cover an end-to-end five-method/two-budget folder scan and import, missing-pair intersection, budget failure, exclusion of PCA/EditShield from existing-folder configuration, duplicate DiffVax rejection, custom names and ambiguous flat-folder matching. Copied originals and imported pairs have matching clean hashes. Model-agnostic DiffVax is classified separately for both target editors. Source checksums, compilation and guide/shell syntax pass. No pretrained GPU run was added.

## V3.5 method isolation
Eight additional cases verify same-name images through import, mocked editing and report grouping; conflicting cross-method paths; and corrupted edit method/source/epsilon/image/protection links. All tests pass. Source checksums, compilation, shell syntax and 36 guide CLI argument sets were checked. See METHOD_SEPARATION_CHECK.md. GPU inference remains unverified.

## V3.6 category applicability
Tested human-only masked DiffusionGuard with absent animal/object folders while preserving the full three-category cohort for other methods. Imported records retain supported-category declarations; report coverage explicitly marks non-applicable categories. Invalid category lists are rejected. Source hashes and compilation pass.
