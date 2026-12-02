# Reviewer experiment audit and v3 additions

**Required first step:** follow [SHARED_IMAGE_SELECTION.html](SHARED_IMAGE_SELECTION.html). Reuse existing immunized images and verify the common 70/15/15 cohort and exact paired clean inputs before launching experiments. The bundled clean-only selection has not been checked against your existing immunized-image coverage.

The full uploaded reviews A–D were read. Their experimental requests are mapped below. The HTML report records evidence actually supplied; no completed experiment is inferred merely from the presence of code.

## Coverage map

| Reviewer point | Experiment / evidence | HTML output | Remaining interpretation |
|---|---|---|---|
| A: PCA/related methods and objective novelty | Exact PCA−/PCA+ baselines; optional released EditShield; imported Diff-Protect, DiffVax, DiffusionGuard; KL direction/reference controls | Baseline completeness; all eight metrics; quality–protection plots | DCT-Shield theoretical-only by agreement; novelty still requires manuscript discussion |
| A/C/D: different output is not failed requested editing | Independent instruction-success judgment and clean-success-conditioned instruction prevention | Actual instruction prevention; definite/missing/uncertain counts; usability and composite separately | Human corroboration; no threshold on LPIPS defines failure |
| A/C: user study | Blinded quality/edit task export and validation/import of real ratings | Human quality table and human-only edit report | Collect real participants' ratings under your chosen protocol; no invented data |
| B: categories and epsilon | Human70/animal15/object15; new8/16; original paper already4/8/16/32 | Category-specific tables, budgets section, original-paper evidence note | Do not pool original and new protocols without matched data/settings |
| B: readable visual results and tables | Original-resolution PNG galleries with full-size links, all eight metric tables | Main report gallery and tables | Output resolution512²; upscaling is not new evidence |
| C: controlled quality comparison | Fixed-config paired LPIPS caliper comparison using identical images/seeds/settings/masks | Quality-matched table, overlap, paired instruction-prevention difference and image-bootstrap CI | Retrospective matching is descriptive, not a prospective quality-calibrated study; no claim if overlap is absent |
| C/D: semantic mechanism | VAE mean and sample reconstructions, eight metrics, CLIP similarity, latent mean/logvariance shifts, both KL directions; join to edit judgments | Semantic diagnostics and semantic_edit_link.csv | Imperfect proxies, not causal or mutual-information proof |
| C: mean vs variance | Mean-only, variance-only, full controls for Hmin/Hmax | Component table with direct success and quality | Inactive predicted term is frozen in the objective; actual encoder moments can still co-vary |
| C: lambda and target choice | CE-based variance sweep; alternative means; equal-trace anisotropic diagonal covariance | Target table; lambda figures | Tests diagonal shape, not full correlated covariance; cannot prove universal optimum |
| C/D: model transfer/encoder access | Same protected input reused across different target editors | Source-to-target table; separate settings | Source encoder gradient access still required; same-model runs are not transfer |
| C: removal robustness | JPEG, Gaussian smoothing, resize, exact DiffPure DDPM sampler | Removal conditions; direct prevention and matched clean utility; five groups of eight metrics | Fixed attacks, not a complete optimized adaptive adversary |

The standard `report` command now writes **reviewer_coverage.html**, **reviewer_coverage.csv/json**, **method_coverage.csv**, **quality_matched.csv**, **semantic_edit_link.csv**, and the existing full results. Every experimental review point has its own section, including empty sections explicitly marked as not yet supplied.

## 1. All methods, with honest budget/mask labels

For removal and diagnostics, use all original protection roots:

- Hmin, Hmax, PCA−, PCA+ generated here at8/16.
- Released EditShield EOT-C generated with its unconstrained objective; epsilon remains null.
- Your existing Diff-Protect, DiffVax, DiffusionGuard via the importer, retaining original budgets/settings/masks. Do not invent8/16 labels for budget-free methods.
- DCT-Shield remains theoretical-only, with no invented outputs.

The all-method scripts require the exact eight names and fail if any is missing. Default `remove` and `diagnostics` process every supplied method without a hard-coded whitelist. Masked and maskless results remain separate. For a masked comparison with DiffusionGuard, include corresponding existing masked Hmin/Hmax/DiffVax outputs; the new generation scripts remain maskless. No unsupported masked version of another author's method is created.

Use fresh v3 stage output directories. Original protected assets from v2 can be reused unchanged: removal and diagnostics do not require regenerating them. Do not merge old and new metric/judge protocols into a single report; recompute the downstream stages for a consistent protocol or report them separately.

## 2. Removal/preprocessing experiments

```bash
# Verify inputs and inventory without preprocessing
python -m reviewlab remove --roots runs/baseline/ip2p runs/editshield runs/existing --out unused --dry-run --require-methods hmin hmax pca_minus pca_plus editshield_eot_c_official Diff-Protect DiffVax DiffusionGuard

# Full common transformations, all methods
bash scripts/removal_all_methods.sh runs/baseline/ip2p runs/editshield runs/existing
```

Default common conditions: identity; JPEG quality95/85/75 with4:2:0 chroma subsampling; Gaussian spatial smoothing sigma0.5/1/1.5 pixels, reflect boundaries, truncate3; bilinear resize256 and384 then back to original dimensions. Gaussian smoothing is explicitly labeled a simple denoising/removal baseline, not a learned Gaussian denoiser.

DiffPure uses the authors' **DDPM/GuidedDiffusion branch**, original ImageNet256 configuration, one sample_step, forward levels t25/50/100 out of1000, then the released reverse sampler. No substitute purification objective is used. The input is bilinearly resized to256, normalized to[-1,1], passed to the exact sampler, restored to[0,1], and resized back. The resize256-only control is essential. This is not the SDE branch or a claim of reproducing the paper's full classification evaluation.

Download the official checkpoint referenced by the authors:

```bash
mkdir -p pretrained/guided_diffusion
curl -L --fail https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt -o pretrained/guided_diffusion/256x256_diffusion_uncond.pt

# GPU smoke first: one source record, one purification strength
python -m reviewlab remove --roots runs/baseline/ip2p --out runs/diffpure_smoke --transforms resize256 diffpure25 --limit 1

# Full sweep, all methods
bash scripts/diffpure_all_methods.sh runs/baseline/ip2p runs/editshield runs/existing
```

The checkpoint SHA is recorded. It is not bundled. This pretrained GPU configuration has not been run in the CPU test environment. Exact author sampling code has been exercised on a small randomly initialized model. Run the smoke test on the4090 before the full sweep.

The supplied DiffPure script uses purification seed0 and editing seeds0/1/2. For stronger stochastic evaluation, pass `--purification-seeds 0 1 2` to `remove` in a new output root; purification seed remains an explicit reporting condition. Never select the most favorable purification seed after observing outcomes. CPU conditions have no artificial stochastic replicates.

Every transform is applied to the paired clean and protected images with the same settings and, for diffusion, the same random stream. Clean preprocessing is cached across identical source bytes. No transformed output is projected back into epsilon: the stored epsilon is the original protection budget, and post-removal pixel change is measured separately. Judge references remain the original clean image so damage is not hidden by replacing the reference with the purified image.

All eight metrics are measured in five distinct comparisons:

| Label | Pair |
|---|---|
| quality | Original clean vs original protected input, before removal |
| clean_preprocessing | Original clean vs preprocessed clean |
| input_quality | Original clean vs preprocessed protected |
| residual | Preprocessed clean vs preprocessed protected |
| disruption | Edit of preprocessed clean vs edit of preprocessed protected |

Run the local judge LAST on removal edits, then regenerate the report:

```bash
python -m reviewlab judge --roots runs/removal/common/ip2p runs/removal/diffpure/ip2p --out runs/removal_judged --quantized
python -m reviewlab report --roots runs/removal/common/ip2p runs/removal/diffpure/ip2p runs/removal_judged --out reports/removal_final
```

For FLUX, use the same derived protection roots with `edit --target flux --precision nf4 --steps 28 --guidance 3.5`. No re-optimization. The full grid is substantial: for the four8/16 baseline methods alone, each removal condition has800 protected inputs and2,700 editing runs including shared clean references. Nine common conditions produce24,300 edit runs. Imported methods add work; different clean references/masks can reduce clean-cache sharing. Review timing before launching the entire grid.

## 3. Target-distribution and component experiments

```bash
bash scripts/target_distribution.sh
# Original direction/reference and mean/variance controls remain:
bash scripts/machine1_ablations.sh
```

The new `--suite target` calls the **original cross-entropy implementation and PGD** with a frozen reference:

- Lambda sweep:1e−8,0.01,0.1,1,10 with zero mean and isotropic covariance.
- Mean comparison at lambda1: zero, +0.5 in each coordinate, −0.5 in each coordinate, frozen clean posterior mean. Covariance remains I.
- Covariance comparison at lambda1, zero mean: isotropic; fixed channel weights linearly spaced0.5–1.5 and normalized to unit average; clean posterior diagonal variances normalized to unit average. Thus all covariance alternatives have the same trace.

These are10 configurations per budget,2,000 protections and6,300 IP2P edits at three seeds. The default zero/I configuration is tested to reproduce Hmin exactly. Original competing baselines remain unchanged; comparisons use the same images, editors and metrics. The original ablation suite remains separate and includes the mean-only/variance-only/full controls. Do not mislabel a modified target objective as an official competing method.

## 4. Semantic diagnostics, for every supplied method

```bash
# Same readout encoder for a fair common-encoder diagnostic comparison:
python -m reviewlab diagnostics --roots runs/baseline/ip2p runs/editshield runs/existing runs/target_distribution/ip2p --out runs/semantic --encoder ip2p --latent-seeds 0

# Or --encoder source to use each declared source encoder; unknown sources fail explicitly.
# Optional stronger sampling: --latent-seeds 0 1 2
```

This runs the mean reconstruction plus each sampled-latent seed, with paired randomness. Raw VAE encode/decode is used without diffusion latent scaling. Each reconstruction comparison receives all eight metrics. A separate pretrained CLIP model supplies semantic-similarity proxies; it does not replace any of the eight metrics. CLIP is `openai/clip-vit-base-patch32`, which is not necessarily identical to the original paper's CLIP-I configuration. Do not silently pool those scores.

Outputs: diagnostics.html, diagnostics_per_image.csv, diagnostics_summary.csv, reconstruction PNGs, diagnostic scatter plots. Each record identifies the readout encoder and mode. Add the semantic root to the main `report --roots` to populate the reviewer section and join diagnostics to actual editing judgments. Sampled latents are repeated measurements, not extra independent images. Interpretation must account for pixel quality; the scatter is descriptive, not causal identification.

## 5. Human study export/import

Use your agreed human-study protocol. This package supplies annotation plumbing, not a claim that a standardized protocol was already implemented or that people were recruited. Provide the protocol as a text/Markdown file; it is hashed and archived with the packet.

```bash
python -m reviewlab human-export --roots runs/baseline/ip2p runs/editshield runs/existing --out human_packet --protocol-file YOUR_PROTOCOL.md
```

Give participants only `human_packet/public/`, plus your study instructions. Keep `private/` away from participants: it maps blinded task IDs to methods. Open public/index.html in a browser. Quality tasks randomize the original/protected left-right order; ask about noticeable differences and acceptability of each image. Edit tasks show original+edited output with the requested instruction, asking instruction success, required-content preservation and usability separately. All methods are blinded. Each rater downloads a JSON response file; no ratings are sent anywhere automatically.

```bash
python -m reviewlab human-import --packet human_packet --responses ratings/rater1.json ratings/rater2.json ratings/rater3.json --out runs/human --min-raters 3
python -m reviewlab report --roots runs/baseline/ip2p runs/editshield runs/existing runs/human runs/semantic --out reports/human_review
```

Use a fresh import output directory for each rating snapshot; this prevents stale completed ratings from surviving a changed import. The human-only report excludes VLM judgment roots to avoid pooling human and automated protocols. Tasks below the minimum rater count are explicitly incomplete; ties or lack of strict majority are uncertain. Duplicate/conflicting ratings are validated. No uncollected judgment is imputed. Review the per-rater data and human_coverage.csv; formal inter-rater reliability and the final study design remain part of your chosen protocol.

## 6. Quality matching and consolidated reports

```bash
python -m reviewlab report --roots runs/baseline/ip2p runs/editshield runs/existing runs/objective_ablation/ip2p runs/target_distribution/ip2p runs/semantic runs/judged --out reports/reviewer_final --quality-caliper 0.01
```

Select roots that exist and contain a consistent judge/metric protocol. For separate removal roots include them too. Do not include both human and VLM judgments in the same report. Declare the LPIPS caliper before inspecting outcomes. The comparison pairs fixed method/configuration runs on common image/reference/seed/editor/mask conditions, retaining only image pairs within the caliper. It reports how many images overlap and the paired difference in instruction prevention, with image-level bootstrap intervals. Missing overlap is visible. This preserves the fixed8/16 generation budgets and does not silently retune other methods; it is still descriptive retrospective matching, not proof of a prospectively matched study.

The HTML distinguishes actual instruction prevention from composite success. A requested harmful change that succeeds but has different lighting or reduced quality remains instruction_success=yes. Conditional instruction prevention uses clean instruction_success=yes and a definite protected instruction verdict. Quality/usability/preservation are separately reported.

## 7. Original epsilon evidence and manuscript explanation

The supplied paper's Perturbation Budgets paragraph explicitly lists4/8/16/32; Table III lists extended human results4/16/32, with8 in Table I. New generation remains8/16 as requested. Existing epsilon4/32 images can be imported with their declared budget (the importer validates actual pixel changes), but old aggregates are not injected into new reports. Original and new results should be compared only with compatible data and settings.

For a fixed target P=N(m,diag(v)), the cross-entropy in Q=N(mu,diag(s²)) is, up to a constant, one-half the sum of log(s²)+(v+(m−mu)²)/s². Minimization encourages matching the target mean and variances. A zero-mean isotropic target is simple, input-independent and treats latent coordinates symmetrically. If every input were mapped exactly to the same Gaussian, sampled latents would be independent of input under this model; finite, bounded perturbations do not establish that condition. Neither large CE nor distribution change alone proves semantic information loss. Hmax can increase mismatch without eliminating usable content. The new controls and diagnostics test these hypotheses; the paper should state this limitation explicitly.
