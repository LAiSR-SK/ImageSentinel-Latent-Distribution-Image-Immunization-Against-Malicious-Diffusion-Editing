# Code re-audit and execution workflow — v3.1

**Required first step:** follow [SHARED_IMAGE_SELECTION.html](SHARED_IMAGE_SELECTION.html). Reuse existing immunized images and verify the common 70/15/15 cohort and exact paired clean inputs before launching experiments. The bundled clean-only selection has not been checked against your existing immunized-image coverage.

The full reviews A–D were checked against the implementation and report outputs. **72 tests passed**, including the new regression checks. This means the implemented CPU/test paths passed; it does not mean the pretrained GPU experiment or human study has already run.

## Fixes in this re-audit

1. Conflicting judgments for one edited image now raise an error rather than allowing the last record to overwrite the earlier verdict.
2. Human-quality summaries keep protection configurations separate, even when method name and epsilon match. Conflicting human-quality records are rejected.
3. Known encoder aliases and full model IDs are normalized for source/target comparisons. Unknown sources cannot be credited as verified cross-model transfer.
4. The report metadata explicitly distinguishes primary instruction prevention from the secondary composite endpoint. A regression test checks the crucial case: requested edit succeeds, output usability fails. Primary instruction prevention must remain0, even though secondary composite prevention equals1.
5. Blinded human forms label image positions explicitly. Author sources, losses, PGD updates, and diffusion sampling mathematics remain unchanged.

## Reviewer mapping: implementation, purpose, evidence

| Reviewer | Concern | What the code does | Why / limitation |
|---|---|---|---|
| A | Comparison with PCA and relevant encoder defenses | Exact PCA−/PCA+ source functions; released EditShield EOT-C; imports of existing Diff-Protect, DiffVax and DiffusionGuard; method-completeness checks | Provides direct comparisons without inventing their objectives. EditShield stays unconstrained; imported baseline budgets stay truthful. DCT-Shield is theoretical-only by agreement. |
| A | CE vs KL novelty and reference/direction | Explicit direction/reference controls plus original Hmin/Hmax baselines | Separates effects of direction and reference. Code/results cannot replace the related-work discussion or establish novelty by themselves. |
| A | Image dissimilarity does not imply blocked editing | Clean/protected paired edits; independent instruction-success judge; human annotation import | Primary endpoint directly asks whether the requested change happened. LPIPS and other similarities remain diagnostics. |
| A | Human-perceived protection | Blinded edit-assessment packet; real-rating validation; human-only HTML results | Requires participants and actual ratings. A local vision model is not presented as a human study. |
| B | Budget choice and category generalization | New8/16 runs on70 human/15 animal/15 object images; category tables; existing-paper4/8/16/32 evidence acknowledged | Separates category performance and operating points. Existing aggregates are not silently pooled into the new100-image protocol. |
| B | Readable images and clearer metric presentation | Full saved-resolution PNG links; deterministic galleries; all eight metrics in HTML tables and CSVs | Makes quality and protection assessable. The512-square run is not represented as higher-resolution evidence. |
| C | Mean/variance contribution | Mean-only, variance-only and joint controls for both objectives | Freezes the inactive predicted term in the objective; actual encoder moments can still co-vary. Competing objectives remain unchanged. |
| C | Why zero mean, isotropy and lambda? | Original CE with lambda1e−8/.01/.1/1/10; shifted/clean target means; equal-trace anisotropic diagonal targets | Tests mean and covariance shape independently of variance scale. It does not study arbitrary full correlated covariance. |
| C | Distribution changes versus semantic information | Mean/sample VAE reconstructions; all eight metrics; CLIP and latent-shift diagnostics joined to edit outcomes | Supports mechanism investigation, not proof of semantic erasure or mutual-information loss. |
| C | Transferability | Reuse the same protected input on another editor; explicit source/target labels | Measures transfer rather than separate target-specific optimization. Unknown source metadata is not evidence of transfer. |
| C | JPEG, denoising, purification robustness | Paired clean/protected JPEG, Gaussian smoothing, resize controls and exact DiffPure DDPM sampler | Separates protection survival from preprocessing damage. Fixed removal grid, not a fully optimized adaptive attacker. |
| C | Quality-matched comparisons | Fixed-configuration LPIPS-caliper matching on shared images/settings/seeds; paired instruction-prevention differences and intervals | Reports overlap explicitly. It is retrospective matching; stronger prospective quality calibration would be additional work. |
| C | Perceptual acceptability | Randomized A/B clean-protected quality tasks; noticeable-difference and separate acceptability ratings | Real ratings required; reports retain methods, budgets, masks and configurations. |
| D | Actual malicious edit success | Same independent instruction-success endpoint and human workflow as A/C | A requested harmful change that succeeds is not called prevented merely because style, background or usability changes. |
| D | Encoder access realism | Explicit source model metadata and source-to-target results | Source encoder gradient access remains an assumption; transfer does not eliminate it. |
| D | Semantic justification and prior work | Diagnostic evidence and objective controls; coverage section flags manuscript explanation | A theoretical argument and careful claim wording remain paper work, not an automatically completed code task. |

The framework supports all supplied method outputs for removal, transfer, diagnostics and metrics. Only our objectives receive our target/component ablations. Applying our objectives to other methods would cease to be an unchanged comparison baseline. Masked and maskless comparisons stay separate; import existing masked results where needed.

## What executes, in order

1. **Install and smoke-test.** Follow RUN_GUIDE.html. Run CPU tests, then scripts/smoke_gpu.sh on each4090 setup. Separately smoke FLUX, DiffPure and the judge before long runs. Pretrained GPU memory/runtime remains unverified here.
2. **Freeze the common cohort and settings.** Use the verified shared100-image manifest on both machines, after the overlap and pairing checks in SHARED_IMAGE_SELECTION.html. Keep seed, prompts, images, preprocessing and software consistent. Pin model revisions for archival runs. New generation uses epsilon8/16; keep original4/32 evidence separate unless imported data/settings genuinely match.
3. **Generate baseline protections.** Machine1 runs machine1_baseline.sh. Hmin/Hmax use the original100-step optimization; PCA uses the original40-step implementation. Generate optional released EditShield separately; import the three existing defenses with their exact paired clean inputs and truthful settings. The baseline root contains reusable protected PNGs and provenance JSON.
4. **Produce matched edits.** Edit clean and protected inputs using the same editor, prompt and seed. The default is three editing seeds. Clean references are cached by their actual bytes and settings. Safety-filtered/failed outputs are failures, not successful protection.
5. **Run the controlled ablations.** machine1_ablations.sh covers directions/references and components; target_distribution.sh covers mean/covariance/lambda choices. This is more work than the baseline pilot; check initial output/timing before the full grid.
6. **Run transfer and removal on machine2.** Start with existing imported defenses while machine1 creates new protections. Copy completed protection roots. machine2_transfer.sh reuses inputs on FLUX. removal_all_methods.sh and diffpure_all_methods.sh require all eight method names and apply matched removal to clean and protected inputs. They can also be run on FLUX downstream with the explicit edit command in the guide.
7. **Compute metrics and semantic diagnostics.** Every comparison gets DSS, GMSD, HaarPSI, LPIPS, PSNR, SRSIM, VIFp and VSI. Reconstruction/CLIP diagnostics are separate model-loading processes. Keep the diagnostic encoder choice explicit. These read saved inputs; they do not modify author methods.
8. **Judge last.** After diffusion jobs exit and release VRAM, run the local vision judge on saved edits. Use human-export with your protocol, collect real responses, then human-import. Keep human-only and VLM-only reports separate.
9. **Build the final reports.** report --roots must include all relevant protection, edit, metric, diagnostic and one judgment-protocol root. It writes index.html, reviewer_coverage.html, full tables, plots, coverage/error records, quality-matched comparisons, human-quality tables and semantic/edit joins. Missing data remains visibly missing.

The scripts run stages as separate processes. Resume uses settings/image hashes; incompatible protocols are not pooled. Copy whole result directories with JSON and assets, not only image files. Use fresh output roots when changing code, model revisions or protocols. Reuse unchanged protected images rather than regenerate them for each removal condition.

## Where to look in the output

| Output | Purpose |
|---|---|
| index.html | All eight metrics, quality/protection plots, direct and composite endpoints, full-size example links |
| reviewer_coverage.html | Every experimental reviewer request, its actual evidence counts, tables and limitations |
| summary.csv / per_image.csv | Exact configuration/category aggregates and individual edited-image records |
| method_coverage.csv / coverage.csv | Missing methods, supplied conditions, errors and stage coverage |
| quality_matched.csv | Matched overlap, quality gaps, paired instruction-prevention differences and intervals |
| diagnostics.html | Reconstruction/latent diagnostics and all eight reconstruction metrics |
| semantic_edit_link.csv | Joins semantic proxies to actual instruction-success judgments |
| human_quality_summary.csv | Human acceptability/noticeability, separated by protection configuration |

## Remaining work and claim boundaries

- Run the pretrained models on your GPUs; CPU tests do not establish full-run VRAM fit or speed.
- Supply existing baseline outputs and correct pairing/source metadata. No data is fabricated for missing methods.
- Collect real human assessments using your agreed protocol.
- Treat semantic metrics as diagnostic evidence, and fixed preprocessing tests as bounded robustness evidence.
- Treat quality matching as a reported-overlap comparison, not universal equal-quality proof.
- Update manuscript novelty, related work, encoder-access assumptions, grammar and discussion. DCT-Shield stays theoretical-only.

Original epsilon evidence was checked in the supplied paper: Perturbation Budgets lists4/8/16/32, and Table III reports extended4/16/32 results. The new package preserves the requested8/16 generation plan.
