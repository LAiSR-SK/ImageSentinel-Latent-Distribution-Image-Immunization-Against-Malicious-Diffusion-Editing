# ImagePatriot pilot: two RTX 4090 machines

**Required first step:** follow [SHARED_IMAGE_SELECTION.html](SHARED_IMAGE_SELECTION.html). Reuse existing immunized images and verify the common 70/15/15 cohort and exact paired clean inputs before launching experiments. The bundled clean-only selection has not been checked against your existing immunized-image coverage.

For reviewer-specific v3 additions, see REVIEWER_EXPERIMENTS.html. This guide covers the base stages.

## 1. Install on each machine

Use Python 3.11 or 3.12 and a separate environment. Extract the ZIP, enter its folder, then:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
export CUDA_VISIBLE_DEVICES=0
python -m reviewlab preflight
python -m reviewlab verify-sources
python -m pytest tests -q
```

The local tests use CPU even on a GPU machine. The metric test downloads pretrained LPIPS/VGG weights on its first run. Torch CUDA wheel/driver compatibility, model access, disk, system RAM, and bitsandbytes must be checked on your actual machines. The package does not assume that 24GB VRAM proves every configuration fits. CPU offload needs substantial host RAM, especially FLUX; record peak usage during smoke. Models are downloaded separately. FLUX may require accepting its Hugging Face access terms and `hf auth login`.

`pilot/manifest.json` contains a provisional 100-image sample (70 human, 15 animal, 15 object) and prompts. Copy exactly the same package/manifest to both machines. Do not independently resample. This is a human-focused sample: the ALL row weights images equally, so human images contribute 70%. Report human, animal and object rows alongside ALL; 15 images per nonhuman category supports exploratory conclusions only.

The included clean-only candidate sample is prepared, but its eligibility for comparison with existing immunized images is not verified. To reproduce it from the original archive, run `python -m reviewlab prepare --clean-root PATH/images/clean --prompt-root PATH/src/prompts --out NEW_DIRECTORY --counts 70 15 15`. Selection is seeded and independent of method outcomes. Use fresh output roots for this v2 cohort; do not merge prior 30-image reports into these results.

## 2. Mandatory practical GPU smoke test before full runs

```bash
bash scripts/smoke_gpu.sh
```

This runs one image for each Hmin/Hmax/PCA−/PCA+ at both budgets, two optimization steps, one optional EditShield case, two-step IP2P edits, all eight metrics, and an HTML report. It is a wiring/VRAM test only. Smoke outputs are isolated from full outputs. Review terminal failures and `reports/smoke/index.html` before starting full runs. No full model GPU inference was verified in the delivered CPU environment.

For FLUX on machine2, copy completed `runs/smoke` from machine1, then:

```bash
python -m reviewlab edit --roots runs/smoke --out runs/flux_smoke --target flux --precision nf4 --steps 2 --guidance 3.5 --seeds 0 --limit 1
python -m reviewlab metrics --roots runs/smoke runs/flux_smoke --out runs/flux_smoke
python -m reviewlab report --roots runs/smoke runs/flux_smoke --out reports/flux_smoke
```

Do not mix smoke roots into full reports. FLUX generation is explicitly 512×512, with input resize disabled. This differs from default Kontext preferred resolution and is recorded.

## 3. Machine1: baseline pilot, then objective ablations

```bash
bash scripts/machine1_baseline.sh
bash scripts/machine1_ablations.sh
```

Baseline: 4 methods × 2 budgets × 100 images = **800 protected images**; 3 seeds yield **2,400 protected edits + 300 shared clean edits**. Each metrics stage produces eight protected-versus-original scores and eight protected-edit-versus-clean-edit scores. Neither set alone proves editing failed.

Ablations: 15 configurations per budget = **3,000 protected images**, **9,000 protected edits + 300 shared clean edits**. This is broader than the small baseline pilot; run it after checking baseline outputs and timing. Default steps are 100 for Hmin/Hmax and ablations, 40 for PCA. Ablations are explicit controls and do not overwrite baseline methods. All runs use no masks.

If you want to evaluate the released unconstrained EditShield EOT-C separately:

```bash
python -m reviewlab generate --out runs/editshield --include-editshield --methods editshield_eot_c_official
python -m reviewlab edit --roots runs/editshield --out runs/editshield --target ip2p --precision fp16 --steps 50 --guidance 7.5 --image-guidance 1.5 --seeds 0 1 2
python -m reviewlab metrics --roots runs/editshield --out runs/editshield
```

Its budget stays null. Do not clip it to 8/255 or 16/255 and still label it the unchanged released method. DCT-Shield is discussion-only.

All shell stages are separate processes, releasing loaded models between protection, editing, metrics, and judging. Do not start the judge while diffusion jobs still occupy the same GPU.

## 4. Machine2: transferability and existing defenses

To start in parallel immediately, import your existing Diff-Protect, DiffVax and DiffusionGuard images. `configs/import_template.csv` lists required columns:

| Column | Meaning |
|---|---|
| image_id | Exact ID from pilot/manifest.json |
| method | Diff-Protect, DiffVax, DiffusionGuard, or another precise name |
| source_model | ip2p, flux, sd15, or unknown; use these aliases when known |
| protected_path | Existing protected image path, relative to the CSV or absolute |
| clean_path | Its exact paired clean image, with matching dimensions |
| mask | mask or no_mask |
| settings_json | JSON preserving source run parameters; pixel_epsilon_255: original verified budget (including4/32 from the paper), otherwise null |

Use a proper CSV writer to quote JSON. Example settings value before CSV quoting: `{"pixel_epsilon_255":8,"steps":100,"source_run":"your-original-run"}`. Unknown budgets must remain null. The importer checks actual saved pixel differences for declared budgets. It never regenerates or clips your existing protected images. Existing images must correspond to the same originals and instructions as the pilot; do not assign an unrelated pilot ID to force inclusion. Different clean preprocessing creates different report cohorts, so do not treat those results as a matched comparison. Prepare a separate matched cohort if necessary.

```bash
python -m reviewlab import --csv YOUR_FILLED_CSV.csv --out runs/existing
bash scripts/machine2_transfer.sh runs/existing
```

As machine1 finishes protection, copy the **whole** `runs/baseline/ip2p` directory, including JSON records and assets, to machine2. Then:

```bash
bash scripts/machine2_transfer.sh runs/existing runs/baseline/ip2p
```

Completed unchanged transfer tasks resume. This evaluates existing IP2P-generated perturbations on FLUX; it does not optimize them on FLUX. Source=target results are labeled same-model and must not be presented as cross-model transfer. Unknown sources remain unknown. The script evaluates FLUX; for reciprocal FLUX→IP2P generate with `--source flux` in a new root and run the IP2P editor. Do not add EditShield to direct FLUX optimization. No automatic port of a method's objective is performed.

For best repeatability, freeze model revisions with `--revision COMMIT_SHA` on every relevant command before starting the full pilot. The convenience scripts use model default revisions; edit those command options if pinning. Keep code/dependencies/settings stable across copied runs. Never mix changed protocols in one output root.

## 5. Judge last, after diffusion exits

First smoke the judge on two saved edits:

```bash
python -m reviewlab judge --roots runs/baseline/ip2p --out runs/judge_smoke --quantized --limit 2
```

Check saved JSON and raw replies. The judge is Qwen3-VL-8B-Instruct in 4-bit, with greedy decoding. It views the original and edited image and separately assesses instruction fulfillment, required content preservation, and usability. It can return uncertain. Invalid/missing replies fail the stage; they are not counted as defense success. It is an **automated assessment**, not a replacement for the planned human protocol. Human calibration and disagreement review remain necessary for strong empirical claims.

Then, on each machine after its editing jobs finish:

```bash
# Machine1
python -m reviewlab judge --roots runs/baseline/ip2p runs/objective_ablation/ip2p --out runs/judged --quantized
python -m reviewlab report --roots runs/baseline/ip2p runs/objective_ablation/ip2p runs/judged --out reports/final_machine1

# Machine2 (include only roots you actually used)
python -m reviewlab judge --roots runs/transfer/to_flux --out runs/transfer/to_flux_judged --quantized
python -m reviewlab report --roots runs/existing runs/baseline/ip2p runs/transfer/to_flux runs/transfer/to_flux_judged --out reports/final_machine2
```

For a consolidated report, copy the complete result roots to one machine and provide them all to `report --roots`. Deduplication uses IDs and checksums. Exact copies are accepted; conflicting duplicate records raise an error. Include every source protection root referenced by an edit. Same target with different precision, inference settings or revisions stays separate.

## 6. Outputs and interpretation

| Output | Contents / use |
|---|---|
| protected/*.json + assets/protected/*.png | Protected images, settings, source, budget, timing, peak allocated VRAM, loss history, latent mean/variance diagnostics |
| edits/*.json + assets/edits/*.png | Paired clean/protected edits with identical prompt and seed; exact inference configuration |
| metrics/*.json | All eight raw metrics, errors explicitly recorded |
| judgments/*.json | Raw judge replies, structured verdicts, protocol |
| summary.csv | Per-method/configuration/category metrics, image-cluster bootstrap intervals, counts and conditional protection |
| per_image.csv | Every protected edit and its associated quality/disruption/judge result |
| quality_per_image.csv | Quality results even before edits exist |
| optimization_diagnostics.csv | Per-image timing, VRAM, latent changes, first/last objective |
| coverage.csv | Existing completed/partial/failed records; inspect alongside planned task counts |
| *.png in report folder | Quality LPIPS vs disruption LPIPS, and after judging quality LPIPS vs conditional protection |
| index.html | Tables, plots, deterministic four-image examples, CSV links |

DSS, HaarPSI, PSNR, SRSIM, VIFp and VSI are higher-is-more-similar. GMSD and LPIPS are lower-is-more-similar. Quality compares original vs protected input. Disruption compares clean edit vs protected edit. Larger disruption is not automatically failed malicious editing. Do not average these heterogeneous metrics into an arbitrary score.

Primary instruction prevention is reported independently using clean instruction success as its eligibility condition. Composite edit success requires yes to instruction_success, required_content_preserved, and usable_output; any no makes the composite no, otherwise uncertain. Conditional protection includes only clean-success cases with a definite protected judgment. Missing/uncertain cases are explicitly excluded and counted. The mean weights images equally across seeds; confidence intervals resample images, not individual seeds. Paired human judgments should corroborate these provisional results.

Pareto flags are descriptive: lower protected-input LPIPS and higher protection (or separately disruption), within exact compatible cohorts. They do not establish significance, and do not prove a method is globally better. The report deliberately keeps source, mask, budget, and inference protocol visible. Plot annotations show null budget for unconstrained/imported unmatched methods. Fixed budgets8/16 give two operating points; they are not a full tradeoff curve.

Rerun the same command to retry failures. Correct saved records are skipped; corrupt assets are rejected or regenerated by their stage. `coverage.csv` reports existing tasks, not never-started work: compare its counts to the expected counts above and check exit status. Do not move/delete upstream assets while downstream stages still need them. No automatic GPU ETA is promised; measure smoke/full per-image timings first.
