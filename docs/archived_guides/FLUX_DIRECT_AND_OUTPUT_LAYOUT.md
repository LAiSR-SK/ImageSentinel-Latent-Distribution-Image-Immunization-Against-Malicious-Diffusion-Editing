# Direct FLUX comparison and labeled results — v3.3

First follow SHARED_IMAGE_SELECTION.html: verify the same 100 originals (70 human, 15 animal, 15 object) against existing immunized-image coverage and exact clean preprocessing. Reuse compatible existing protections; the included selection is provisional until this check.

## What is added

Direct FLUX comparison: Hmin, Hmax, PCA− and PCA+, each at epsilon 8/255 and 16/255, optimized through the FLUX VAE and evaluated with FLUX. PCA uses the released author objective and attack loop unchanged. This is our evaluation extension to the FLUX VAE, not a claim that the PCA authors published or validated these FLUX results.

Keep IP2P-to-FLUX transfer separate: protections generated using IP2P are edited with FLUX without reoptimizing them. Existing Diff-Protect, DiffVax and DiffusionGuard outputs belong in transfer evaluation when their source differs from FLUX. Do not label them direct FLUX protections. Unknown sources are explicitly source_unverified.

## Run order

Install using RUN_GUIDE.html and activate that environment. Obtain authorized model access first. On machine 2, run sequentially:

```bash
bash scripts/smoke_flux_direct.sh pilot/manifest.json
bash scripts/machine2_flux_direct.sh pilot/manifest.json
bash scripts/machine2_transfer.sh runs/baseline/ip2p runs/existing
```

Replace the manifest with the verified shared cohort. Pass only actual completed source roots to the transfer script. Do not run full direct and transfer jobs simultaneously on one 24GB GPU. Machine 1 can independently run the IP2P baseline/ablation scripts. Set FLUX_REVISION to an exact supported model revision before the direct scripts if pinning a revision; they pass it to both generation and editing.

The direct smoke uses one image, two optimization steps per method/budget, two editing steps and one seed. Its outputs are exclusively under runs/smoke/direct_flux. It checks loading and wiring; it is not scientifically meaningful. Full direct runs retain author optimization defaults (Hmin/Hmax 100 steps, PCA 40), with 28 FLUX editing steps and seeds 0,1,2. For 100 images: 800 protections, 2,400 protected edits and 300 shared clean edits. Eight metrics run afterward. The vision judge remains a separate final stage after releasing editing models; follow the judge instructions and rerun report after judging.

The FLUX editor uses NF4 plus offload and a disclosed 512-square evaluation protocol. Actual 4090 VRAM, host RAM and speed remain to be established by the GPU smoke. CPU tests cannot establish these.

## Reusing existing FLUX protections

If compatible Hmin/Hmax protections already exist, import them using the paired clean image workflow in SHARED_IMAGE_SELECTION.html and RUN_GUIDE.html. Generate only missing PCA protections:

```bash
python -m reviewlab generate --manifest pilot/manifest.json --source flux --methods pca_minus,pca_plus --epsilon 8 16 --out runs/direct_comparison/flux_pca
python -m reviewlab edit --roots runs/direct_comparison/flux_pca runs/existing_flux_ours --out runs/direct_comparison/flux_reused --target flux --precision nf4 --steps 28 --guidance 3.5 --seeds 0 1 2
python -m reviewlab metrics --roots runs/direct_comparison/flux_pca runs/existing_flux_ours runs/direct_comparison/flux_reused --out runs/direct_comparison/flux_reused
python -m reviewlab report --roots runs/direct_comparison/flux_pca runs/existing_flux_ours runs/direct_comparison/flux_reused --out reports/direct_comparison/flux_reused
```

Use actual imported roots and the verified manifest. Record exact source, budget and preprocessing. Configurations are kept separate rather than silently pooled.

## Folder organization

Stage roots identify the experiment family and model. Inside each stage, records and image assets include readable source, target where applicable, method, epsilon, and seed labels. Example protected edit record:

```text
runs/direct_comparison/flux/edits/direct/source_flux/target_flux/method_pca_minus/epsilon_8/seed_0/<record_id>.json
```

Transfer uses transfer/source_ip2p/target_flux. Removal adds removal_direct or removal_transfer, the transformation and purification seed. Protection-generation folders use the suite name (baseline, ablation or target suite), followed by source/method/epsilon. Clean edit references are shared and explicitly labeled shared_clean_references; they have no protection method or epsilon. Undeclared budgets use epsilon_not_declared, never an invented 8/16.

Each report root contains index.html, reviewer_coverage.html, summary.csv, per_image.csv, condition_index.html and condition_index.csv. Open condition_index.html to navigate individual result folders, for example:

```text
reports/direct_comparison/flux/by_condition/direct/source_flux/target_flux/method_pca_minus/epsilon_8/mask_no_mask/config_<protection>__edit_<editing>__removal_<removal>/index.html
```

Each condition folder contains its own HTML, summary CSV and per-image CSV. Configuration hashes keep different optimization/editor/removal settings separate. All eight metrics remain available: DSS, GMSD, HaarPSI, LPIPS, PSNR, SRSIM, VIFp and VSI. Missing judgments remain missing and do not establish editing failure. The main reports retain experiment labels and distinguish direct, transfer, removal and unknown-source conditions.

Old flat record folders remain readable. Pass actual stage roots containing protected/, edits/, metrics/ or judgments/ to --roots, not a common parent. Do not manually rename record paths inside JSON. Use fresh output roots for new configurations; import/reuse prior protected images rather than mixing incompatible reruns with conflicting record IDs.

## V3.3 reporting recheck
Generated charts now live in plots/ and are rebuilt on every report run, together with by_condition/. These are reserved derived-output directories; do not store manual files there. Older root-level plot files are no longer displayed. The report requires each protected edit to have its paired clean edit available. Direct and transfer experiments have separate charts, Pareto groups and quality-matched comparisons. Chart labels include source model and protection configuration.

The IP2P baseline, ablation, target-distribution and smoke scripts now accept the verified manifest as their first argument, just like the direct FLUX scripts. Use an absolute manifest path if it is outside the package, because scripts change into the package directory. For example:

```bash
bash scripts/machine1_baseline.sh /absolute/path/to/verified_manifest.json
bash scripts/machine1_ablations.sh /absolute/path/to/verified_manifest.json
bash scripts/target_distribution.sh /absolute/path/to/verified_manifest.json
```
