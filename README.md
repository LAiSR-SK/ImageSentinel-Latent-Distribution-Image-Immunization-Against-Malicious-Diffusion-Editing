# ImageSentinel: Latent-Distribution Image Immunization Against Malicious Diffusion Editing

ImageSentinel protects images against malicious diffusion-based editing by adding small, budget-constrained perturbations that disrupt the latent distribution produced by a diffusion model's image encoder. This repository contains the review-experiment code: protection generation, editing with InstructPix2Pix (IP2P) and FLUX.1 Kontext, purification and removal tests, eight perceptual metrics, and HTML reporting.

---

## Installation

1. Create and activate a Python virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. Install `torch` and `torchvision` with CUDA support for your system. These are deliberately left out of `requirements.txt`.

3. Install the remaining dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Verify the installation:

   ```bash
   python -c "import reviewlab; print(reviewlab.__version__)"   # expect 1.2.16
   python -m reviewlab verify-sources                            # expect: All vendored source hashes match
   ```

Model weights are downloaded from Hugging Face on first use.

---

## Baseline experiment

Generates protections at epsilon 8/255 and 16/255 with the IP2P encoder, edits the protected images with IP2P (50 steps, guidance 7.5, image guidance 1.5, seeds 0/1/2), computes the eight perceptual metrics, and writes an HTML report.

```bash
bash scripts/machine1_baseline.sh
```

The script uses the bundled 100-image cohort in `pilot/manifest.json` by default. To use a different manifest, pass its path:

```bash
bash scripts/machine1_baseline.sh path/to/manifest.json
```

The report is written to `reports/baseline/ip2p/index.html`.

---

## Ablation experiments

Runs the two ablation studies on the frozen 100-image cohort (70 human, 15 animal, 15 object) with IP2P at epsilon 8/255 and 16/255:

- **Objective/component:** both KL directions, prior vs. clean-image reference, and mean-only, variance-only and joint objective terms.
- **Target distribution:** the original cross-entropy objective with alternative target distributions (variance settings, shifted/clean means, and covariance alternatives).

Run both studies one after the other:

```bash
bash scripts/machine2_ablations.sh both pilot/manifest.json
```

Or run a single study:

```bash
bash scripts/machine2_ablations.sh objective pilot/manifest.json
bash scripts/machine2_ablations.sh target pilot/manifest.json
```

Reports are written to `reports/objective_ablation/ip2p/index.html` and `reports/target_distribution/ip2p/index.html`. Completed tasks are reused when a script is rerun. Do not run two copies at once on the same GPU.
