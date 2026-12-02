# ImageSentinel: Latent-Distribution Image Immunization Against Malicious Diffusion Editing

ImageSentinel protects images against malicious diffusion-based editing by adding small, budget-constrained perturbations that disrupt the latent distribution produced by a diffusion model's image encoder. This repository contains the review-experiment code: protection generation, editing with InstructPix2Pix (IP2P) and FLUX.1 Kontext, purification and removal tests, eight perceptual metrics, and HTML reporting.

---

## Contents

- [Overview](#overview)
- [What is new in v3.16](#what-is-new-in-v316)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Running the experiments](#running-the-experiments)
- [Outputs](#outputs)
- [Testing](#testing)
- [Limitations and notes](#limitations-and-notes)
- [Source provenance](#source-provenance)
- [Further documentation](#further-documentation)

---

## Overview

The study compares protection methods on a frozen 100-image cohort (70 human, 15 animal, 15 object), using a shared 512 x 512 preprocessing pipeline and a shared image/prompt manifest.

| Method | Description |
|---|---|
| **Hmin / Hmax** | The ImagePatriot cross-entropy objective with its original PGD implementation (100 steps, base step size 1/255) |
| **PCA- / PCA+** | Posterior Collapse Attack, using the author loss and attack loop at epsilon 8/255 or 16/255 |
| **EditShield EOT-C** | The released EditShield EOT-C loop (Adam, 30 steps), with no hard epsilon constraint, reported separately |
| **DiffPure** | The author DDPM / GuidedDiffusion sampler, used as a purification (removal) test |
| **Ablations** | Objective/component controls (both KL directions, prior vs. clean reference, mean-only / variance-only / joint terms) and target-distribution controls |

**Editing targets**

| Target | Settings |
|---|---|
| IP2P | Euler ancestral, 50 steps, guidance 7.5, image guidance 1.5 |
| FLUX.1 Kontext-dev | 28 steps, guidance 3.5, NF4 transformer/T5 with bf16 remaining components, evaluated at 512 x 512 |

**Metrics:** DSS, GMSD, HaarPSI, LPIPS, PSNR, SRSIM, VIFp and VSI.

---

## What is new in v3.16

This release adds the following audit fixes:

- Repairs corrupted shared cached clean/original copies.
- Rejects incomplete image-backed success records.
- Restricts category metadata repair to the matching unmasked baseline configurations.
- Displays joint controls in reviewer ablation tables.
- Removes unsupported claims of original-paper verification.

The author objectives and source files are unchanged, and valid result identities from earlier runs are preserved. See [`VALIDATION.md`](VALIDATION.md) and [`AUDIT_V3_12.md`](AUDIT_V3_12.md) for details.

---

## Repository layout

```
.
├── reviewlab/                   Core package: generation, editing, metrics, judging, reporting
├── scripts/                     Shell entry points for each machine and experiment
├── configs/                     Example folder configuration and import template
├── tests/                       pytest suite
├── vendor/                      Vendored author code (DiffPure, PCA, EditShield, ImagePatriot)
│   └── SHA256.json              Hashes used by `python -m reviewlab verify-sources`
├── pilot/                       Bundled pilot images and manifest
├── docs/                        Test logs, reviewer comments, archived guides
├── REPORT_PREVIEW/              Example HTML/CSV report output
├── regenerate_object_png.py     Regenerates object protections as lossless PNG
├── repair_object_coverage.py    Repairs and syncs object coverage across machines
├── COMPLETE_RUN_GUIDE.html      Full installation and execution guide
├── AUTHOR_PROVENANCE.md         Exact upstream sources and every adaptation made
├── VALIDATION.md                Validation summary for this release
├── requirements.txt
└── pytest.ini
```

---

## Installation

1. Create and activate a Python virtual environment.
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

Model weights are downloaded from Hugging Face at runtime and are not bundled. For archival runs, pin `--revision` to a specific commit.

> **Upgrading an existing study:** keep your existing `configs/`, `prepared_study/`, `runs/`, checkpoints and Python environment. Do not overwrite them with the examples in this repository, and do not upgrade packages partway through a study, because runtime changes can produce different result identities.

---

## Running the experiments

The study is split across two GPU machines. The two jobs are independent and can run at the same time.

### Machine 1: object recovery and the IP2P baseline

```bash
bash scripts/machine1_resume.sh
```

This regenerates the 13 JPEG object protections as PNG, checks them against their saved-pixel budgets, imports them, resumes the IP2P comparison, computes all eight metrics, and writes the baseline report.

If the script stops, resume it from the phase that failed:

```bash
bash scripts/machine1_resume.sh recovery   # object regeneration/import
bash scripts/machine1_resume.sh edit       # editing
bash scripts/machine1_resume.sh metrics    # metrics
bash scripts/machine1_resume.sh report     # report generation only
```

### Machine 2: ablation studies

```bash
bash scripts/machine2_ablations.sh
```

This runs the objective/component study and then the target-distribution study on the frozen 100-image cohort, using IP2P at epsilon 8/16. To run a single study:

```bash
bash scripts/machine2_ablations.sh objective
bash scripts/machine2_ablations.sh target
```

Completed valid tasks are reused when a script is rerun. Never run two copies at once on the same GPU.

### Additional scripts

| Script | Purpose |
|---|---|
| `scripts/machine1_baseline.sh`, `machine1_ablations.sh` | Baseline and ablation runs on Machine 1 |
| `scripts/machine2_flux_direct.sh`, `machine2_transfer.sh` | Direct FLUX optimization and FLUX-to-IP2P transfer |
| `scripts/removal_all_methods.sh`, `diffpure_all_methods.sh` | Removal and DiffPure purification tests |
| `scripts/target_distribution.sh` | Target-distribution study |
| `scripts/smoke_gpu.sh`, `smoke_flux_direct.sh` | Quick GPU smoke tests |

See [`COMPLETE_RUN_GUIDE.html`](COMPLETE_RUN_GUIDE.html) for the full sequence, including which folders to copy between machines and the remaining experiments.

---

## Outputs

| Report | Path |
|---|---|
| Object recovery summary | `recovery/object_png/index.html` |
| IP2P baseline comparison | `reports/comparison/ip2p/index.html` |
| Objective/component ablation | `reports/objective_ablation/ip2p/index.html` |
| Target-distribution ablation | `reports/target_distribution/ip2p/index.html` |
| FLUX baseline comparison | `reports/comparison/flux/index.html` |

[`REPORT_PREVIEW/`](REPORT_PREVIEW/) contains an example of the report format.

---

## Testing

```bash
pytest                    # full suite
pytest -m "not metrics"   # skip the metric test that downloads pretrained weights
```

In this release, 151 tests passed, including all eight real perceptual metrics. Test logs are in [`docs/`](docs/).

---

## Limitations and notes

- Full pretrained diffusion and judge execution on GPU was **not** performed as part of the test run.
- FLUX results are at NF4 precision and 512 x 512 resolution. They should be reported as such and do not establish full-precision or native-resolution results.
- PCA results on FLUX are an evaluation extension, not part of the original PCA work.
- The masked PCA adaptation is still pending before final judging.
- The original import provenance and numerical-floor limitations are described in [`COMPLETE_RUN_GUIDE.html`](COMPLETE_RUN_GUIDE.html).

---

## Source provenance

The baseline implementations are vendored from their authors' repositories, pinned to exact revisions and checked by SHA-256:

| Work | Source |
|---|---|
| PCA | [ZhongliangGuo/PosteriorCollapseAttack](https://github.com/ZhongliangGuo/PosteriorCollapseAttack) |
| EditShield | [Allen-piexl/Editshield](https://github.com/Allen-piexl/Editshield) |
| DiffPure | [NVlabs/DiffPure](https://github.com/NVlabs/DiffPure) |
| ImagePatriot | Original project source (`vendor/imagepatriot/`) |

[`AUTHOR_PROVENANCE.md`](AUTHOR_PROVENANCE.md) lists the pinned commits and every integration change. Vendored code keeps its original READMEs and licenses where they were provided. Check the upstream terms before redistributing any vendored code.

---

## Further documentation

- [`COMPLETE_RUN_GUIDE.html`](COMPLETE_RUN_GUIDE.html): current installation and execution guide
- [`AUTHOR_PROVENANCE.md`](AUTHOR_PROVENANCE.md): sources and adaptations
- [`VALIDATION.md`](VALIDATION.md): validation summary
- [`docs/reviewer_comments.md`](docs/reviewer_comments.md): reviewer comments addressed by these experiments
- [`docs/archived_guides/`](docs/archived_guides/): guides from earlier versions
