# Source provenance and adaptations

## Exact sources

| Work | Source | Pinned source revision |
|---|---|---|
| ImagePatriot | User-supplied ImagePatriot_2026-D66E.zip | SHA-256 per vendored file in vendor/SHA256.json |
| PCA | https://github.com/ZhongliangGuo/PosteriorCollapseAttack | 03ec8abe2bd112e38d6e67995e05080eb14761d2 |
| EditShield | https://github.com/Allen-piexl/Editshield | 3b90e2b6734c7d870f33d2a5010e32201fdf7e76 |
| DCT-Shield | https://dct-shield.github.io/project-page/ | Discussion only; no implementation |

PCA/EditShield vendored Python files were checked byte-for-byte against the cloned repositories. Original READMEs are retained. No license grant is invented; retain author attribution and check upstream terms before public redistribution.

## Unchanged baseline mathematics

Hmin/Hmax call your original cross-entropy objective and PGD implementation, including random initialization, step schedule, and best-iterate selection. Hmin κ=1. Both use 100 steps and base step 1/255, matching the supplied batch settings. No TV regularizer, mask, or new objective is introduced into these baselines. ImagePatriot model weights follow its reduced-precision load then float32 optimization convention on CUDA.

PCA dynamically extracts the exact `PosteriorCollapseLoss` class and `attack` function without executing path/GPU-dependent module globals. PCA− uses v=1e−8, PCA+ uses v=1 and reverse_direct=True. The author loop does sign ascent, zero initialization, constant 2/255 steps, ε projection, pixel clipping, and final-iterate return. Default 40 steps. We change the declared ε to 8/255 or 16/255, not the objective. The original expression omits an additive constant depending on v; we do NOT add that constant. Its numerical scale is preserved. Tests compare its gradient to Gaussian KL.

EditShield EOT-C uses the exact author `get_emb`: [0,1] input, two posterior samples, latent scaling, random scheduler noise, and concatenated embeddings. On CUDA the VAE uses bf16, with the author fp16 checkpoint revision by default. The transplanted loop is Adam at its default .001 learning rate, 30 steps, negative embedding MSE + .1 pixel MSE, and a final save-time clamp. An executable test compares this adapter against the literal upstream loop with identical RNG state. There is NO hard epsilon constraint in this released loop. Its epsilon is null, and it is optional, separately labeled, and outside the matched-budget baseline scripts. This represents the released EOT-C implementation, not all variants or a reimplementation of the paper's theoretical algorithm. Its scheduler uses the IP2P source model; direct FLUX optimization is rejected. Testing already-produced images on FLUX is allowed as transfer.

## Integration changes

- Remove hard-coded GPU numbers, local paths, unused model loads and unrelated editing/evaluation globals. Freeze VAE parameters while retaining gradients through image input.
- Shared deterministic RGB center-fit 512×512 preprocessing and shared image/prompt manifest. This replaces differing author data loaders/crops. On square input EditShield center crop is identity. This is a common-data comparison, not reproduction of each paper's original dataset.
- Input tensors use contiguous NCHW storage, matching standard batched author data loading. This avoids `.view()` errors in PCA without changing its source.
- Save lossless, rounded RGB PNGs instead of PCA's JPEG output. Validate budget after saving. Different quantization from an author's export is disclosed; no lossy compression is silently introduced.
- Model loader/storage/runtime adaptations; author objectives and optimization updates remain unchanged. `--steps` is an explicitly labeled smoke/experimental override; full scripts use defaults.
- Editing uses one shared evaluation protocol per target, not each baseline author's original editor settings. IP2P: Euler ancestral, 50 steps, guidance7.5, image guidance1.5. FLUX: Kontext-dev, 28 steps, guidance3.5, NF4 transformer/T5 + bf16 remaining components and CPU offload. FLUX `max_area` equals input pixel count and automatic conditioning resize is disabled; evaluation is at 512², not its default preferred ~1024² resolution. NF4/512 results must be described as such and do not establish full-precision/native-resolution results.
- New objective ablations are explicitly separate experimental controls, using analytic diagonal-Gaussian KL with your PGD mechanics. Both KL directions, prior/clean reference, target variance, mean-only and variance-only controls are tested. Inactive predicted parameters are held at clean values. Original Hmin/Hmax remain separate exact CE baselines. KL(reference||prediction) differs from reference-to-prediction CE by reference entropy, a constant for each frozen reference, so its gradients agree; objective values are not numerically equal.

Model weights are downloaded from Hugging Face, not bundled. Pin `--revision` to a commit for archival runs and use a fresh output directory when changing it. Code, settings, image bytes, runtime versions and seeds are recorded. When no revision is provided the current model default branch is used; do not silently resume across changed remote weights. Download caches are not a permanent substitute for a recorded model revision.

## V3 DiffPure and controls
DiffPure source https://github.com/NVlabs/DiffPure, commit985703facc13da38d84bcaf52b3bc5b2ef9906f1. Vendored DDPM/GuidedDiffusion runner, guided_diffusion implementation, configs and licenses are unchanged. The ImageNet256 configuration and checkpoint from the authors README are used. Only input/output resize/range conversion, RNG seeding, path/device configuration and suppression of diagnostic file writes via bs_id=2 are adapter operations. The reverse process is the author sampler. This is the DDPM branch, not the SDE branch.
V3 target controls call original ImagePatriot CE and PGD, modifying only the explicitly declared target distribution. Other baselines remain unchanged. The reconstruction diagnostic uses diffusers AutoencoderKL and transformers CLIP APIs. These are new experiments, not rewritten versions of competing methods.


## V3.2 direct FLUX extension
The direct-FLUX scripts select the existing FLUX VAE loader for PCA−/PCA+ and Hmin/Hmax. No vendored objective or attack formula changed. Labeled output directories and per-condition reporting are orchestration changes. PCA FLUX results must be described as our evaluation extension. A real tiny 16-channel VAE test passes; pretrained FLUX GPU execution remains unverified.
