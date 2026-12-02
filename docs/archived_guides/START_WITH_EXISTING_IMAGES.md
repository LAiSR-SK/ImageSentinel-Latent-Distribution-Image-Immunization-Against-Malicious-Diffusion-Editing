# Start with your existing folders — v3.7

**Existing:** Hmin, Hmax, Diff-Protect, DiffusionGuard and DiffVax. **Generate from scratch:** PCA−, PCA+ and EditShield. Do not run the old all-four-method baseline scripts if your Hmin/Hmax images already exist.

## 1. Tell the code where your folders are

Edit `configs/existing_folders.json`. Replace the `/REPLACE/...` paths with your real folders. It lists budgeted methods at epsilon8/16 and one DiffVax entry with epsilon null.

For each entry, set the actual `source_model`, `epsilon`, `folder` and `mask`. The example uses IP2P for model-specific methods; change or duplicate those entries for actual FLUX or SD1.5 conditions. Do not invent a source model. DiffVax uses `model_agnostic`: keep just one entry per configuration, not one per target editor or epsilon. DiffVax has no epsilon constraint; set its epsilon to null. A genuinely unconstrained/unknown budget must be `null`.

Default expected files are `FOLDER/human/image.png`, `FOLDER/animal/image.png` and `FOLDER/object/image.png`. The original and protected names match. If a protected name differs, change `pattern`, for example `{category}/protected_{stem}.png`. For a flat folder use `{name}` only when original filenames are unique across categories. No fuzzy filename matching is performed.

`clean_root` points to the exact originals used to create these protections. `prompt_root` points to the existing `run_log_human.csv`, `run_log_animal.csv` and `run_log_object.csv`, each containing `filename,prompt` rows. Relative config paths are resolved from the JSON file's directory. No original or protected image is resized or clipped.

## 2. Build the CSV automatically, then import

From the extracted package folder, with the environment activated:

```bash
python -m reviewlab prepare-folders --config configs/existing_folders.json --out prepared_study
python -m reviewlab import --manifest prepared_study/manifest.json --csv prepared_study/import.csv --out runs/existing
export STUDY_MANIFEST="$(pwd)/prepared_study/manifest.json"
```

This selects 70 human,15 animal,15 object originals common to applicable folder entries within each category. It creates:

- `prepared_study/manifest.json`: the shared image list and prompts.
- `prepared_study/import.csv`: method/model/epsilon labels and matched file paths.
- `prepared_study/folder_audit.csv`: missing or invalid pairs.

If too few valid common images exist, it stops without creating a partial study. Inspect the audit, correct the configuration and use a fresh output folder. An intentionally smaller study can use `--counts HUMAN ANIMAL OBJECT`; document that change. Selection is seeded, not based on protection results. Pair checks cannot prove historical provenance: supply the actual originals, not merely same-sized files.

The import CSV contains absolute paths, so import on the machine where those paths exist. Then copy the complete `prepared_study` and `runs/existing` directories to the other machine. The study manifest uses relative clean paths and the imported records are portable with their assets.

## 3. Generate only the new methods

Run the existing smoke tests before full work. The smoke scripts generate tiny temporary Hmin/Hmax cases for integration testing; this does not require regenerating your full existing protections.

Machine 1:

```bash
bash scripts/smoke_gpu.sh "$STUDY_MANIFEST"
python -m reviewlab generate --manifest "$STUDY_MANIFEST" --source ip2p --methods pca_minus,pca_plus --epsilon 8 16 --out runs/pca/ip2p
python -m reviewlab generate --manifest "$STUDY_MANIFEST" --source ip2p --include-editshield --methods editshield_eot_c_official --out runs/editshield
python -m reviewlab edit --roots runs/existing runs/pca/ip2p runs/editshield --out runs/comparison/ip2p --target ip2p --precision fp16 --steps 50 --guidance 7.5 --image-guidance 1.5 --seeds 0 1 2
python -m reviewlab metrics --roots runs/existing runs/pca/ip2p runs/editshield runs/comparison/ip2p --out runs/comparison/ip2p
```

Machine 2:

```bash
bash scripts/smoke_flux_direct.sh "$STUDY_MANIFEST"
python -m reviewlab generate --manifest "$STUDY_MANIFEST" --source flux --methods pca_minus,pca_plus --epsilon 8 16 --out runs/pca/flux
python -m reviewlab edit --roots runs/existing runs/pca/flux --out runs/comparison/flux --target flux --precision nf4 --steps 28 --guidance 3.5 --seeds 0 1 2
python -m reviewlab metrics --roots runs/existing runs/pca/flux runs/comparison/flux --out runs/comparison/flux
```

These edit commands evaluate all supplied existing protections on each target. Reports classify actual model-specific source=target conditions as direct, different sources as transfer, and DiffVax as model-agnostic evaluation. A direct FLUX Hmin/Hmax comparison requires existing FLUX Hmin/Hmax inputs; absent inputs are not invented. EditShield stays on its official IP2P optimization and has no declared epsilon. To transfer newly generated IP2P PCA/EditShield to FLUX, copy those complete roots to machine2 and run `scripts/machine2_transfer.sh` on them.

## 4. Judge last and report

After GPU editing finishes, use the roots that exist on that machine:

```bash
# Machine 1
python -m reviewlab judge --roots runs/comparison/ip2p --out runs/judged/ip2p --quantized
python -m reviewlab report --roots runs/existing runs/pca/ip2p runs/editshield runs/comparison/ip2p runs/judged/ip2p --out reports/comparison/ip2p

# Machine 2
python -m reviewlab judge --roots runs/comparison/flux --out runs/judged/flux --quantized
python -m reviewlab report --roots runs/existing runs/pca/flux runs/comparison/flux runs/judged/flux --out reports/comparison/flux
```

Open the report's `index.html`. The same DiffVax protection IDs are reused on both editors, with distinct target-edit records. All eight metrics and source/method/epsilon folder labels remain.

The objective, target, removal, diagnostic and human-study commands remain available. For all-method removal, use `runs/existing runs/pca/ip2p runs/editshield` as source roots instead of regenerating Hmin/Hmax. For diagnostics including DiffVax, choose an explicit common encoder such as `--encoder ip2p`; `--encoder source` cannot choose a single source encoder for a model-agnostic method.

DiffusionGuard entries in the template have categories=["human"] and mask="mask". No animal/object DiffusionGuard files are required. Use COMPLETE_RUN_GUIDE.html for all current commands.
