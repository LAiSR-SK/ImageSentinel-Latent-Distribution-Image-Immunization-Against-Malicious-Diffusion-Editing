# Resume your existing run — v3.9

**Keep the same output folder. Completed edits stay; only missing, failed or corrupt outputs are generated.** The NSFW checker remains disabled for new generation.

## 1. Stop and replace two files

1. Stop the current editing command with Ctrl+C.
2. Extract the v3.9 ZIP into a separate folder.
3. Copy these two files from the extracted package into the matching locations in your existing project, replacing the old files:
   - `reviewlab/edit.py`
   - `reviewlab/report.py`

Keep the rest of your existing project and all result folders. Do not rerun image preparation, import or protection generation.

## 2. Rerun the same editing command

From your existing project folder, with your existing environment activated, run the edit command from Step4 again. **Do not change its output folder, prompts, seeds, steps, precision, model revision or dependencies.**

For the original machine1 IP2P run:

```bash
python -m reviewlab edit --roots runs/existing runs/pca/ip2p runs/editshield --out runs/comparison/ip2p --target ip2p --precision fp16 --steps 50 --guidance 7.5 --image-guidance 1.5 --seeds 0 1 2
```

For the original machine2 FLUX run:

```bash
python -m reviewlab edit --roots runs/existing runs/pca/flux --out runs/comparison/flux --target flux --precision nf4 --steps 28 --guidance 3.5 --seeds 0 1 2
```

Use the command for your machine. If your current run is a smoke test or another study, rerun that study's **edit command**, retaining its existing `--out` and all settings. Do not launch the full multi-stage script just to resume editing.

If you already started a separate `_unfiltered` run, resume that folder to keep its completed edits. This patch does not merge two independently started output folders. The original and `_unfiltered` folders remain separate.

## 3. Check the terminal

- `SKIP completed ...` — existing valid image and record kept unchanged.
- `OK edit ...` — a missing or failed output was generated.
- `Editing summary: ...` — counts of unique outputs kept, generated and failed.

The same counts are saved in `edit_resume_summary.json` inside the output folder. A completely finished run does not load the editor again.

## 4. Continue from metrics

Once editing finishes, run the next metric/report commands from the same study. Example for machine1:

```bash
python -m reviewlab metrics --roots runs/existing runs/pca/ip2p runs/editshield runs/comparison/ip2p --out runs/comparison/ip2p
python -m reviewlab report --roots runs/existing runs/pca/ip2p runs/editshield runs/comparison/ip2p --out reports/comparison/ip2p
```

Keep transfer and the final VLM judge in their existing planned order. This patch resumes editing; it does not migrate previously completed metrics or judgments between code protocols. If metrics were already computed with an earlier protocol, do not delete them; keep their reports separate rather than combining duplicate protocols.

## What is preserved

The code recognizes the earlier run's result IDs when image-generation settings and recorded runtime match, even though the NSFW-checker setting and code version changed. Completed JSON records and PNGs are not rewritten. New outputs retain those cache identities but separately record their actual `execution_settings`, including the disabled checker and current code. Reports show this execution history instead of claiming every preserved image was generated under the new setting.

If the folder contains multiple compatible historical protocols, it stops rather than choosing one silently. Genuine setting/runtime changes are a different run and are not reused as equivalent work. Existing protections and method separation are unchanged.
