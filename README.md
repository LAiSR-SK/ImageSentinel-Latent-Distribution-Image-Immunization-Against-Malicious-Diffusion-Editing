# ImagePatriot v3.16 — audited two-machine execution

Open COMPLETE_RUN_GUIDE.html for the current installation and execution instructions.

After installing into the existing project and activating its environment:

- Machine 1: `bash scripts/machine1_resume.sh`
- Machine 2 (ablations not started yet): `bash scripts/machine2_ablations.sh`

The two jobs are independent. Machine 1 recovers the 13 JPEG objects as PNG and resumes IP2P comparison/metrics/reporting. Machine 2 runs both IP2P ablation studies on the frozen 100-image cohort.

New audit fixes: repair corrupted shared cached clean/original copies; reject incomplete image-backed success records; restrict category metadata repair to the matching unmasked baseline configurations; display joint controls in reviewer ablation tables; remove unsupported original-paper verification claims. Author objectives and source files are unchanged. Valid previous result identities are preserved.

151 tests passed, including all eight real perceptual metrics. Full pretrained diffusion/judge GPU execution was not performed here.

Preserve existing configs, prepared_study, runs, checkpoints and environment. Original import provenance and numerical-floor limitations are described in the HTML. Masked PCA adaptation remains pending before final judging.
