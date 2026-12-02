# Before running: select a shared cohort from existing immunized images

1. The included 100-image sample is provisional: it was selected from clean images without checking which existing immunized versions are available. Do not assume its overlap with your existing defenses has been verified.

2. Reuse existing immunized images; do not regenerate them merely because this package is new. Select the common originals first, then generate only missing/new method outputs, such as PCA, for that same selection.

3. Use 70 human, 15 animal and 15 object images where coverage permits. Determine eligibility from file availability and valid pairing, not from which images show better protection or quality. Keep the selected originals and prompts fixed across methods, budgets and machines.

4. Check overlap within each applicable comparison setting. Masked and maskless cases remain separate; a method that does not support a category or setting is marked not applicable, not forced into an artificial comparison. If the shared eligible set is too small for the planned counts, document the shortfall and revise the cohort explicitly before running.

5. Every existing immunized image must be paired with the exact clean image used to generate it, including the same resize/crop and pixel dimensions. Matching filenames or dimensions alone is insufficient. Do not silently crop, resize, clip or regenerate immunized images to fit the supplied sample.

6. The supplied clean sample uses a 512×512 center-fit preprocessing step. Verify that those actual clean pixels match the historical inputs. If they do not, construct the shared manifest from the historical paired clean inputs and generate new methods on those inputs. If historical inputs differ across methods, keep them in separate cohorts instead of describing them as a matched comparison.

7. Once the overlap is confirmed, retain the current manifest only if it already matches. Otherwise revise the cohort before starting: each manifest row must have a unique image ID, category, exact clean-image path, SHA-256 of that clean file and matching prompt. Paths are relative to the manifest directory. Retain original-name/source-hash provenance where available and update category counts. Use the same manifest and clean files on both machines.

8. The prepare command performs clean-image sampling and center-fit preprocessing; it does not automatically find the intersection with existing immunized images. This documentation update does not claim that the overlap check or a new cohort selection has already been performed.

9. Fill the import CSV using the final manifest IDs and the exact existing protected/clean pairs. Preserve method name, source encoder, mask status and original settings/budget. A method with no hard epsilon constraint keeps a null budget; do not relabel it as epsilon8 or16.

10. The importer checks known image IDs, matching dimensions and declared pixel budgets. It cannot establish the historical provenance of an arbitrary pair or guarantee that its clean pixels equal those in the manifest. Perform that check before import. New method generation reads the manifest clean images, whereas imported methods retain their supplied paired clean images.

11. All generation commands must use the approved manifest. The packaged shell scripts default to pilot/manifest.json. Either place the verified manifest and referenced clean files there in a new working copy, or update every relevant command to pass --manifest PATH/manifest.json. Import supports the same flag. Do not regenerate the default sample independently on each machine.

12. After import, inspect the method/category/mask coverage and confirm the selected originals and paired references. Generate the new methods, then run editing, removal, metrics and judging. Changing the cohort after work starts requires separate output roots; never mix old and revised cohorts as one matched experiment.
