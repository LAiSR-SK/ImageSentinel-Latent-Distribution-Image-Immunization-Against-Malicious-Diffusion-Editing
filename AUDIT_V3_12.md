# Focused results-integrity audit

Fixed: metadata sync previously accepted an incomplete copy of the repaired objects; failed import records without top-level method could break condition lookup; invalid JSON edit caches blocked retry; a report completeness flag checked LPIPS only; metric caches trusted status=ok without checking all eight values.

New regression tests verify object-copy rejection before metadata changes, asset checking, failed-record lookup, all-eight completeness, corrupt-edit retry preserving completed records, and report flags for partial metrics.

Scientific objectives, image generation, metric calculations and vendored author files unchanged. Exact cache-compatibility aliases retain valid scientific task IDs for the instrumentation, validation and reporting-only update.

Still unverified: actual user object pairs/budgets, user disk contents, GPU model execution. Budget-audit CSV needed. Masked PCA remains a planned separate adaptation, not implemented here. Reports can exist with partial cohort coverage; check counts and missing statuses before interpreting them.
