PHASE 12 - RUN THE GENERATED SCENARIOS

Folder: C:\Users\chors\Desktop\template\phase12
Put here: step3_worker_signals.py, step4_orchestrator.py, step15_check_runs.py (this phase's versions).
The phase3 originals stay untouched. The new worker behaves exactly like the old one unless
--params-file is given.

Environment: scenic-env-37 (NOT vae-env), CARLA as for the baseline.

1) Simulate the 850 generated failure scenes (17 test templates x seeds 0-49), about 2-3 hours:
   python .\step4_orchestrator.py --templates from-file --seed-count 50 --params-file ..\phase11\generated\generated_prior.jsonl --output runs_vae.jsonl --raw-dir raw_vae --carla-exe <the same CARLA path you used for the baseline>
   If it stops, run the same command again: finished runs are not repeated.

2) Label them with the unchanged Phase 4 script (about 30 s):
   python ..\phase4\step5_label_runs.py --runs runs_vae.jsonl --raw-dir raw_vae --out-runs run_labels_vae.csv --out-templates template_metrics_vae.csv

3) Check and log everything:
   python .\step15_check_runs.py --runs runs_vae.jsonl --generated ..\phase11\generated\generated_prior.jsonl --labels run_labels_vae.csv --baseline-runs ..\phase3\runs_50.jsonl --baseline-labels ..\phase4\run_labels_50.csv

Send back: the console output of steps 1 (last lines / SUMMARY), 2 and 3, and
check_summary.json, paired_runs.csv, run_labels_vae.csv, template_metrics_vae.csv, runs_vae.jsonl, orchestrator.log
