# Input-group comparison

The [locked plan](locked_ablation_plan.json) specifies the three input sets in ARFF order, the original model grids, scoring methods, fingerprints and environment. The original identical-input groups and both levels of fold assignments apply to all three input sets. The 18-feature scores come from the original verified archive. The 3- and 15-feature models were fitted and tuned on their corresponding training folds.

| File | Evidence |
| --- | --- |
| [model_comparison.csv](results/model_comparison.csv) | Five-fold means and mean paired AP differences for Table 4, with the ROC-AUC means reported in Table A6 |
| [outer_fold_metrics.csv](results/outer_fold_metrics.csv) | 60 AP and ROC-AUC pairs for 3 input sets × 4 models × 5 test folds |
| [paired_fold_differences.csv](results/paired_fold_differences.csv) | 20 model–fold rows with both AP contrasts for Fig. 6 |
| [outer_predictions.csv](results/outer_predictions.csv) | 31,008 outer-test scores and their source-row and label alignment |
| [inner_candidates.csv](results/inner_candidates.csv) | 360 tuning candidates and the 40 selected configurations for the two fitted groups |
| [score_tie_audit.csv](results/score_tie_audit.csv) | Distinct scores and tied groups, including the data behind Fig. A7 |
| [preprocessing_audit.csv](results/preprocessing_audit.csv) | Selected features and fitted preprocessing by fold |
| [quality_checks.json](results/quality_checks.json) | Original replay record and SHA-256 fingerprints |

## Verify the saved experiment

Use Python 3.12.14 and install the [locked dependencies](requirements.txt). From the repository root in PowerShell, copy only the CSVs to a fresh output folder. The verifier creates a new `quality_checks.json` there.

```powershell
python -m pip install -r 补充分析/特征消融/requirements.txt
New-Item -ItemType Directory -Path ../ablation-replay
Copy-Item -Path '补充分析/特征消融/results/*.csv' -Destination ../ablation-replay
python 补充分析/特征消融/run_ablation.py verify --source 实验 --plan 补充分析/特征消融/locked_ablation_plan.json --out ../ablation-replay --training-snapshot 补充分析/特征消融/training_runner_snapshot.py
```

This checks the original file fingerprints, group and fold alignment, AP and ROC-AUC from saved predictions, the reported pairwise differences and the logged hyperparameter choices. To fit the two subset groups again, use the archived `run` mode with a fresh output folder.

```powershell
python 补充分析/特征消融/run_ablation.py run --source 实验 --plan 补充分析/特征消融/locked_ablation_plan.json --out ../ablation-refit
```

[Figure and Table 4 rebuild instructions](../../图件/模型比较版/README.md)
