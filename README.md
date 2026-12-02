# Coal Mine Seismic Bump Screening

煤矿下一班次高能矿震分类预测研究

A machine-learning study of next-shift seismic hazard screening using 2,584 shift-level monitoring records from the UCI Seismic Bumps dataset. It examines how many hazardous shifts each model can identify when the number of records available for review is limited.

**Research report (Chinese):** [Read PDF](论文/煤矿下一班次高能矿震分类预测研究_文献与格式修订版.pdf) · [Download PDF](https://raw.githubusercontent.com/junjie-yang11/coal-mine-seismic-bump-screening/main/%E8%AE%BA%E6%96%87/%E7%85%A4%E7%9F%BF%E4%B8%8B%E4%B8%80%E7%8F%AD%E6%AC%A1%E9%AB%98%E8%83%BD%E7%9F%BF%E9%9C%87%E5%88%86%E7%B1%BB%E9%A2%84%E6%B5%8B%E7%A0%94%E7%A9%B6_%E6%96%87%E7%8C%AE%E4%B8%8E%E6%A0%BC%E5%BC%8F%E4%BF%AE%E8%AE%A2%E7%89%88.pdf) · [Download Word](https://raw.githubusercontent.com/junjie-yang11/coal-mine-seismic-bump-screening/main/%E8%AE%BA%E6%96%87/%E7%85%A4%E7%9F%BF%E4%B8%8B%E4%B8%80%E7%8F%AD%E6%AC%A1%E9%AB%98%E8%83%BD%E7%9F%BF%E9%9C%87%E5%88%86%E7%B1%BB%E9%A2%84%E6%B5%8B%E7%A0%94%E7%A9%B6_%E6%96%87%E7%8C%AE%E4%B8%8E%E6%A0%BC%E5%BC%8F%E4%BF%AE%E8%AE%A2%E7%89%88.docx)

[Key results](#key-results) · [Study design](#study-design) · [Code and evidence](#code-and-evidence) · [Reproduce the checks](#reproduce-the-checks) · [中文简介](#中文简介)

## Key results

All four classifiers achieved a mean outer-fold average precision (AP) above the constant-score baseline of 0.0658. Random forest had the highest mean AP (0.2320), closely followed by RBF-SVM (0.2295).

| Model | Mean AP | Frozen threshold: detected / selected | Equal quota: detected / 515 selected |
| --- | ---: | ---: | ---: |
| Constant-score baseline | 0.0658 | 0 / 0 | — |
| Logistic regression (LR) | 0.2209 | 94 / 481 | 98 |
| Random forest (RF) | 0.2320 | 118 / 701 | 100 |
| RBF-SVM | 0.2295 | 102 / 601 | 94 |
| XGBoost | 0.2039 | 97 / 611 | 90 |

AP is averaged across the five outer test folds. Detections count true positives among the 170 positive-labelled records. The equal-quota comparison selects the highest-scoring 20% within each fold (103 records per fold, 515 per model).

At the training-selected thresholds, RF captured 24 more hazardous records than LR while selecting 220 additional records for review. At the common workload, RF captured 100 of the 170 positives and LR captured 98. This shows how review workload affects the interpretation of detection differences in this dataset.

![Detection and review workload at frozen thresholds and a common quota](图件/图8_检出与复核名额/图8_检出与复核名额.png)

*Figure 8. Left: detections and review workload at each model's frozen threshold. Right: detected (coloured) and missed (grey) positive records at an equal quota.*

[Five-fold model results](实验/results/model_summary.csv) · [Equal-quota results at 10%, 20% and 30%](补充分析/等复核量比较/results/pooled_results.csv) · [Paired fold-level comparisons](补充分析/等复核量比较/results/paired_fold_comparisons.csv)

## Study design

- **Data:** 2,584 records from two longwalls in a Polish coal mine, with 18 predictors and 170 positive labels (6.6%). Inputs include seismic and seismoacoustic indicators, event counts, energy measurements and shift type. A positive label denotes a high-energy seismic bump (> 10⁴ J) in the following shift.
- **Validation:** nested, stratified group cross-validation (five outer folds and five inner folds). Identical input rows stay together. Hyperparameters are chosen using inner-fold AP, and decision thresholds are selected by maximising F₂ on training out-of-fold scores.
- **Screening:** saved outer-test scores are ranked separately within each fold to compare models at common review quotas. Ground-truth test labels are used to evaluate detections, false positives and missed positives.

The engineering implication is that model assessment should report detection alongside the number of records requiring review. This is a retrospective evaluation within a public dataset. Verified timestamps and workface identifiers are unavailable, and prospective screening performance and real inspection capacity would need field validation.

## Code and evidence

| Research step | Implementation | Saved evidence |
| --- | --- | --- |
| Data audit and nested evaluation | [Experiment protocol](实验/locked_plan.json), [Training script](实验/run_nested.py) | [Data audit](实验/results/data_audit.json), [Fold metrics](实验/results/outer_metrics.csv), [Out-of-fold predictions](实验/results/outer_predictions.csv) |
| Equal-workload screening | [Analysis protocol](补充分析/等复核量比较/analysis_plan.json), [Screening script](补充分析/等复核量比较/code/run_comparison.py) | [Analysis notes](补充分析/等复核量比较/README.md), [Pooled results](补充分析/等复核量比较/results/pooled_results.csv) |
| Figures and report | [Figure 8 script](代码/绘制图8.py), [PDF export](代码/导出PDF.ps1) | [Figure 8 source data](图件/图8_检出与复核名额/图8_检出与复核名额.csv), [Figures](图件/), [Report](论文/) |

```text
论文/          Current report (Word and PDF)
实验/          Data, training, saved models, results and checks
补充分析/      Equal-workload ranking analysis
图件/          Figures, source data and figure checks
代码/          Plotting and report tools
```

## Reproduce the checks

The repository provides the ARFF dataset, locked protocols, fold assignments, selected configurations and thresholds, prediction-level results, and 25 saved fitted models. The recorded training environment uses Python 3.12.14. Run from a cloned copy using the [pinned dependencies](实验/requirements.txt).

```bash
git clone https://github.com/junjie-yang11/coal-mine-seismic-bump-screening.git
cd coal-mine-seismic-bump-screening
python -m pip install -r 实验/requirements.txt
python 实验/test_edges.py
python 实验/verify_nested.py
python 补充分析/等复核量比较/code/verify_comparison.py
```

The model verifier replays saved models and reconciles scores, thresholds and metrics. The screening verifier independently checks ranked lists and counts. Both update verification records in the cloned copy. See the [training record](实验/checks/run.json), [model replay record](实验/checks/verification.json) and [screening verification record](补充分析/等复核量比较/checks/verification.json).

Full model training uses [run_nested.py](实验/run_nested.py) in a fresh experiment directory containing its code, protocol and data. To regenerate Figure 8, use the separate [plotting environment](代码/requirements-绘图.txt) on Windows with Microsoft YaHei and Arial fonts.

```bash
python 代码/绘制图8.py --output ../figure8-rebuild
```

## 中文简介

本研究利用班次监测数据识别下一班次高能矿震危险，统一比较逻辑回归、随机森林、RBF-SVM 和 XGBoost 的预测排序与危险检出。相同复核名额下，随机森林和逻辑回归分别从 170 条阳性记录中检出 100 条和 98 条。这一比较有助于理解有限复核资源下的筛查表现。

[中文论文](论文/) · [等复核量分析说明](补充分析/等复核量比较/README.md) · [本地阅读入口](打开材料.html)

## Data source

Sikora, M. and Wrobel, L. (2010). [Seismic Bumps, UCI Machine Learning Repository](https://doi.org/10.24432/C5W902). Dataset licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [source and licence notes](代码/图件检查工具/来源说明.md) for the bundled figure-checking tools.
