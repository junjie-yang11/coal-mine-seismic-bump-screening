# Next-shift high-energy seismic bump prediction

**煤矿下一班次高能矿震分类预测与模型比较**

Can monitoring records from one mining shift rank the risk of a high-energy seismic bump in the next shift? This study compares logistic regression (LR), random forest (RF), RBF-SVM and XGBoost on the same test folds, then examines how their performance changes when the input information changes.

[Manuscript](#manuscript) · [Study design](#study-design) · [Model comparison](#model-comparison) · [Feature ablation](#feature-ablation) · [Reproducibility](#reproducibility) · [中文简介](#中文简介)

## Manuscript

Final Chinese manuscript · [PDF](论文/煤矿下一班次高能矿震分类预测与模型比较_最终交稿版.pdf) · [Word](论文/煤矿下一班次高能矿震分类预测与模型比较_最终交稿版.docx)

Earlier screening-focused report · [PDF](论文/煤矿下一班次高能矿震分类预测研究_文献与格式修订版.pdf) · [Word](论文/煤矿下一班次高能矿震分类预测研究_文献与格式修订版.docx) · [Historical repository snapshot](https://github.com/junjie-yang11/coal-mine-seismic-bump-screening/tree/8a5ec3f1dac56fa5a2023345d14e4993cb50ae24)

## Study design

- The UCI Seismic Bumps dataset contains 2,584 records from two longwalls in a Polish coal mine. The 18 inputs describe the current shift. A positive label records a seismic bump above 10⁴ J in the following shift. There are 170 positive records (6.58%).
- Each of the five outer test folds is shared by all models. Records with identical complete inputs stay in the same group. The five inner folds within each outer training set select hyperparameters by average precision (AP). AP and ROC-AUC are computed separately on each outer test fold and summarised by their five-fold arithmetic means.
- The input-group comparison reuses the same inner and outer assignments. Models for the 3- and 15-feature groups are tuned and fitted separately. The 18-feature scores come from the verified original experiment.

[Original protocol](实验/locked_plan.json) · [Ablation protocol and field lists](补充分析/特征消融/locked_ablation_plan.json)

## Model comparison

RF achieved the highest mean AP on the full set of 18 inputs. Its lead over RBF-SVM was 0.0025, and the leading model varied across folds.

| Model | Mean AP | Mean ROC-AUC |
| --- | ---: | ---: |
| LR | 0.2209 | 0.7633 |
| RF | 0.2320 | 0.7671 |
| RBF-SVM | 0.2295 | 0.7619 |
| XGBoost | 0.2039 | 0.7498 |
| Constant-score baseline | 0.0658 | 0.5000 |

![Fold-level AP for the four models and paired differences from RF](图件/模型比较版/fig04.png)

[Full-input summary](实验/results/model_summary.csv) · [Outer-fold metrics](实验/results/outer_metrics.csv) · [Archived model replay](实验/checks/verification.json)

## Feature ablation

Three inputs contain the existing seismic, seismoacoustic and GMax hazard grades. The other 15 describe event counts, energy, GMax statistics and shift type. The full input set combines both groups.

| Model | AP, 18 inputs | AP, grades only | AP, other 15 inputs | AP change, 18 minus 15 |
| --- | ---: | ---: | ---: | ---: |
| LR | 0.2209 | 0.0836 | 0.2201 | +0.0008 |
| RF | 0.2320 | 0.0831 | 0.2150 | +0.0170 |
| RBF-SVM | 0.2295 | 0.0870 | 0.2135 | +0.0160 |
| XGBoost | 0.2039 | 0.0833 | 0.2134 | −0.0095 |

The full set improved AP over the grades-only set in all 20 model–fold pairs. The comparison with the other 15 inputs gave 11 positive differences, eight negative differences and one tie. LR led by mean AP in the 15-feature group, while RF had the highest mean ROC-AUC (0.7771) for the same inputs.

![Five outer-fold AP values and means for each model in the three input groups](图件/模型比较版/fig05.png)

[Mean results](补充分析/特征消融/results/model_comparison.csv) · [Paired AP differences](补充分析/特征消融/results/paired_fold_differences.csv) · [Paired difference figure](图件/模型比较版/fig06.png)

## Supplementary classification evaluation

Each outer fold uses the threshold that maximised F₂ on training out-of-fold scores for that model. RF detected 118 positive records with 583 false positives. LR detected 94 with 387 false positives. When each model selected the top 20% within each fold, RF and LR detected 100 and 98 positives, respectively, out of 515 records selected per model.

[Equal-quota analysis and verification](补充分析/等复核量比较/README.md) · [Classification figure, Fig. A3](图件/模型比较版/figA3.png)

## Reproducibility

| Evidence | Entry point |
| --- | --- |
| Baseline data, validation and fitted models | [Original experiment](实验/), including the original fold assignments, 25 fitted models and validation records |
| Locked ablation, saved predictions and replay | [Feature ablation guide](补充分析/特征消融/README.md) |
| Table 4 and manuscript figures | [Figure numbering and rebuild guide](图件/模型比较版/README.md) |
| Manuscript and previous report | [Word and PDF](#manuscript) |

For the ablation archive, the replay uses saved scores and the original fold assignments to check metrics, input groups and selection records. Model fitting can be run separately in the locked environment. Instructions and input paths are in the ablation guide.

## 中文简介

本研究使用煤矿当前班次的监测数据，对下一班次高能矿震进行危险排序。在共享的嵌套交叉验证分区下比较四种分类模型，再对照完整 18 项输入、3 个危险等级字段及其余 15 项班次信息。完整输入下 RF 的平均 AP 最高（0.2320），其余 15 项输入下 LR 领先（0.2201）。冻结阈值和等复核名额分析用于补充说明分数如何转化为危险检出。

## Data source

Sikora, M. and Wrobel, L. (2010). [Seismic Bumps, UCI Machine Learning Repository](https://doi.org/10.24432/C5W902). Dataset licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [figure-checking tool attribution](代码/图件检查工具/来源说明.md).
