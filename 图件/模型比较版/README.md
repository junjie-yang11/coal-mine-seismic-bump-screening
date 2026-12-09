# Model-comparison manuscript figures

The numbering below follows the model-comparison manuscript. The original figure paths and numbering remain in the parent folder for the earlier report. In particular, **current Fig. 5** compares the three input groups. The original Fig. 5 shows precision–recall curves and appears as Fig. A1 here.

| Manuscript item | Figure file | Data or drawing recipe |
| --- | --- | --- |
| Fig. 1 Label distribution and input-shift energy | [PNG](fig01.png) | UCI ARFF and the new rebuild script |
| Fig. 2 Monitoring feature correlations | [PNG](fig02.png) | UCI ARFF and the new rebuild script |
| Fig. 3 Nested evaluation workflow | [PNG](fig03.png) | Original and ablation protocols and the new rebuild script |
| Fig. 4 Model AP by test fold | [PNG](fig04.png) | Original and ablation outer-fold metrics |
| Fig. 5 Three input sets | [PNG](fig05.png) | Ablation outer-fold AP |
| Fig. 6 Paired AP differences | [PNG](fig06.png) | Ablation paired differences |
| Fig. A1 Fold-specific precision–recall curves | [PNG](figA1.png) | Original `fig05_pr_curves` |
| Fig. A2 All model-pair AP differences | [PNG](figA2.png) | Original `fig06_paired_folds` |
| Fig. A3 Frozen thresholds and equal review workloads | [PNG](figA3.png) | [Original Fig. 8 recipe](../../代码/绘制图8.py) and the archived equal-quota results |
| Fig. A4 Outer prediction confusion matrices | [PNG](figA4.png) | Original `fig07_confusion` |
| Fig. A5 Fold workload and shift-type detections | [PNG](figA5.png) | Original `fig09_fold_shift` |
| Fig. A6 Detection patterns of positive records | [PNG](figA6.png) | Original `fig10_overlap` |
| Fig. A7 Number of distinct scores | [PNG](figA7.png) | Ablation score-tie audit |

## Regenerate the current analysis

Run from the repository root in a Python environment with the [model-comparison plotting requirements](../../代码/模型比较图件/requirements.txt). The code uses Microsoft YaHei on Windows or an installed compatible Chinese font. The output directory must be new.

```powershell
python -m pip install -r 代码/模型比较图件/requirements.txt
python 代码/模型比较图件/rebuild.py ../model-comparison-rebuilt
```

This generates `table4.csv` and the current Fig. 1–6 and A7. Table 4 uses each model's five-fold mean AP and the mean of the within-fold differences, computed before rounding. Available PDF and SVG vectors accompany the PNGs in this folder.

Fig. A1, A2 and A4–A6 use the original results and [plotting script](../../代码/绘图.py). The earlier names in the table locate their outputs. Fig. A3 uses the [original Fig. 8 script](../../代码/绘制图8.py). For these recipes use the [original plotting requirements](../../代码/requirements-绘图.txt) and set the output directories outside the checkout to keep the archived files intact.
