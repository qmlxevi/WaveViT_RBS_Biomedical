# Results

All numbers, tables and figures on this page are written by `scripts/make_results.py` from the run folders; none is typed by hand. The runs are made with the configurations in [`configs/wavevit/`](../configs/wavevit) (see [Reproduce](#reproduce)).

**Contents:** [Protocol](#protocol) · [Backbones](#the-backbones-on-the-same-folds) · [Heads](#heads-on-the-wave-vit-embedding) · [Every configuration](#every-configuration) · [Fusion](#combining-the-planes) · [Embeddings](#why-a-head-cannot-add-much) · [Circuit layout](#what-the-circuit-layout-changes) · [Wavelets alone](#wavelets-without-the-transformer) · [Fixed split](#the-original-fixed-split) · [Reproduce](#reproduce)

## Protocol

- **Data.** 681 LIDC-IDRI nodules from 433 CT series (335 malignant); the central 32×32 slice of each plane, min–max scaled and normalised to [−1, 1].
- **Splits.** 15 test folds: 3 repetitions of 5-fold cross-validation, **grouped by CT series** and stratified by class; inside each training part a further series-grouped split keeps about 20% for validation. No test nodule shares a scan with a training nodule. Every model is trained and tested on the same folds.
- **Models.** The Wave-ViT (942,850 weights) is retrained in every fold and plane with the training recipe of the original training script. The heads are fitted on its 128-dimensional embedding after standardised PCA to k ∈ {2, 4, 8, 16, 32, 64} components, on the same training and validation nodules. A star (\*) marks the configuration chosen per fold on **validation** AUC.
- **Statistics.** Differences are paired over the folds, model minus reference. Intervals are 95% corrected resampled t intervals (Nadeau and Bengio, 2003), which allow for the overlap of training sets; *p*<sub>TOST</sub> tests equivalence within ±0.02 AUC; Holm adjusts within a plane. "Wins" counts the folds in which the model is ahead.

## The backbones on the same folds

Mean test AUC over the folds [95% CI], and paired differences to the Wave-ViT [95% CI] with the number of folds won. ViT1 is the small transformer of the IJCARS article (10,290 weights), trained on the same folds and slices. *Haar + PCA 16 + LR* is logistic regression on 16 principal components of the slice's fixed two-level Haar coefficients: nothing is learned before it.

| Plane | Wave-ViT AUC | ViT1 AUC | Haar + PCA 16 + LR AUC | ViT1 − Wave-ViT (wins) | Haar − Wave-ViT (wins) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Axial | 0.895 [0.850, 0.939] | 0.914 [0.872, 0.956] | 0.905 [0.866, 0.944] | +0.019 [−0.004, +0.042] (13/15) | +0.010 [−0.008, +0.029] (10/15) |
| Sagittal | 0.890 [0.855, 0.926] | 0.910 [0.876, 0.944] | 0.895 [0.856, 0.934] | +0.020 [−0.001, +0.041] (14/15) | +0.005 [−0.026, +0.036] (8/15) |
| Coronal | 0.890 [0.851, 0.930] | 0.904 [0.863, 0.945] | 0.902 [0.863, 0.941] | +0.014 [−0.011, +0.039] (11/15) | +0.012 [−0.017, +0.040] (10/15) |

![Test AUC per fold of the three backbones](images/results_folds.png)

*Each dot is one test fold; grey lines join the same fold; bars are medians.*

## Heads on the Wave-ViT embedding

Each head against the Wave-ViT's own classifier, per plane. The WaveViT-RBS head, the RBS head of the IJCARS article, the control with a free first layer and the two logistic regressions are chosen per fold on validation AUC among their configurations.

**Axial**

| Model | AUC [95% CI] | Accuracy [95% CI] | ΔAUC vs Wave-ViT [95% CI] | p (Holm) | p (TOST) | wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Wave-ViT, its own classifier** | 0.895 [0.850, 0.939] | 0.826 [0.784, 0.869] | reference |  |  |  |
| ViT1 (IJCARS), its own classifier | 0.914 [0.872, 0.956] | 0.840 [0.797, 0.884] | +0.019 [−0.004, +0.042] | 0.75 | 0.47 | 13/15 |
| logistic regression, all 128 dims | 0.890 [0.850, 0.930] | 0.822 [0.776, 0.868] | −0.005 [−0.024, +0.013] | 1.00 | 0.054 | 6/15 |
| WaveViT-RBS head* | 0.876 [0.828, 0.923] | 0.820 [0.774, 0.867] | −0.019 [−0.044, +0.006] | 0.91 | 0.47 | 1/15 |
| RBS head (IJCARS)* | 0.884 [0.834, 0.935] | 0.829 [0.784, 0.874] | −0.010 [−0.026, +0.005] | 0.91 | 0.10 | 3/15 |
| same MLP, free first layer* | 0.871 [0.816, 0.926] | 0.821 [0.777, 0.865] | −0.024 [−0.057, +0.009] | 0.91 | 0.60 | 2/15 |
| logistic regression on z* | 0.892 [0.848, 0.935] | 0.827 [0.776, 0.877] | −0.003 [−0.021, +0.014] | 1.00 | 0.030 | 8/15 |
| logistic regression on z/‖z‖* | 0.873 [0.826, 0.919] | 0.827 [0.783, 0.871] | −0.022 [−0.047, +0.003] | 0.74 | 0.57 | 1/15 |
| QSVM, ZZ feature map, 10 PCs | 0.880 [0.840, 0.921] | 0.817 [0.774, 0.861] | −0.015 [−0.034, +0.005] | 0.91 | 0.28 | 3/15 |
| SVM, RBF kernel, 10 PCs | 0.882 [0.839, 0.925] | 0.822 [0.782, 0.861] | −0.013 [−0.037, +0.012] | 0.91 | 0.27 | 3/15 |

**Sagittal**

| Model | AUC [95% CI] | Accuracy [95% CI] | ΔAUC vs Wave-ViT [95% CI] | p (Holm) | p (TOST) | wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Wave-ViT, its own classifier** | 0.890 [0.855, 0.926] | 0.813 [0.764, 0.862] | reference |  |  |  |
| ViT1 (IJCARS), its own classifier | 0.910 [0.876, 0.944] | 0.837 [0.801, 0.873] | +0.020 [−0.001, +0.041] | 0.55 | 0.49 | 14/15 |
| logistic regression, all 128 dims | 0.883 [0.849, 0.917] | 0.818 [0.778, 0.858] | −0.007 [−0.029, +0.015] | 1.00 | 0.11 | 6/15 |
| WaveViT-RBS head* | 0.871 [0.833, 0.909] | 0.819 [0.778, 0.859] | −0.020 [−0.052, +0.013] | 1.00 | 0.49 | 4/15 |
| RBS head (IJCARS)* | 0.881 [0.842, 0.920] | 0.813 [0.765, 0.861] | −0.010 [−0.023, +0.004] | 1.00 | 0.061 | 2/15 |
| same MLP, free first layer* | 0.877 [0.849, 0.905] | 0.815 [0.765, 0.866] | −0.013 [−0.032, +0.006] | 1.00 | 0.23 | 2/15 |
| logistic regression on z* | 0.890 [0.856, 0.925] | 0.817 [0.777, 0.857] | −0.000 [−0.010, +0.009] | 1.00 | <0.001 | 8/15 |
| logistic regression on z/‖z‖* | 0.874 [0.834, 0.913] | 0.817 [0.773, 0.862] | −0.017 [−0.040, +0.006] | 1.00 | 0.38 | 3/15 |
| QSVM, ZZ feature map, 10 PCs | 0.877 [0.837, 0.916] | 0.814 [0.766, 0.863] | −0.013 [−0.039, +0.012] | 1.00 | 0.30 | 4/15 |
| SVM, RBF kernel, 10 PCs | 0.883 [0.856, 0.910] | 0.818 [0.775, 0.862] | −0.007 [−0.027, +0.013] | 1.00 | 0.091 | 3/15 |

**Coronal**

| Model | AUC [95% CI] | Accuracy [95% CI] | ΔAUC vs Wave-ViT [95% CI] | p (Holm) | p (TOST) | wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Wave-ViT, its own classifier** | 0.890 [0.851, 0.930] | 0.814 [0.752, 0.876] | reference |  |  |  |
| ViT1 (IJCARS), its own classifier | 0.904 [0.863, 0.945] | 0.832 [0.778, 0.885] | +0.014 [−0.011, +0.039] | 1.00 | 0.30 | 11/15 |
| logistic regression, all 128 dims | 0.884 [0.841, 0.928] | 0.816 [0.763, 0.868] | −0.006 [−0.026, +0.014] | 1.00 | 0.077 | 6/15 |
| WaveViT-RBS head* | 0.877 [0.839, 0.916] | 0.821 [0.773, 0.869] | −0.013 [−0.029, +0.003] | 0.74 | 0.17 | 2/15 |
| RBS head (IJCARS)* | 0.875 [0.830, 0.919] | 0.819 [0.767, 0.872] | −0.015 [−0.040, +0.009] | 1.00 | 0.34 | 3/15 |
| same MLP, free first layer* | 0.869 [0.834, 0.904] | 0.813 [0.763, 0.862] | −0.021 [−0.043, +0.000] | 0.48 | 0.54 | 0/15 |
| logistic regression on z* | 0.889 [0.848, 0.931] | 0.824 [0.778, 0.870] | −0.001 [−0.016, +0.014] | 1.00 | 0.008 | 9/15 |
| logistic regression on z/‖z‖* | 0.869 [0.829, 0.909] | 0.817 [0.765, 0.869] | −0.021 [−0.045, +0.003] | 0.64 | 0.53 | 2/15 |
| QSVM, ZZ feature map, 10 PCs | 0.880 [0.842, 0.917] | 0.802 [0.749, 0.856] | −0.011 [−0.035, +0.013] | 1.00 | 0.21 | 4/15 |
| SVM, RBF kernel, 10 PCs | 0.881 [0.847, 0.916] | 0.813 [0.771, 0.854] | −0.009 [−0.034, +0.016] | 1.00 | 0.17 | 5/15 |

![Key paired comparisons of both studies](images/results_forest.png)

*Mean paired AUC difference over the folds with its corrected 95% interval; the grey band is the equivalence margin ±0.02. The ViT1 rows use the ViT1 run on the same folds.*

## Every configuration

Over the three planes, 141 head configurations were compared with the Wave-ViT: **0 significantly better**, 0 significantly worse (Holm), and 23 equivalent within ±0.02. All 36 configurations of the WaveViT-RBS head have a lower mean AUC than the Wave-ViT (from −0.012 to −0.037).

![AUC difference to the Wave-ViT against k](images/results_delta_k.png)

<details><summary>The full grid: mean AUC (difference to the Wave-ViT) of every configuration</summary>

| Model | Axial | Sagittal | Coronal |
| --- | ---: | ---: | ---: |
| `paper_k2_h2` | 0.865 (−0.030) | 0.860 (−0.030) | 0.856 (−0.034) |
| `paper_k2_h4` | 0.865 (−0.030) | 0.856 (−0.035) | 0.854 (−0.037) |
| `paper_k4_h2` | 0.870 (−0.025) | 0.864 (−0.026) | 0.861 (−0.029) |
| `paper_k4_h4` | 0.870 (−0.025) | 0.865 (−0.026) | 0.856 (−0.034) |
| `paper_k8_h2` | 0.874 (−0.021) | 0.870 (−0.020) | 0.869 (−0.021) |
| `paper_k8_h4` | 0.883 (−0.012) | 0.865 (−0.025) | 0.871 (−0.019) |
| `paper_k16_h2` | 0.871 (−0.024) | 0.869 (−0.021) | 0.870 (−0.021) |
| `paper_k16_h4` | 0.876 (−0.019) | 0.875 (−0.015) | 0.864 (−0.026) |
| `paper_k32_h2` | 0.879 (−0.016) | 0.872 (−0.019) | 0.868 (−0.022) |
| `paper_k32_h4` | 0.880 (−0.015) | 0.876 (−0.015) | 0.877 (−0.013) |
| `paper_k64_h2` | 0.868 (−0.027) | 0.871 (−0.020) | 0.870 (−0.021) |
| `paper_k64_h4` | 0.878 (−0.017) | 0.874 (−0.017) | 0.874 (−0.016) |
| `qopc_k2_h2` | 0.862 (−0.033) | 0.863 (−0.028) | 0.856 (−0.034) |
| `qopc_k4_h2` | 0.885 (−0.010) | 0.877 (−0.013) | 0.868 (−0.022) |
| `qopc_k4_h4` | 0.887 (−0.008) | 0.881 (−0.010) | 0.866 (−0.024) |
| `qopc_k8_h2` | 0.882 (−0.013) | 0.880 (−0.010) | 0.870 (−0.020) |
| `qopc_k8_h4` | 0.882 (−0.013) | 0.881 (−0.009) | 0.876 (−0.014) |
| `qopc_k16_h2` | 0.885 (−0.010) | 0.883 (−0.008) | 0.878 (−0.012) |
| `qopc_k16_h4` | 0.884 (−0.011) | 0.881 (−0.009) | 0.877 (−0.014) |
| `qopc_k32_h2` | 0.891 (−0.004) | 0.884 (−0.007) | 0.879 (−0.011) |
| `qopc_k32_h4` | 0.889 (−0.005) | 0.884 (−0.006) | 0.879 (−0.011) |
| `qopc_k64_h2` | 0.760 (−0.134) | 0.784 (−0.107) | 0.827 (−0.063) |
| `qopc_k64_h4` | 0.865 (−0.030) | 0.883 (−0.008) | 0.882 (−0.009) |
| `ctrl_k2_h2` | 0.858 (−0.037) | 0.845 (−0.046) | 0.855 (−0.035) |
| `ctrl_k2_h4` | 0.860 (−0.035) | 0.851 (−0.039) | 0.858 (−0.033) |
| `ctrl_k4_h2` | 0.867 (−0.028) | 0.868 (−0.023) | 0.865 (−0.025) |
| `ctrl_k4_h4` | 0.873 (−0.022) | 0.876 (−0.014) | 0.866 (−0.024) |
| `ctrl_k8_h2` | 0.869 (−0.026) | 0.868 (−0.022) | 0.865 (−0.025) |
| `ctrl_k8_h4` | 0.875 (−0.020) | 0.876 (−0.014) | 0.876 (−0.015) |
| `ctrl_k16_h2` | 0.868 (−0.027) | 0.866 (−0.025) | 0.858 (−0.033) |
| `ctrl_k16_h4` | 0.873 (−0.022) | 0.873 (−0.017) | 0.869 (−0.021) |
| `ctrl_k32_h2` | 0.867 (−0.028) | 0.868 (−0.022) | 0.862 (−0.028) |
| `ctrl_k32_h4` | 0.881 (−0.014) | 0.871 (−0.019) | 0.876 (−0.014) |
| `ctrl_k64_h2` | 0.865 (−0.030) | 0.865 (−0.026) | 0.860 (−0.030) |
| `ctrl_k64_h4` | 0.879 (−0.016) | 0.878 (−0.012) | 0.876 (−0.014) |
| `linear_k2` | 0.894 (−0.001) | 0.890 (−0.001) | 0.890 (−0.000) |
| `linear_k4` | 0.893 (−0.002) | 0.888 (−0.002) | 0.888 (−0.002) |
| `linear_k8` | 0.889 (−0.006) | 0.881 (−0.010) | 0.886 (−0.005) |
| `linear_k16` | 0.889 (−0.006) | 0.884 (−0.007) | 0.885 (−0.005) |
| `linear_k32` | 0.893 (−0.002) | 0.887 (−0.003) | 0.886 (−0.004) |
| `linear_k64` | 0.892 (−0.002) | 0.890 (−0.000) | 0.887 (−0.003) |
| `linearN_k2` | 0.866 (−0.029) | 0.861 (−0.029) | 0.853 (−0.038) |
| `linearN_k4` | 0.878 (−0.017) | 0.873 (−0.017) | 0.861 (−0.030) |
| `linearN_k8` | 0.873 (−0.022) | 0.866 (−0.025) | 0.865 (−0.025) |
| `linearN_k16` | 0.870 (−0.025) | 0.869 (−0.022) | 0.863 (−0.027) |
| `linearN_k32` | 0.876 (−0.018) | 0.868 (−0.022) | 0.870 (−0.020) |
| `linearN_k64` | 0.878 (−0.017) | 0.871 (−0.020) | 0.870 (−0.020) |
| `linear_full` | 0.890 (−0.005) | 0.883 (−0.007) | 0.884 (−0.006) |

</details>

## Combining the planes

Late fusion combines the three planes' probabilities of one model; each rule is compared with the axial Wave-ViT, the best single-plane model.

| Model and rule | AUC [95% CI] | ΔAUC vs axial Wave-ViT [95% CI] | p | wins |
| --- | ---: | ---: | ---: | ---: |
| Wave-ViT, its own classifier: mean | 0.913 [0.877, 0.949] | +0.018 [−0.001, +0.037] | 0.056 | 15/15 |
| Wave-ViT, its own classifier: AUC-weighted mean | 0.913 [0.877, 0.949] | +0.018 [−0.000, +0.037] | 0.053 | 15/15 |
| Wave-ViT, its own classifier: majority vote | 0.883 [0.843, 0.923] | −0.012 [−0.047, +0.023] | 0.48 | 3/15 |
| Wave-ViT, its own classifier: product | 0.915 [0.878, 0.952] | +0.020 [+0.002, +0.038] | 0.032 | 15/15 |
| logistic regression, all 128 dims: mean | 0.914 [0.879, 0.950] | +0.020 [−0.003, +0.043] | 0.086 | 13/15 |
| logistic regression, all 128 dims: AUC-weighted mean | 0.914 [0.879, 0.950] | +0.019 [−0.004, +0.042] | 0.091 | 13/15 |
| logistic regression, all 128 dims: majority vote | 0.886 [0.851, 0.922] | −0.009 [−0.035, +0.018] | 0.50 | 3/15 |
| logistic regression, all 128 dims: product | 0.915 [0.880, 0.949] | +0.020 [−0.004, +0.044] | 0.100 | 13/15 |
| WaveViT-RBS head (16, 2): mean | 0.909 [0.875, 0.943] | +0.014 [−0.010, +0.038] | 0.23 | 11/15 |
| WaveViT-RBS head (16, 2): AUC-weighted mean | 0.909 [0.875, 0.943] | +0.014 [−0.010, +0.038] | 0.24 | 11/15 |
| WaveViT-RBS head (16, 2): majority vote | 0.885 [0.846, 0.924] | −0.010 [−0.040, +0.020] | 0.49 | 4/15 |
| WaveViT-RBS head (16, 2): product | 0.908 [0.875, 0.942] | +0.014 [−0.011, +0.038] | 0.26 | 11/15 |
| RBS head (16, 2): mean | 0.911 [0.875, 0.946] | +0.016 [−0.004, +0.036] | 0.11 | 12/15 |
| RBS head (16, 2): AUC-weighted mean | 0.910 [0.875, 0.946] | +0.016 [−0.005, +0.036] | 0.12 | 12/15 |
| RBS head (16, 2): majority vote | 0.886 [0.844, 0.928] | −0.009 [−0.043, +0.026] | 0.59 | 3/15 |
| RBS head (16, 2): product | 0.910 [0.874, 0.946] | +0.016 [−0.005, +0.036] | 0.12 | 12/15 |

## Why a head cannot add much

Both learned embeddings are nearly two-dimensional after standardisation: for the Wave-ViT the first principal component carries 75% of the variance and two components 85% (ViT1: 75% and 86%).

![Cumulative explained variance](images/results_spectra.png)

The first component is, almost exactly, the backbone's own decision: its correlation with the backbone's logit (log-odds of malignancy) on the test nodules of each fold of repetition 0 is

| Backbone | \|corr(PC 1, logit)\| | \|corr(PC 2, logit)\| | folds × planes |
| --- | ---: | ---: | ---: |
| ViT1 | 0.994 (lowest 0.986) | 0.07 | 15 |
| Wave-ViT | 0.999 (lowest 0.993) | 0.06 | 15 |

A head on these components therefore starts from the backbone's answer. Logistic regression on them reproduces the backbone, and an orthogonal circuit followed by a linear layer can only re-weight the same, nearly one-dimensional signal.

## What the circuit layout changes

The original description gives two rotation counts for its head: a truncated pyramid of (2k − 1 − k<sub>out</sub>) k<sub>out</sub> / 2 rotations and a full triangle of k (k − 1) / 2 (at k = 64, k<sub>out</sub> = 2: 125 against 2016). Both are implemented (`layout: pyramid_first` and `layout: triangle`). Read on its first wires, the truncated pyramid can only see 4 of its 64 inputs. In every layout the weight an input can carry to the read-out falls off with its distance from the read-out wires:

![Read-out share of each input](images/results_head_reach.png)

Head variants fitted on the same saved embeddings, each against the head it modifies (paired ΔAUC [95% CI]):

| What changes | Models | Axial | Sagittal | Coronal |
| --- | --- | ---: | ---: | ---: |
| components loaded in reverse order (k = 64) | `qopcR_k64_h2` vs `qopc_k64_h2` | +0.127 [−0.168, +0.422] | +0.097 [−0.131, +0.324] | +0.051 [−0.137, +0.239] |
| components loaded in reverse order (k = 16) | `qopcR_k16_h2` vs `qopc_k16_h2` | +0.005 [−0.012, +0.021] | −0.002 [−0.018, +0.015] | +0.001 [−0.012, +0.015] |
| truncated pyramid instead of the triangle (k = 64) | `paperF_k64_h2` vs `paper_k64_h2` | +0.007 [−0.032, +0.047] | +0.005 [−0.020, +0.030] | −0.007 [−0.027, +0.013] |
| WaveViT-RBS head without α (k = 16) | `paperNA_k16_h2` vs `paper_k16_h2` | +0.001 [−0.002, +0.003] | +0.000 [−0.000, +0.000] | −0.001 [−0.007, +0.006] |
| plain instead of standardised PCA (k = 16) | `paperRaw_k16_h2` vs `paper_k16_h2` | −0.005 [−0.018, +0.008] | +0.000 [−0.022, +0.022] | −0.003 [−0.017, +0.012] |
| probability read-out instead of amplitudes | `qopcP_k16_h2` vs `qopc_k16_h2` | −0.001 [−0.017, +0.015] | +0.002 [−0.021, +0.026] | +0.004 [−0.012, +0.019] |
| probabilities estimated from 1,024 shots | `qopcPRs_k16_h2` vs `qopcPR_k16_h2` | −0.001 [−0.009, +0.006] | −0.002 [−0.007, +0.003] | −0.005 [−0.013, +0.002] |
| logistic regression on z/‖z‖ instead of z | `linearN_k16` vs `linear_k16` | −0.019 [−0.044, +0.005] | −0.015 [−0.036, +0.005] | −0.022 [−0.047, +0.004] |
| RBS head against logistic regression on z/‖z‖ | `qopc_k16_h2` vs `linearN_k16` | +0.015 [−0.014, +0.045] | +0.014 [−0.011, +0.039] | +0.015 [−0.009, +0.038] |
| 16-unit MLP against logistic regression | `mlp_k16` vs `linear_k16` | +0.000 [−0.013, +0.014] | +0.003 [−0.012, +0.018] | −0.002 [−0.015, +0.011] |

![Reversed loading repairs the RBS head at large k](images/results_reach.png)

## Wavelets without the transformer

Models on the 1,024 coefficients of a fixed two-level Haar transform of the slice (no transformer, nothing learned before the head), on the same folds. Paired ΔAUC [95% CI] (folds won):

| Haar features, model, compared with | Axial | Sagittal | Coronal |
| --- | ---: | ---: | ---: |
| logistic regression, all 1,024 coefficients | −0.027 [−0.049, −0.005] (1/15) | −0.035 [−0.065, −0.006] (1/15) | −0.024 [−0.067, +0.019] (3/15) |
| logistic regression, 16 components | +0.010 [−0.008, +0.029] (10/15) | +0.005 [−0.026, +0.036] (8/15) | +0.012 [−0.017, +0.040] (10/15) |
| WaveViT-RBS head (16, 2) | +0.017 [−0.011, +0.045] (13/15) | +0.002 [−0.028, +0.033] (8/15) | +0.009 [−0.014, +0.031] (10/15) |
| RBS head (16, 2) | +0.014 [−0.004, +0.033] (13/15) | +0.003 [−0.026, +0.031] (8/15) | +0.008 [−0.018, +0.034] (10/15) |
| WaveViT-RBS head (16, 2): Haar minus Wave-ViT features | +0.041 [−0.002, +0.084] (14/15) | +0.023 [−0.010, +0.057] (12/15) | +0.029 [−0.002, +0.060] (14/15) |
| RBS head (16, 2): Haar minus Wave-ViT features | +0.024 [+0.001, +0.047] (15/15) | +0.010 [−0.019, +0.039] (10/15) | +0.020 [−0.007, +0.047] (13/15) |

## The original fixed split

The original evaluation uses one fixed split (476 training and validation, 205 test nodules), in which 106 test nodules share a CT series with training nodules. Run three times with different seeds, the Wave-ViT alone varies by up to 2.4 points of accuracy. Heads chosen on validation, against the Wave-ViT of the same repetition (DeLong's test for the AUC, exact McNemar for the decisions):

| Plane | Rep. | Wave-ViT AUC | Wave-ViT acc. | WaveViT-RBS head chosen | ΔAUC | DeLong p | only head / only Wave-ViT correct | McNemar p |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Axial | 1 | 0.899 | 0.829 | `paper_k64_h2` | −0.018 | 0.24 | 3/7 | 0.34 |
| Axial | 2 | 0.883 | 0.815 | `paper_k64_h2` | −0.021 | 0.13 | 0/3 | 0.25 |
| Axial | 3 | 0.888 | 0.824 | `paper_k64_h4` | −0.004 | 0.76 | 2/3 | 1.00 |
| Sagittal | 1 | 0.889 | 0.820 | `paper_k16_h2` | −0.017 | 0.20 | 2/4 | 0.69 |
| Sagittal | 2 | 0.884 | 0.834 | `paper_k64_h4` | −0.013 | 0.33 | 4/5 | 1.00 |
| Sagittal | 3 | 0.884 | 0.815 | `paper_k64_h2` | −0.030 | 0.069 | 1/5 | 0.22 |
| Coronal | 1 | 0.882 | 0.820 | `paper_k16_h4` | −0.016 | 0.32 | 4/3 | 1.00 |
| Coronal | 2 | 0.878 | 0.829 | `paper_k8_h4` | −0.006 | 0.74 | 4/5 | 1.00 |
| Coronal | 3 | 0.873 | 0.844 | `paper_k32_h4` | −0.016 | 0.21 | 2/3 | 1.00 |

On one test set of 205 nodules, a difference of one point of accuracy is about 2 nodules; none of these differences is significant (smallest p = 0.069). Conclusions should rest on the grouped cross-validation above.

## Reproduce

```bash
qopc run --config configs/wavevit/arm_b_crossval.yaml        # Wave-ViT + heads, 3 x 5 grouped CV
qopc run --config configs/wavevit/vit1_reference.yaml        # ViT1 of the IJCARS article, same folds
qopc run --config configs/wavevit/wavelet_baseline.yaml      # fixed Haar coefficients, same folds
qopc fit-heads runs/wavevit_arm_b_<stamp> --config configs/wavevit/explore_heads.yaml \
    --keep wavevit --name explore_heads                         # head variants on saved embeddings
qopc run --config configs/wavevit/arm_a_paper_protocol.yaml  # the original fixed split, 3 seeds
python scripts/make_results.py --runs runs --vit1 runs/vit1_reference_<stamp> --data data
```

The cross-validation takes about 4 hours on two CPU cores; it can be split by repetition and merged (`qopc merge-runs`), and an interrupted run resumes with `qopc run --resume <run>`.
