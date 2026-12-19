<p align="center"><img src="figures/logos_affiliations.jpg" width="760" alt="TecnoCampus, Universitat Pompeu Fabra, BCN MedTech, Barcelona Supercomputing Center, ICREA"></p>

# Wavelet Vision Transformers and quantum pyramidal circuits for biomedical images

[![tests](https://github.com/qmlxevi/WaveViT_RBS_Biomedical/actions/workflows/tests.yml/badge.svg)](https://github.com/qmlxevi/WaveViT_RBS_Biomedical/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![DOI](https://img.shields.io/badge/DOI-10.1007%2F978--981--92--1546--1__25-blue.svg)](https://doi.org/10.1007/978-981-92-1546-1_25)
![ICMLSC 2026](https://img.shields.io/badge/ICMLSC-2026-orange.svg)
[![QTML 2025 poster](https://img.shields.io/badge/QTML%202025-poster-orange.svg)](https://events.cqt.sg/qtml2025/poster-sessions/index.html)

Code and results of the paper

> X. F. Aragones and M. A. González Ballester. **Quantum Pyramidal Networks on Wave-ViT Embeddings
> for Medical Image Analysis.** In: C. Xu (ed.), *Machine Learning and Soft Computing. ICMLSC 2026*,
> Communications in Computer and Information Science, vol. 2948. Springer, Singapore, 2027.
> [doi:10.1007/978-981-92-1546-1_25](https://doi.org/10.1007/978-981-92-1546-1_25)

The work was also presented as the poster *Wavelet vision transformers and quantum pyramidal networks
for biomedical image analysis* at QTML 2025, the 9th International Conference on Quantum Techniques in
Machine Learning (Singapore, 16–21 November 2025; Poster Session I, ID 202,
[poster list](https://events.cqt.sg/qtml2025/poster-sessions/index.html)). Equation and table numbers
in this repository (Eqs. 8–22, Tables I–III) refer to the extended version shown there; the headline
results of the paper are the best configuration per plane of Table II.

The paper evaluated the pipeline on one fixed split. This repository re-evaluates it with a stricter
protocol: every split keeps all nodules of a CT series on the same side, every configuration is chosen
on validation data, and all models are compared on the same folds. Under this protocol the gains
reported in the paper are not observed ([Results](#results)); the original fixed split is re-run in
[docs/RESULTS.md](docs/RESULTS.md#the-original-fixed-split).

A Wavelet Vision Transformer (Wave-ViT) turns each CT slice of a lung nodule into a 128-number
embedding. Principal component analysis (PCA) keeps a few of its components, and a quantum circuit
of RBS gates, arranged as a pyramid, classifies the nodule as benign or malignant. The circuit is
simulated exactly, so everything runs on an ordinary computer; it can also be exported to
PennyLane.

The repository contains the full pipeline, the paper's quantum head (here called the WaveViT-RBS head) in
both rotation layouts its equations allow, the RBS head of our earlier article (with a small ViT,
[ViTembedd_RBS_Biomedical](https://github.com/qmlxevi/ViTembedd_RBS_Biomedical)) and classical
controls, all evaluated on the same patient-grouped cross-validation folds.

**Contents:** [How it works](#how-it-works) · [Results](#results) · [Quick start](#quick-start) ·
[Configurations](#configurations) · [Your own data](#use-it-on-your-own-data) ·
[Repository](#repository-layout) · [Citation](#citation) · [License](#license) · [Authors](#authors)

---

## How it works

```mermaid
flowchart TB
    subgraph S1["Steps 1–3 · from the CT cube to a few numbers"]
        direction LR
        A["CT nodule<br/>32×32×32 cube"] --> B["3 central slices<br/>axial · sagittal · coronal"] --> C["Wave-ViT per plane<br/>128-d embedding"] --> D["PCA to k features<br/>scaled to length 1"]
    end
    subgraph S2["Steps 4–6 · quantum head and fusion"]
        direction LR
        E["Load into k qubits<br/>unary encoding"] --> F["RBS rotations<br/>k → h outputs"] --> G["Classical layer<br/>2 classes"] --> H["Fusion of the 3 planes<br/>benign / malignant"]
    end
    S1 --> S2
```

### Step 1 · Three views of each nodule

Each nodule is a 32×32×32 CT cube `V` from LIDC-IDRI (681 nodules, 433 CT series). The model looks
at the central slice of each plane, `V[16, :, :]`, `V[:, 16, :]` and `V[:, :, 16]`. Every slice is
min–max scaled and normalised to [−1, 1]; each plane is a separate classification problem.

<p align="center"><img src="figuresPaper/three_planes.png" width="380" alt="The three planes of a lung nodule"></p>

### Step 2 · A Wavelet Vision Transformer per plane

The Wave-ViT cuts the slice into 2×2 patches (256 tokens of width 64), runs two wavelet blocks,
halves the resolution, runs two more at width 128, and averages the final 8×8 map into the
embedding **v** ∈ ℝ¹²⁸ (942,850 weights). Inside every block the keys and values of the attention
come from a one-level Haar transform of the feature map, which halves its resolution without
losing information. On each 2×2 block of a channel,

```math
\begin{pmatrix}\mathrm{LL}\\ \mathrm{LH}\\ \mathrm{HL}\\ \mathrm{HH}\end{pmatrix}
= \frac12\begin{pmatrix}1&1&1&1\\ 1&-1&1&-1\\ 1&1&-1&-1\\ 1&-1&-1&1\end{pmatrix}
\begin{pmatrix} a\\ b\\ c\\ d\end{pmatrix},
\qquad
\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\!\Big(\frac{QK^{\top}}{\sqrt d}\Big)V .
```

The matrix is orthogonal: average pooling would keep only LL/2, while the four bands together keep
everything. An inverse transform returns the mixed bands to full resolution beside the attention
output.

<p align="center"><img src="figuresPaper/wavevit_attention.png" width="460" alt="Wavelet attention block"></p>

### Step 3 · Compress and normalise

The embeddings are standardised and reduced with PCA to k ∈ {2, 4, 8, 16, 32, 64} features, fitted
on the training nodules only. The vector is then scaled to unit length, so that it can be stored in
a quantum state:

```math
\mathbf z = \Pi_k\,S^{-1}(\mathbf v-\boldsymbol\mu)\in\mathbb R^k,\qquad \hat{\mathbf z} = \frac{\mathbf z}{\lVert \mathbf z \rVert}
```

### Step 4 · Load the vector into the circuit

The k numbers go into k qubits with **unary encoding**: ẑⱼ becomes the amplitude of the state in
which only qubit j is 1. An X gate and a chain of k − 1 RBS gates prepare it:

```math
\lvert \hat{\mathbf z} \rangle = \sum_{j=0}^{k-1} \hat z_j \, \lvert 0 \cdots 0\, 1_j\, 0 \cdots 0 \rangle
```

### Step 5 · Orthogonal rotations: two heads

An RBS gate rotates the amplitudes of |01⟩ and |10⟩ of two neighbouring qubits by an angle θ. On
unary states a network of RBS gates is a k×k **orthogonal** matrix U(θ). Two heads are implemented:

| head | rotations | read-out | after the circuit | trainable |
|---|---|---|---|---|
| **WaveViT-RBS head** (`type: paper`) | full triangle, k(k − 1)/2 angles, or the truncated pyramid of its rotation count (`layout: pyramid_first`) | first k<sub>out</sub> wires | scale α, BatchNorm, ReLU, linear layer | angles, α, BN, linear |
| **RBS head of the IJCARS article** (`type: qopc`) | pyramid, (2k − 1 − h)h/2 angles | last h wires | linear layer | angles, linear |

```math
\text{WaveViT-RBS: } p=\sigma\big(W_2\,\mathrm{ReLU}(\mathrm{BN}(\boldsymbol\alpha\odot P_{\text{first}}U(\theta)\hat{\mathbf z}))\big),
\qquad
\text{IJCARS: } p=\sigma\big(W\,P_{\text{last}}U(\theta)\hat{\mathbf z}\big)
```

<p align="center"><img src="figuresPaper/pca_and_quantum_head.png" width="640" alt="PCA and the quantum head"></p>

Two properties of the circuit matter for the results. The rows of P U(θ) are orthonormal, so the
IJCARS head is a linear classifier on ẑ and the WaveViT-RBS head a small perceptron whose first layer
has orthonormal rows (BatchNorm absorbs α). And the weight an input can carry to the read-out falls
off with its distance from the read-out wires, so the order in which the components are loaded
matters (`reverse: true` puts the leading components next to the read-out).

### Step 6 · Classify and combine the planes

The classical layer gives two classes. Each plane gets its own Wave-ViT and head; the three
predictions are fused (mean, AUC-weighted mean, vote or product). Fusion of the embeddings is also
available. The circuit can be simulated in three ways, which agree to machine precision
(`qopc verify`): `unary` (the k×k matrix, used for training), `statevector` (all 2ᵏ amplitudes) and
`pennylane` (a QNode, also with shots).

More detail: [docs/WAVEVIT.md](docs/WAVEVIT.md) (backbone, heads and their properties) and
[docs/METHOD.md](docs/METHOD.md) (the RBS circuit with worked numerical examples).

---

## Results

<!-- results:start -->
Evaluated on 681 nodules from 433 CT series, 15 test folds grouped by CT series (no test nodule shares a scan with a training nodule), every model on the same folds. Mean test AUC, and paired difference to the Wave-ViT [95% corrected interval]:

| Plane | Wave-ViT AUC | WaveViT-RBS head* | RBS head* | logistic regression* | ViT1 (IJCARS) | Haar + PCA + LR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Axial | 0.895 | −0.019 [−0.044, +0.006] | −0.010 [−0.026, +0.005] | −0.003 [−0.021, +0.014] | +0.019 [−0.004, +0.042] | +0.010 [−0.008, +0.029] |
| Sagittal | 0.890 | −0.020 [−0.052, +0.013] | −0.010 [−0.023, +0.004] | −0.000 [−0.010, +0.009] | +0.020 [−0.001, +0.041] | +0.005 [−0.026, +0.036] |
| Coronal | 0.890 | −0.013 [−0.029, +0.003] | −0.015 [−0.040, +0.009] | −0.001 [−0.016, +0.014] | +0.014 [−0.011, +0.039] | +0.012 [−0.017, +0.040] |

\* configuration chosen per fold on validation AUC.

- **No head beats the Wave-ViT.** Of 141 head configurations, none is significantly better and 23 are equivalent within ±0.02 AUC; logistic regression on the same components is equivalent to the Wave-ViT in every plane.
- **Why:** the first principal component of the embedding is the Wave-ViT's own decision (|correlation| 0.999 with its logit), so a head on the components starts from the backbone's answer.
- **The small ViT of the IJCARS article does at least as well**, with about 1% of the weights: ahead in 13, 14, 11 of 15 folds (axial, sagittal, coronal).
- **A fixed wavelet transform does as well as the trained Wave-ViT on average**: logistic regression on 16 principal components of the Haar coefficients differs from it by +0.010, +0.005, +0.012 AUC (axial, sagittal, coronal; none significant).
- **A hardware-faithful head loses nothing measurable**: probabilities estimated from 1,024 shots change the axial AUC by −0.001.
- **Combining the planes helps most**: the best late fusion (product of the three planes' Wave-ViT probabilities) improves on the axial Wave-ViT by +0.020 [+0.002, +0.038].

<p align="center"><img src="docs/images/results_forest.png" width="640" alt="Key paired comparisons"></p>

All tables, figures and the analysis behind these statements: **[docs/RESULTS.md](docs/RESULTS.md)**.

<!-- results:end -->

---

## Quick start

```mermaid
flowchart LR
    A["1 · Clone"] --> B["2 · Install"] --> C["3 · Test<br/>(no data)"] --> D["4 · Get the data"] --> E["5 · Check<br/>the inputs"] --> F["6 · Run"]
```

**1. Get the code**

```bash
git clone https://github.com/qmlxevi/WaveViT_RBS_Biomedical.git
cd WaveViT_RBS_Biomedical
```

**2. Install** (Python 3.10 or newer; a virtual environment is recommended)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[quantum]"          # PyTorch, scikit-learn, PennyLane, ...
```

**3. Check that everything works** (under a minute, on synthetic data; nothing to download)

```bash
qopc run --config configs/synthetic_smoke.yaml
```

**4. Get the data.** Download the folder `cubes_selected/` (681 cubes, one `.npy` file per nodule) from
[Google Drive](https://drive.google.com/drive/folders/1hKr88xRUFkZA641HPnG72sk3kWF0KvDS?usp=sharing)
and place it next to the metadata table:

```
data/
├── infoNodul681.xlsx       (already in the repository)
└── cubes_selected/
    ├── <idop>.npy          32 × 32 × 32, 8-bit
    └── ...
```

**5. Check what the model will see**

```bash
qopc inspect-data --config configs/wavevit/arm_b_crossval.yaml
```

It prints the number of nodules, CT series and classes, and saves `data_inspection/model_inputs.png`
and `data_inspection/plane_cuts.png`.

**6. Run the evaluation**

```bash
qopc run --config configs/wavevit/arm_b_crossval.yaml     # Wave-ViT + every head, 3 × 5 grouped CV
```

This is the main experiment (about 4 hours on a 2-core CPU). It can be spread over processes and
merged, and an interrupted run continues where it stopped:

```bash
qopc run --config configs/wavevit/arm_b_crossval.yaml --set "splits.repeats=[0,1]" experiment.name=wavevit_arm_b_r01
qopc run --config configs/wavevit/arm_b_crossval.yaml --set "splits.repeats=[2]"   experiment.name=wavevit_arm_b_r2
qopc merge-runs runs/wavevit_arm_b_r01_* runs/wavevit_arm_b_r2_* --name wavevit_arm_b --reference wavevit
qopc run --resume runs/wavevit_arm_b_r01_<date>          # after an interruption
```

Each run writes a folder `runs/<name>_<date>/`:

| file | contents |
|---|---|
| `report/summary.md` | AUC (with 95% CI), accuracy and balanced accuracy for every plane, head and fusion rule |
| `report/comparisons.csv` | paired comparison of every head with the reference on the same test nodules |
| `metrics.csv`, `predictions.csv.gz` | every metric and every predicted probability |
| `splits.csv`, `config_resolved.yaml` | the exact partitions and settings |
| `embeddings/` | the embedding of every fold, to fit new heads without retraining (`qopc fit-heads`) |

`scripts/make_results.py` then writes [docs/RESULTS.md](docs/RESULTS.md) and the results section of
this page from the run folders.

---

## Configurations

| file | what it runs |
|---|---|
| [`wavevit/arm_b_crossval.yaml`](configs/wavevit/arm_b_crossval.yaml) | the main evaluation: Wave-ViT and every head (WaveViT-RBS, RBS, controls, QSVM), 3 × 5 series-grouped CV, fusion |
| [`wavevit/vit1_reference.yaml`](configs/wavevit/vit1_reference.yaml) | ViT1 of the IJCARS article on the same folds, as a second reference |
| [`wavevit/wavelet_baseline.yaml`](configs/wavevit/wavelet_baseline.yaml) | the same heads on fixed Haar coefficients of the slice (no transformer) |
| [`wavevit/explore_heads.yaml`](configs/wavevit/explore_heads.yaml) | head variants on saved embeddings: layouts, α, read-out, shots, reversed loading |
| [`wavevit/arm_a_paper_protocol.yaml`](configs/wavevit/arm_a_paper_protocol.yaml) | the original fixed split (476 / 205), three seeds, and the QSVMs |
| [`wavevit/script_optimal_*.yaml`](configs/wavevit) | the larger per-plane Wave-ViT settings of the training script |
| [`crossval.yaml`](configs/crossval.yaml), [`paper_vit1.yaml`](configs/paper_vit1.yaml), … | the ViT pipeline of the IJCARS article |
| [`template_your_dataset.yaml`](configs/template_your_dataset.yaml) | starting point for your own images or volumes |
| [`synthetic_smoke.yaml`](configs/synthetic_smoke.yaml) | quick end-to-end test, no data needed |

Any setting can be changed from the command line, for example `--set backbone.preset=wavevit_coronal`.
Every key is explained in [docs/CONFIG.md](docs/CONFIG.md).

---

## Use it on your own data

The method works for any **binary** classification of 2-D images or 3-D volumes: list the files and
labels in a table, copy [`configs/template_your_dataset.yaml`](configs/template_your_dataset.yaml),
set `backbone: {type: wavevit}`, then

```bash
qopc inspect-data --config configs/my_dataset.yaml
qopc run          --config configs/my_dataset.yaml
```

A `patient` column keeps all samples of a patient on the same side of every split.
[docs/DATASETS.md](docs/DATASETS.md) describes every option.

The heads can also be used on their own in PyTorch:

```python
import torch
from qopc.models import PaperHead, QOPCHead

paper = PaperHead(k=16, k_out=2)             # WaveViT-RBS head: triangle, alpha, BatchNorm, ReLU, linear
rbs = QOPCHead(k=16, h=2, reverse=True)      # IJCARS head, leading components next to the read-out
logits = rbs(torch.randn(5, 16))             # shape (5, 2)
```

---

## Repository layout

```
src/qopc/        the Python package
  data/            loading datasets, planes, preprocessing, patient-grouped splits
  models/          Wave-ViT, ViT, Haar features, quantum and classical heads, quantum-kernel SVM
  quantum/         RBS gate, loader, layouts; unary, statevector and PennyLane simulators
  training/        training loops, PCA features
  evaluation/      metrics, fusion rules, statistics, run reports
  pipeline/        configuration, experiment runner, head fitting on saved embeddings, verification
configs/         ready-to-run configurations (configs/wavevit/ for this work)
docs/            RESULTS.md, WAVEVIT.md, METHOD.md, DATASETS.md, CONFIG.md and images
scripts/         make_results.py (the results page), head_geometry.py (structure of the heads)
tests/           unit and end-to-end tests (pytest)
data/            metadata of the 681 nodules (cubes: see Quick start, step 4)
figuresPaper/    figures of the paper and the poster
figures/         logos of the authors' institutions
```

Run the tests with `pip install -e ".[quantum,test]"` and then `pytest`.

---

## Citation

If you use this code, please cite the paper and the article it builds on (the QTML 2025 poster,
last entry, is optional):

```bibtex
@inproceedings{aragones2027wavevit,
  title     = {Quantum Pyramidal Networks on Wave-ViT Embeddings for Medical Image Analysis},
  author    = {Aragones, Xavi F. and Gonz{\'a}lez Ballester, Miguel A.},
  booktitle = {Machine Learning and Soft Computing. ICMLSC 2026},
  editor    = {Xu, C.},
  series    = {Communications in Computer and Information Science},
  volume    = {2948},
  publisher = {Springer},
  address   = {Singapore},
  year      = {2027},
  doi       = {10.1007/978-981-92-1546-1_25}
}

@article{aragones2026vit,
  title   = {Vision transformer embeddings and quantum pyramidal circuits for biomedical image analysis},
  author  = {Aragones, Xavi F. and Gonz{\'a}lez Ballester, Miguel A.},
  journal = {International Journal of Computer Assisted Radiology and Surgery},
  year    = {2026},
  doi     = {10.1007/s11548-026-03696-y}
}

@misc{aragones2025qtml,
  title        = {Wavelet vision transformers and quantum pyramidal networks for biomedical image analysis},
  author       = {Aragones, Xavi F. and Gonz{\'a}lez Ballester, Miguel A.},
  howpublished = {Poster, QTML 2025: 9th International Conference on Quantum Techniques in Machine Learning,
                  Singapore, 16--21 November 2025},
  year         = {2025},
  url          = {https://events.cqt.sg/qtml2025/poster-sessions/index.html}
}
```

The Wave-ViT follows Yao, Pan, Li, Ngo and Mei, *Wave-ViT: Unifying wavelet and transformers for
visual representation learning*, ECCV 2022. The orthogonal pyramidal circuits follow Kerenidis,
Landman and Prakash, *Classical and quantum algorithms for orthogonal neural networks*
([arXiv:2106.07198](https://arxiv.org/abs/2106.07198)), and Landman et al., *Quantum methods for
neural networks and application to medical image classification*, Quantum 6, 881 (2022).

## License

The code is released under the [MIT License](LICENSE). The nodule data are derived from the
LIDC-IDRI collection (The Cancer Imaging Archive, CC BY 3.0) and keep their own terms; see
[data/readme.md](data/readme.md).

## Authors

- **Xavi F. Aragones** — BCN Medtech, Department of Engineering, Universitat Pompeu Fabra; Parc
  Tecnològic TecnoCampus Mataró-Maresme, Spain · font@tecnocampus.cat
- **Miguel A. González Ballester** — BCN Medtech, Department of Engineering, Universitat Pompeu
  Fabra; Quantic, Barcelona Supercomputing Center; ICREA, Barcelona, Spain · ma.gonzalez@upf.edu
