# The method in detail

This page explains each step of the pipeline, with small worked examples. The numbers come from the
package itself and are checked by the tests in [`tests/`](../tests). It uses the small ViT of the
IJCARS article as the backbone of its examples; the Wave-ViT, the WaveViT-RBS head and the controls are
described in [WAVEVIT.md](WAVEVIT.md), and every step after the embedding is the same for both
backbones.

```mermaid
flowchart LR
  A["CT cube<br/>32×32×32"] --> B["central slice<br/>axial / sagittal / coronal"]
  B --> C["ViT<br/>[CLS] embedding e ∈ ℝ¹⁶"]
  C --> D["StandardScaler + PCA(k)<br/>z ∈ ℝᵏ"]
  D --> E["x̂ = z / ‖z‖"]
  E --> F["RBS loader<br/>unary state |x̂⟩"]
  F --> G["RBS pyramid k → h"]
  G --> H["read-out y ∈ ℝʰ"]
  H --> I["Linear(h → 2)"]
  I --> J["fusion of<br/>the 3 planes"]
```

**Contents:** [1. Images](#1-images) · [2. Embedding](#2-vit-embedding-and-pca) ·
[3. RBS gate](#3-the-rbs-gate) · [4. Loader](#4-loading-the-vector-unary-encoding) ·
[5. Pyramid](#5-the-pyramid) · [6. Read-out](#6-read-out-and-classification) ·
[7. Simulators](#7-three-ways-to-simulate-the-circuit) · [8. Fusion](#8-combining-the-three-planes) ·
[9. QSVM](#9-quantum-kernel-svm) · [10. Evaluation](#10-evaluation) · [11. Code map](#11-where-each-step-lives-in-the-code)

---

## 1. Images

Each nodule is a 32×32×32 cube `V` of 8-bit values. The three planes are central cuts at index 16:

| plane | code: `np.transpose(V, T)[16, :, :]` | cut |
|---|---|---|
| axial | `T = (0, 1, 2)` | `V[16, :, :]` |
| sagittal | `T = (1, 0, 2)` | `V[:, 16, :]` |
| coronal | `T = (2, 0, 1)` | `V[:, :, 16]` |

Each image is scaled to [0, 1] by its own minimum and maximum, then mapped to [−1, 1] with
`Normalize(mean=0.5, std=0.5)`.

<img src="images/plane_cuts.png" width="560" alt="Plane cuts">

## 2. ViT embedding and PCA

A small Vision Transformer is trained on the images of one plane. It uses 8×8 patches (16 patches
per 32×32 image) and an embedding dimension of D = 16. Its `[CLS]` token after the final LayerNorm is
the embedding **e** ∈ ℝ¹⁶.

| preset | layers | heads | MLP | parameters |
|---|---|---|---|---|
| `vit1` | 4 | 1 | 32 | 10,290 |
| `vit2` | 8 | 4 | 28 | 18,130 |

`StandardScaler` and `PCA(k)` are fitted on the training nodules only. They give the scores
**z** ∈ ℝᵏ, with k ∈ {2, 4, 8, 16}.

## 3. The RBS gate

The reconfigurable beam splitter acts on two qubits, in the basis |00⟩, |01⟩, |10⟩, |11⟩, as

```math
\mathrm{RBS}(\theta)=\begin{pmatrix}1&0&0&0\\0&\cos\theta&\sin\theta&0\\0&-\sin\theta&\cos\theta&0\\0&0&0&1\end{pmatrix}.
```

It rotates a single excitation between the two qubits and leaves |00⟩ and |11⟩ untouched.

- In PennyLane, RBS(θ) is `qml.SingleExcitation(-2θ)`.
- With standard gates, it is (H⊗H) · CZ · (R_Y(θ) ⊗ R_Y(−θ)) · CZ · (H⊗H).

## 4. Loading the vector: unary encoding

The normalised vector x̂ = z / ‖z‖ is stored in the amplitudes of the *unary* basis states
|eⱼ⟩ = |0…010…0⟩, which have a single 1, on qubit j:

```math
|\hat{\mathbf x}\rangle=\sum_{j=0}^{k-1}\hat x_j\,|e_j\rangle .
```

The loader starts from |0…0⟩. It applies an X gate on qubit 0, then a chain of k − 1 RBS gates on
the qubit pairs (0,1), (1,2), …. The angles are

```math
\alpha_j=\operatorname{atan2}\big(\lVert\hat{\mathbf x}_{j:}\rVert,\ \hat x_{j-1}\big)\quad (1\le j\le k-2),\qquad
\alpha_{k-1}=\operatorname{atan2}(\hat x_{k-1},\hat x_{k-2}),
```

where the first argument is the norm of the remaining entries (x̂ⱼ, …, x̂ₖ₋₁).

**Example.** **z** = (3, −1, 2, 1) gives **x̂** = (0.7746, −0.2582, 0.5164, 0.2582) and
α = (0.6847, 1.9913, 0.4636) rad. Each gate fixes one amplitude and passes the rest of the norm down
the chain:

<img src="images/ex_loader_steps.png" width="640" alt="Loader steps">

## 5. The pyramid

RBS gates on neighbouring qubits are arranged as the first h diagonals of a triangular network. On
the unary states, each gate is a Givens rotation, so the circuit applies an orthogonal matrix

```math
U(\boldsymbol\theta)=G_T(\theta_T)\cdots G_1(\theta_1)\in SO(k).
```

The read-out keeps the amplitudes of the **last h qubits**:

```math
\mathbf y = P\,U(\boldsymbol\theta)\,\hat{\mathbf x},\qquad P\,U(\boldsymbol\theta)\in\mathbb R^{h\times k}\ \text{with orthonormal rows}.
```

The pyramid has (2k − 1 − h) · h / 2 angles, the dimension of the set of h × k matrices with
orthonormal rows (the Stiefel manifold), and every such matrix can be reached. Every output depends
on every input.

<img src="images/layouts.png" width="640" alt="Pyramid layouts">

| (k, h) | angles | head parameters (angles + Linear(h → 2)) |
|---|---|---|
| (2, 2) | 1 | 7 |
| (4, 2) | 5 | 11 |
| (8, 4) | 22 | 32 |
| (8, 8) | 28 | 46 |
| (16, 8) | 92 | 110 |
| (16, 16) | 120 | 154 |

**Example.** The 4 → 2 pyramid has 5 angles in 4 time steps. The figure follows the amplitudes of the
example vector of step 4 through it, for one choice of angles. The output on qubits 2 and 3 is
**y** = (0.0956, 0.3448).

<img src="images/ex_amplitude_flow.png" width="600" alt="Amplitudes through the pyramid">

## 6. Read-out and classification

- **Amplitude read-out** (`readout: amplitude`, the article's model). The h amplitudes go to a
  linear layer: logits = A **y** + **b**. The whole head is a linear function of x̂, with the weights
  written as an orthogonal matrix times A. The `linear` heads (logistic regression on the same PCA
  scores) are included in the configurations as a classical reference.
- **Probability read-out** (`readout: probability`). The head uses p_j = y_j², which is what a
  quantum computer measures; with N shots the standard error is √(p(1−p)/N). Because p is unchanged
  when x̂ changes sign, centred PCA scores are first min–max scaled (`features: minmax`).

## 7. Three ways to simulate the circuit

| simulator (`backend`) | state | cost of a square pyramid | used for |
|---|---|---|---|
| `unary` | k numbers | O(k³) | training |
| `statevector` (PyTorch) | 2ᵏ numbers | O(B · 2ᵏ · k²) | checking gate by gate, without PennyLane |
| `pennylane` (QNode) | 2ᵏ numbers | O(B · 2ᵏ · k²) + overhead | drawing, shots, other devices |

They agree to machine precision. `qopc verify --out verification` checks this, times them, and
draws the circuit:

<img src="images/pennylane_circuit.png" width="520" alt="PennyLane drawing of the loader and pyramid">

## 8. Combining the three planes

- **Late fusion** (`fusion.rules`): mean, AUC-weighted mean, majority vote, product, or stacking of
  the three probabilities of malignancy. Weights and stacking are fitted on validation predictions
  only.
- **Intermediate fusion** (`fusion.embedding`): one head on the concatenated 48-d embedding.
- **Early fusion** (`views: ["axial+sagittal", ...]`): one ViT on slices placed side by side
  (32×64 or 32×96).

## 9. Quantum-kernel SVM

Ten image features, from PCA or from the lowest frequencies of the 2-D DCT-II, are scaled to [0, π].
They feed fidelity kernels K(x, x′) = |⟨φ(x)|φ(x′)⟩|²:

- the **ZZ feature map** (10 qubits; its bandwidth is tuned on validation data);
- the **unary RBS loader**, for which K(x, x′) = (x̂ · x̂′)².

A classical RBF kernel is included as a reference. All kernels are computed exactly.

## 10. Evaluation

Splits keep every CT series (patient) on one side. Models are compared pairwise on the same test
nodules with the corrected resampled t-test (Nadeau–Bengio), an equivalence test (TOST, ±0.02) and
Holm adjustment.

- The article's protocol uses 10 partitions of about 481 / 100 / 100 nodules (`configs/paper_*.yaml`).
- `configs/crossval.yaml` uses 5 × 5-fold cross-validation.

## 11. Where each step lives in the code

| step | article | code |
|---|---|---|
| planes and preprocessing | data | `qopc.data.views.plane_slice`, `view_image` |
| ViT and `[CLS]` embedding | ViT1 / ViT2 | `qopc.models.vit.ViT`, `ViT.forward_features` |
| standardisation + PCA | PCA to k | `qopc.training.features.FeaturePipeline` |
| unit-length scaling | Eq. 8 | `qopc.quantum.loaders.normalize_rows` |
| loader | unary encoding | `qopc.quantum.loaders.loader_angles` |
| RBS gate | RBS | `qopc.quantum.conventions.rbs_4x4` |
| pyramid and read-out | Eqs. 9–10 | `qopc.quantum.layouts.pyramid`, `qopc.quantum.layer.QOPCLayer` |
| quantum head | Eqs. 8–11 | `qopc.models.heads.QOPCHead` |
| fusion | late fusion | `qopc.evaluation.fusion.fuse` |
| QSVM | Table 7 | `qopc.models.qsvm` |
| experiment | protocol | `qopc.pipeline.experiment.run_experiment` |
