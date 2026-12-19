# The Wave-ViT backbone and the quantum heads

This page describes the parts of the pipeline that are specific to the Wave-ViT work: the Wavelet Vision
Transformer (Wave-ViT, Yao et al., ECCV 2022), its quantum head (the WaveViT-RBS head) and the controls. Everything
else (data, splits, RBS circuits, statistics, run reports) is shared with the ViT pipeline of the
IJCARS article and explained, with worked examples, in [METHOD.md](METHOD.md). The results are in
[RESULTS.md](RESULTS.md).

**Contents:** [Pipeline](#the-pipeline) · [Haar transform](#the-haar-transform) ·
[Wave-ViT](#the-wave-vit) · [Heads](#the-heads) · [Properties of the heads](#properties-of-the-heads) ·
[Running](#running-the-experiments) · [Code map](#code-map)

## The pipeline

```mermaid
flowchart LR
    A["central slice<br/>32×32, one plane"] --> B["Wave-ViT<br/>2 stages, Haar attention"] --> C["global average<br/>128-d embedding"] --> D["standardised PCA<br/>k components"] --> E["head<br/>WaveViT-RBS or RBS"] --> F["late fusion<br/>of the 3 planes"]
```

## The Haar transform

On a 2×2 block `[[a, b], [c, d]]` of a channel, one Haar level computes four coefficients:

```math
\begin{pmatrix}\mathrm{LL}\\ \mathrm{LH}\\ \mathrm{HL}\\ \mathrm{HH}\end{pmatrix}
= H_4 \begin{pmatrix} a\\ b\\ c\\ d\end{pmatrix},\qquad
H_4=\frac12\begin{pmatrix}1&1&1&1\\ 1&-1&1&-1\\ 1&1&-1&-1\\ 1&-1&-1&1\end{pmatrix}=H_4^{\top}=H_4^{-1}.
```

LL is twice the block mean; LH responds to changes along a row (vertical edges), HL to changes
along a column (horizontal edges) and HH to diagonal structure. Because H₄ is orthogonal, the
transform of a whole image is orthogonal too: it keeps the Euclidean norm (Parseval) and has an exact
inverse (`haar_idwt`). Average pooling over 2×2 blocks equals LL/2 and discards the three detail
bands; the wavelet map keeps them. Applied twice, the transform gives the 1,024 coefficients used by
the fixed-wavelet baseline (`backbone: {type: haar}`).

A consequence for any linear pipeline: plain PCA does not see an orthogonal change of basis, so
plain PCA of the Haar coefficients is the same as plain PCA of the pixels. Whatever wavelets add must
come from what is learned on top of them (or from standardising the coefficients, which reweights
fine detail).

## The Wave-ViT

| stage | operation | shape |
|---|---|---|
| patch embedding | 2×2 convolution, stride 2 | 64 × 16 × 16 (256 tokens) |
| stage 1 | 2 wavelet blocks, 4 heads | 64 × 16 × 16 |
| down-sampling | LayerNorm + 2×2 convolution, stride 2 | 128 × 8 × 8 (64 tokens) |
| stage 2 | 2 wavelet blocks, 8 heads | 128 × 8 × 8 |
| embedding | global average | **v** ∈ ℝ¹²⁸ |
| own classifier | dropout + linear | 2 logits (model `wavevit`, the reference) |

In a wavelet block with input X ∈ ℝ^{C×H×W}, the queries come from every position; a 1×1
convolution reduces X to C/4 channels, one Haar level gives four bands at half resolution, a 3×3
convolution mixes them into F ∈ ℝ^{C×H/2×W/2}, and keys and values come from F. The attention
matrix of each head is therefore HW × HW/4 (256 × 64 in stage 1, 64 × 16 in stage 2). The inverse
Haar transform of F, followed by a 3×3 convolution, is appended to the attention output before the
output projection. The model has 942,850 trained weights (the training script also creates two
LayerNorms that its forward pass never uses).

Two block variants are implemented: `overrides: {block: script}` computes the training script's
block, Y = LN(Attn(X)), X′ = LN(Y + FFN(Y)) + X; `{block: paper}` computes the post-norm residual
block written in the extended version, X̂ = LN(X + Attn(X)), X′ = LN(X̂ + FFN(X̂)). The experiments use the
script's block. Presets: `wavevit` (the configuration of the paper) and the script's larger
per-plane settings `wavevit_axial`, `wavevit_sagittal`, `wavevit_coronal`, `wavevit_universal`.

The training recipe of the script is reproduced by options of the shared training loop: Adam
(learning rate 10⁻⁴, weight decay 10⁻⁵), batch 32, at most 50 epochs, the learning rate halved after
5 epochs without a lower validation loss, early stopping on validation loss after 5 warm-up epochs
with patience 10, and the epoch with the best validation accuracy kept.

## The heads

All heads read the standardised PCA scores **z** ∈ ℝᵏ of the embedding, fitted on the training
nodules of each fold.

| `type` | head | function |
|---|---|---|
| `paper` | the WaveViT-RBS head | ẑ = z/‖z‖ → rotations (full triangle, or `layout: pyramid_first`) → first k<sub>out</sub> wires → α ⊙ · → BatchNorm → ReLU → dropout → linear |
| `qopc` | RBS head of the IJCARS article | ẑ → RBS pyramid → last h wires (amplitudes, or probabilities with `readout: probability`, optionally from `shots`) → linear; `reverse: true` loads the components in reverse order |
| `mlp_bn` | control | the WaveViT-RBS head with a free k × k<sub>out</sub> first layer instead of the rotations |
| `linear` | control | logistic regression on z, or on ẑ with `normalize: true`, or on all of **v** with `pca: false` |
| `mlp` | control | one hidden layer on z |

Quantum-kernel SVMs (ZZ feature map and unary amplitude kernel) and an RBF SVM on 10 principal
components are available through the `qsvm` section.

## Properties of the heads

These follow from the circuits and are checked by the tests:

- **Two rotation counts.** The original text counts a truncated pyramid of (2k − 1 − k<sub>out</sub>)
  k<sub>out</sub>/2 rotations; its rotation list is a full triangle of k(k − 1)/2. `layout: triangle`
  applies the second, which parametrises all of SO(k); `layout: pyramid_first` the first. Read on
  its first outputs, the truncated pyramid only sees the first min(k, 2 k<sub>out</sub>) components
  (its light cone).
- **The heads are classical functions.** On unary states the circuit is an orthogonal matrix, so
  the RBS head computes a linear function of ẑ (the same function class as logistic regression on ẑ)
  and the WaveViT-RBS head a one-hidden-layer perceptron whose first layer has orthonormal rows. With
  the probability read-out the head computes h quadratic forms of ẑ.
- **α is absorbed by BatchNorm.** BN(α ⊙ y) = sign(α) BN(y) in training mode, so `use_alpha: false`
  gives the same function.
- **The read-out wires decide which components a head can use.** The weight an input can carry to
  the read-out falls off with its distance from the read-out wires (a product of sines). The RBS
  head reads its last wires, so in PCA order it favours the last components; `reverse: true` puts
  the leading components next to the read-out.
- **The original fixed split shares CT series** between training and test (106 of 205 test
  nodules); `splits.mode: column` reproduces it and writes `split_overlap.csv`. The results of this repository
  use `grouped_cv`, which keeps every CT series on one side.

`python scripts/head_geometry.py` writes the rotation and parameter counts, the inputs that can reach
the read-out of every layout, and the read-out share of each input at initialisation.

## Running the experiments

```bash
qopc run --config configs/wavevit/arm_b_crossval.yaml         # Wave-ViT + heads, 3 x 5 grouped CV
qopc run --config configs/wavevit/vit1_reference.yaml         # ViT1 of the IJCARS article, same folds
qopc run --config configs/wavevit/wavelet_baseline.yaml       # fixed Haar coefficients, same folds
qopc run --config configs/wavevit/arm_a_paper_protocol.yaml   # the original fixed split, 3 seeds
```

A long cross-validation can be spread over processes and merged:

```bash
qopc run --config configs/wavevit/arm_b_crossval.yaml --set "splits.repeats=[0,1]" experiment.name=wavevit_arm_b_r01
qopc run --config configs/wavevit/arm_b_crossval.yaml --set "splits.repeats=[2]"   experiment.name=wavevit_arm_b_r2
qopc merge-runs runs/wavevit_arm_b_r01_* runs/wavevit_arm_b_r2_* --name wavevit_arm_b --reference wavevit
```

With `artifacts.save_embeddings: all`, new heads can be fitted on the saved embeddings of every fold
without retraining the backbone:

```bash
qopc fit-heads runs/wavevit_arm_b_r01_* runs/wavevit_arm_b_r2_* --config configs/wavevit/explore_heads.yaml \
    --keep wavevit --name explore_heads
```

Every run saves the metrics and predictions of each finished split in `checkpoints/`. An interrupted
run continues where it stopped, with the same result as an uninterrupted one:

```bash
qopc run --resume runs/wavevit_arm_b_r01_<date>
```

Finally, `python scripts/make_results.py --runs runs --vit1 runs/vit1_reference_<date> --data data`
writes [RESULTS.md](RESULTS.md) and the results section of the README from the run folders.

## Code map

| piece | where |
|---|---|
| Haar transform | `qopc.models.wavevit.haar_dwt`, `haar_idwt` |
| Wave-ViT and presets | `qopc.models.WaveViT`, `qopc.models.wavevit.WAVEVIT_PRESETS` |
| fixed wavelets | `qopc.models.HaarFeatures` |
| backbone registry | `qopc.models.backbones` (`vit`, `wavevit`, `haar`) |
| WaveViT-RBS head and its control | `qopc.models.PaperHead`, `qopc.models.MLPBNHead`, `qopc.models.heads.paper_layout` |
| RBS head | `qopc.models.QOPCHead`, `qopc.quantum` |
| training recipes | `qopc.training.FitConfig`, `qopc.training.loops` |
| fixed split | `qopc.data.splits` (`mode: column`) |
| head fitting on saved embeddings | `qopc.pipeline.reuse` (`qopc fit-heads`) |
