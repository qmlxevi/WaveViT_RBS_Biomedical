# Configuration reference

A configuration is a YAML file. It is merged over the defaults in
[`src/qopc/pipeline/config.py`](../src/qopc/pipeline/config.py), so a file only needs the keys it
changes. Any key can also be set from the command line, with values written as YAML:

```bash
qopc run --config configs/paper_vit1.yaml --set vit.preset=vit2 splits.n_repeats=3 data.quality_only=true
```

The files in [`configs/`](../configs) are complete, commented examples.

## `experiment`

| key | default | meaning |
|---|---|---|
| `name` | `experiment` | prefix of the run folder `<name>_<timestamp>` |
| `output_dir` | `runs` | where run folders are created |
| `seed` | `42` | base seed of splits and models |
| `device` | `auto` | `auto` (GPU if available), `cpu` or `cuda`; heads always train on the CPU |
| `threads` | `null` | number of PyTorch threads (`null`: PyTorch's default) |
| `resume` | `null` | folder of an interrupted run to continue (set by `qopc run --resume <folder>`); finished splits are restored from its `checkpoints/` |

## `data`

| key | default | meaning |
|---|---|---|
| `type` | `lidc` | `lidc`, `folder` (a table and files), `medmnist` or `synthetic` |
| `root` | `data` | folder searched first for the table and the files; then the working directory and its parent |
| `metadata` | `infoNodul681.xlsx` | `lidc`: `.xlsx` or `.csv` with the columns `id`, `malign`, `idop` |
| `cubes_dir` | `cubes_selected` | `lidc`: folder of `<idop>.npy` cubes |
| `quality_only` | `false` | `lidc`: keep only the nodules with `lois = 1` |
| `table`, `files_dir` | – | `folder`: the table, and the folder that holds the files |
| `file_col`, `label_col` | `file`, `label` | `folder`: columns with the file name and the label |
| `group_col`, `id_col` | – | `folder`: patient (group) and sample identifier columns |
| `path` | – | `medmnist`: the `.npz` file |
| `positive_labels` | – | labels that become class 1 (all others become 0); needed for multi-class data |
| `keep_labels` | – | keep only these labels before making the task binary |
| `resize_to` | – | resample every image (or volume) to this size (`folder`, `medmnist`) |
| `intensity` | `auto` | `minmax_image` (min–max over the whole image), `minmax` (per plane), `divide255`, `window`, `none`, or `auto` (chosen from the data) |
| `normalize` | `null` | `[mean, std]` applied after scaling; `[0.5, 0.5]` maps [0, 1] to [−1, 1] |
| `window` | `[-1000, 600]` | HU window for `intensity: window` |
| `slice_index` | `null` | index of the cut in each plane; `null` is the centre (16 for 32³ cubes) |
| `crop` | `topleft` | how larger slices are cut to `image_size`: `topleft` or `center` |
| `image_size` | `32` | side of the ViT input; a multiple of the patch size 8 |
| `plane_axes` | `{axial: 0, sagittal: 1, coronal: 2}` | the cube axis cut by each plane |

## `views`

Default `[axial, sagittal, coronal]`. A composite view such as `axial+sagittal` places the slices side
by side (early fusion). 2-D datasets use the single view `image`.

## `splits`

| key | default | meaning |
|---|---|---|
| `mode` | `grouped_cv` | `grouped_cv` (k-fold), `grouped_holdout` (repeated train/validation/test), `official` (the dataset's own split, MedMNIST) or `column` (train/test from the metadata's `use` column, validation drawn at random per repetition, as the Wave-ViT paper's script does) |
| `n_splits` | `5` | number of folds (`grouped_cv`) |
| `n_repeats` | `1` | repetitions with different seeds |
| `val_fraction` | `0.15` | validation share of all samples |
| `test_fraction` | `0.147` | test share for `grouped_holdout` (100 of 681 nodules) |
| `repeats` | all | run only these repetitions, e.g. `[0, 1]`; merge such runs with `qopc merge-runs` |
| `check_groups` | `true` | stop if a group (CT series) is on both sides of a split; `false` only logs it and writes `split_overlap.csv` |

All modes except `column` keep the samples of one group (patient or CT series) on the same side of
every split. `column` reproduces a fixed split as given, so it may not.

## `backbone` (new in 3.0)

Selects the image encoder. Without a `backbone` section the `vit` section below is used, so the
configurations of version 2 run unchanged.

| key | default | meaning |
|---|---|---|
| `type` | `vit` | `vit` (the article's ViT), `wavevit` (Wavelet Vision Transformer) or `haar` (fixed Haar wavelet coefficients, not trained) |
| `name` | the type | model name of the backbone's own classifier in `metrics.csv` (the reference model) |
| `preset` | – | `vit`: `vit1`, `vit2`; `wavevit`: `wavevit` (the paper's Section III: depths [2, 2], widths 64→128, 4/8 heads, expansion 4), `wavevit_axial`, `wavevit_sagittal`, `wavevit_coronal`, `wavevit_universal` (the script's per-plane models) |
| `overrides` | `{}` | fields of `ViTConfig` or `WaveViTConfig`; for the Wave-ViT `block: script` (the script's block) or `block: paper` (Eqs. 8–9 of the paper), `final_norm`, `dropout`, ... |
| `levels` | `2` | `haar`: number of transform levels (1,024 coefficients for a 32 × 32 slice) |
| `training` | as `vit.training` | see below |

## `vit`

| key | default | meaning |
|---|---|---|
| `preset` | `vit1` | `vit1` (4 layers, 1 head) or `vit2` (8 layers, 4 heads) |
| `overrides` | `{}` | any field of `ViTConfig`, e.g. `{dropout: 0.1}` |
| `training` | AdamW, lr 3e-4, 50 epochs | see below |

`features.use_layernorm` (default `true`) takes the embedding after the final LayerNorm.

### Training keys (`backbone.training`, `vit.training`, `heads.training`)

| key | default | meaning |
|---|---|---|
| `lr`, `weight_decay`, `eps`, `batch_size`, `max_epochs`, `patience`, `grad_clip` | | as usual |
| `optimizer` | `adamw` | `adamw`, or `adam` (weight decay added to the gradient, as `torch.optim.Adam`) |
| `scheduler` | `null` | `plateau`: halve the learning rate after 5 epochs without a lower validation loss |
| `select_on` | `loss` | epoch kept: lowest validation `loss`, highest `auc` or highest `accuracy` |
| `stop_on` | `select` | early stopping follows the selection metric (`select`) or the validation `loss` |
| `warmup` | `0` | epochs before the early-stopping counter starts |

The Wave-ViT paper's recipe is `{optimizer: adam, lr: 1.0e-4, weight_decay: 1.0e-5, batch_size: 32,
max_epochs: 50, patience: 10, warmup: 5, select_on: accuracy, stop_on: loss, scheduler: plateau}`.

## `heads`

`heads.training` has the same keys as `vit.training`. `heads.models` is a list of head families; the
lists in `k` and `h` are expanded into every pair with h ≤ k.

| key | values | meaning |
|---|---|---|
| `name`, `type` | text; `qopc`, `linear`, `mlp`, `paper` or `mlp_bn` | name prefix and kind of head; `paper` is the Wave-ViT paper's head (Eqs. 13–22) and `mlp_bn` the same head with a free first layer |
| `k` | list of integers | number of PCA components; `pca: false` uses the 16 embedding coordinates |
| `h` | list of integers | read-out qubits (`qopc`); outputs `k_out` (`paper`, `mlp_bn`) |
| `allow_expand` | `false` | allow `h > k` (the paper's grid has `(k, k_out) = (2, 4)`; missing outputs are zeros) |
| `standardize` | `true` | `false`: PCA of the centred, unscaled embedding (Eq. 11 of the paper) |
| `readout` | `amplitude` or `probability` | what the circuit returns |
| `features` | `none` or `minmax` | scaling after PCA (use `minmax` with `probability`) |
| `layout` | `pyramid` or `butterfly`; `paper`: `triangle` or `pyramid_first` | arrangement of the RBS gates; for `paper`, all k(k−1)/2 rotations of Eqs. 16–17 or the truncated pyramid of Eq. 15, both read on the first outputs |
| `reverse` | `false` | `qopc`: load the components in reverse order, so the first principal components sit next to the read-out wires |
| `use_alpha` | `true` | `paper`: the learnable scale of Eq. 18 (BatchNorm absorbs it) |
| `dropout` | `0.1` | `paper`, `mlp_bn`: dropout before the last layer |
| `backend` | `unary`, `statevector` or `pennylane` | simulator used for training |
| `shots` | integer or `null` | estimate probabilities from shots at evaluation |
| `bias_wire` | `true` / `false` | add a constant input (k + 1 qubits) |
| `init` | `uniform` or `small` | initial angles in [−π, π] or near 0 |
| `normalize` | `true` / `false` | `linear`: use the unit-length vector x̂ instead of z |
| `hidden` | integer | `mlp`: hidden width |

## `fusion`

| key | default | meaning |
|---|---|---|
| `rules` | all five | `mean`, `weighted_auc`, `vote`, `product`, `stacking` |
| `views` | the three planes | views to fuse; `[]` turns late fusion off |
| `models` | `all` | models to fuse |
| `embedding.views` | – | planes whose embeddings are concatenated (intermediate fusion) |
| `embedding.models` | – | head families trained on the concatenated embedding |

## `qsvm`

| key | default | meaning |
|---|---|---|
| `enabled` | `false` | fit the kernel SVMs |
| `views` | all views | views on which the SVMs are fitted |
| `features` | `[pca, dct]` | image features; `emb`: PCA of the standardised backbone embedding |
| `n_components` | `10` | number of features (qubits of the ZZ map) |
| `kernels` | `[zz, unary, rbf]` | kernels; also `angle` (one qubit per feature, product state) |
| `C` | `[0.1, 1, 10]` | SVM regularisation grid |
| `zz_bandwidth` | `[0.05, 0.1, 0.25, 0.5, 1.0]` | bandwidth grid of the ZZ map |
| `zz_reps` | `2` | repetitions of the ZZ map |

## `statistics` and `artifacts`

| key | default | meaning |
|---|---|---|
| `statistics.reference` | `vit` | model every other model is compared with |
| `statistics.margins` | `{auc: 0.02, accuracy: 0.02}` | equivalence margins (TOST) |
| `artifacts.save_embeddings` | `first_fold` | save the embeddings of the first split; `all`: of every split and view, for `qopc fit-heads`; `none`: nothing |
