# Applying the method to other datasets

The pipeline works for any **binary** classification of 2-D images or 3-D volumes. You need, for
each sample, an image or a volume, a label and, ideally, the patient it comes from. No code has to be
written: describe the data in a table and a configuration file.

## 1. Choose how to provide the data

| your data | `data.type` | what to provide |
|---|---|---|
| a folder of images or volumes + a CSV/Excel table | `folder` | table with file name, label, patient |
| a MedMNIST `.npz` file (2-D or 3-D) | `medmnist` | the `.npz` path |
| the LIDC layout of this repository | `lidc` | `infoNodul681.xlsx` + `cubes_selected/<idop>.npy` |

### A folder and a table (`type: folder`)

```
data/my_dataset/
  labels.csv
  images/
    case001.png
    case002.png
    ...
```

`labels.csv`:

```
file,label,patient
case001.png,benign,P001
case002.png,malignant,P001
case003.png,benign,P002
```

* **Files:** 2-D images (`.png`, `.jpg`, `.tif`, `.bmp`, `.npy`; colour images are converted to
  grey) or 3-D volumes (`.npy`; `.nii` / `.nii.gz` after `pip install nibabel`).
* **Labels:** any values. `positive_labels` says which ones are class 1; every other label is class 0.
* **Patients** (`group_col`): strongly recommended. All samples of one patient stay on the same side
  of every split, so the test set measures generalisation to new patients. Without it, every sample
  is its own group.
* **Shapes:** all samples must have the same shape, unless `resize_to` is set. It resamples every
  image to `resize_to × resize_to`, and every volume to `resize_to³`, by linear interpolation.

Start from [`configs/template_your_dataset.yaml`](../configs/template_your_dataset.yaml); every key is described in [CONFIG.md](CONFIG.md):

```yaml
data:
  type: folder
  root: data/my_dataset
  table: labels.csv
  files_dir: images
  file_col: file
  label_col: label
  group_col: patient
  positive_labels: [malignant]
  resize_to: 32
  image_size: 32
  intensity: minmax_image
  normalize: [0.5, 0.5]
```

### A MedMNIST file (`type: medmnist`)

Download a file from [Zenodo](https://zenodo.org/records/10519652) (or with `pip install medmnist`) into
`data/`, then:

```bash
# 2-D, binary (PneumoniaMNIST)
qopc run --config configs/medmnist_2d.yaml --set data.path=data/pneumoniamnist.npz
# 2-D, multi-class made binary: melanoma (label 4) against all other lesions (DermaMNIST)
qopc run --config configs/medmnist_2d.yaml --set data.path=data/dermamnist.npz "data.positive_labels=[4]"
# 3-D: NoduleMNIST3D, the three central planes and late fusion
qopc run --config configs/medmnist_nodule3d.yaml
```

MedMNIST has no patient identifiers. `splits.mode: official` keeps the benchmark's own
train/validation/test partition.

## 2. Check what the model will see

```bash
qopc inspect-data --config configs/my_dataset.yaml
```

This prints the number of samples per class and the number of patients, and shows where the files were
found. It also saves `data_inspection/model_inputs.png`, three samples of each class exactly as the ViT
receives them (after cutting, resizing and intensity scaling). For volumes it also saves
`data_inspection/plane_cuts.png`, which shows where each plane cuts the volume.

## 3. Decisions for a new dataset

| decision | setting | advice |
|---|---|---|
| binary task | `positive_labels`, `keep_labels` | one class against the rest, or two classes against each other (`keep_labels: [a, b]`) |
| patients | `group_col` | always, when a patient contributes several samples |
| image size | `image_size` (multiple of 8) | 32 keeps the ViT of the article; larger images give more 8×8 patches and longer training |
| intensities | `intensity`, `normalize` | `minmax_image` + `normalize: [0.5, 0.5]` works for any modality; `window` (with `window: [lo, hi]`) keeps CT densities in HU; `divide255` keeps absolute 8-bit grey levels |
| 3-D planes | `views`, `slice_index` | `[axial, sagittal, coronal]` uses the central cut of each axis; `"axial+sagittal"` builds composite images (early fusion) |
| head | `heads.models` | k ∈ {4, 8, 16}, h ≤ k; keep `linear` (logistic regression on the same PCA scores) as the reference |
| fusion | `fusion` | late fusion of the planes (`mean`, `weighted_auc`, `product`) usually helps; `embedding` adds intermediate fusion |
| protocol | `splits` | `grouped_cv` with `n_repeats ≥ 3` for comparisons; `grouped_holdout` mimics the article's protocol |
| compute | `experiment.threads`, `experiment.device` | the ViT uses the GPU when available; heads train on the CPU |

## 4. Run and read the results

```bash
qopc run --config configs/my_dataset.yaml
```

The run folder `runs/<name>_<timestamp>/` contains:

* `metrics.csv`: one row per split, view and model, with AUC, accuracy, sensitivity, specificity,
  Brier score, parameters and times;
* `predictions.csv.gz`: every test and validation probability;
* `report/`: summary tables (`summary.md`), paired comparisons with the ViT, figures and LaTeX tables.

## 5. Using the quantum layer in your own code

```python
import torch
from qopc.quantum import QOPCLayer
from qopc.models import QOPCHead

layer = QOPCLayer(n_in=8, n_out=4)          # pyramid 8 -> 4, unary simulator, Eq. 8 inside
x = torch.randn(3, 8)
y = layer(x)                                # (3, 4) read-out amplitudes
U = layer.matrix()                          # the 8 x 8 orthogonal matrix; rows 4..7 are read out
pl = layer.with_backend("pennylane")        # the same angles as a PennyLane QNode
sv = layer.with_backend("statevector")      # the same angles on the 2^8 statevector, no PennyLane
assert torch.allclose(pl(x).float(), y, atol=1e-5) and torch.allclose(sv(x).float(), y, atol=1e-5)

head = QOPCHead(k=8, h=4)                   # circuit + Linear(4 -> 2): 22 angles + 10 weights = 32 parameters
logits = head(x)                            # (3, 2)
```


## 6. Adding a new data source

If the data cannot be described by a table of files, write a function that returns a `SampleSet` and
register it in `qopc.data.datasets.load_dataset`. A `SampleSet` holds the array of samples (`data`),
the 0/1 labels (`y`), the patient of each sample (`groups`) and the sample identifiers (`ids`). The
rest of the pipeline is unchanged.
