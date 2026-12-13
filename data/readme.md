# Lung Nodule Dataset Guide

This repository provides tools and code to access and process data from the Lung Nodule Database. The dataset contains 3D nodule images, along with metadata to identify high-quality samples for analysis.

---

## Dataset Overview

The dataset consists of:
- **3D nodule images** stored as `.npy` files in the `cubes_selected/` directory.
- **Metadata** provided in an Excel file (`infoNodul681.xlsx`) to filter and identify high-quality nodule samples.

You can explore the dataset at [Google Drive repository](https://drive.google.com/drive/folders/1hKr88xRUFkZA641HPnG72sk3kWF0KvDS?usp=sharing).

---

## Getting Started

### Prerequisites
Ensure you have the following Python libraries installed:
- `pandas`
- `numpy`

### Directory Structure
Place your data in the following structure:
```
datadirectory/
├── infoNodul681.xlsx          # Metadata file
└── cubes_selected/            # Directory containing .npy files for each nodule
```

---

## Using the data with the package

Place the cubes next to the metadata file, in this folder:
```
data/
├── infoNodul681.xlsx
└── cubes_selected/        # 681 files <idop>.npy, 32 x 32 x 32, 8-bit
```
Then, from the repository root:
```bash
qopc inspect-data --config configs/paper_vit1.yaml   # what was found, model inputs, plane cuts
qopc run          --config configs/paper_vit1.yaml   # the article's pipeline
```
The columns used are `id` (`<SeriesInstanceUID>_nod<k>`: nodules of the same CT series are kept on the
same side of every split), `malign` (label), `idop` (file name) and `lois` (quality flag;
`data.quality_only: true` keeps the 328 nodules with `lois = 1`).

The planes are the central slices of the cube:

| plane | `np.transpose(cube, T)[16, :, :]` | equivalent |
|---|---|---|
| axial | `T = (0, 1, 2)` | `cube[16, :, :]` |
| sagittal | `T = (1, 0, 2)` | `cube[:, 16, :]` |
| coronal | `T = (2, 0, 1)` | `cube[:, :, 16]` |

---

## Steps to Access the Data (plain NumPy)

### 1. Load Metadata
First, read the metadata file to access information about the nodules:
```python
import pandas as pd

# Load the metadata file
datadirectory = "path_to_data/"
df = pd.read_excel(datadirectory + 'infoNodul681.xlsx')

# Filter for high-quality nodules (well-centered and low noise)
dfl = df[df.lois.eq(True)]
print(dfl.shape)  # Check the number of selected nodules
nrows, ncols = dfl.shape
```

---

### 2. Read Nodule Images
Use the filtered metadata to load the 3D nodule images:
```python
import numpy as np

# Initialize a list to store the 3D nodule images
nodImag = list()

# Loop through the filtered metadata to load each nodule
for i in range(nrows):
    fname = dfl["idop"].iloc[i]  # Get the file ID
    print(f"> ======= Reading image: {fname}")
    cube = np.load(datadirectory + 'cubes_selected/' + fname + '.npy')  # Load the .npy file
    nodImag.append(cube)  # Add the 3D cube to the list

print("> Images read:", len(nodImag))  # Check the total number of images read
print(nodImag[0].shape)  # Check the dimensions of the first nodule image
```
The output should confirm:
```
328
(32, 32, 32)
```

---

### 3. Extract a Flattened 2D View
To work with a flattened 2D slice of the 3D data, extract the slice corresponding to a fixed plane (e.g., the 16th plane):
```python
# Initialize a list
opImages = list()

# Loop through the 3D images to extract a 2D slice and flatten
for i in range(nrows):
    lcube = nodImag[i]
    opCube = lcube[16, :, :]  # Extract the 16th slice (Longitudinal Plane)
    opCube = opCube[0:32, 0:32]  # Ensure the slice is square (32x32)
    opCube = np.reshape(opCube, 1024)  # Flatten the 2D slice into a 1D vector of size 1024
    opImages.append(opCube)

# Combine the list of flattened slices into a 2D NumPy array
sampleImg = np.array(opImages, dtype="uint8")
print(sampleImg.shape)  # Should output: (number_of_images, 1024)
```

Output:
```
(328, 1024)
```

---

## Notes
- Each 3D nodule image is stored as a `.npy` file with dimensions `(32, 32, 32)`.
- Filtering the dataset based on the `lois` column in the metadata ensures that only high-quality nodules are processed.
- The 16th slice of each nodule is used for 2D analysis, flattened into a vector of size `1024`.

---

## Example Applications
- **3D Analysis**: Use the full 3D cubes (`nodImag`) for volumetric studies.
- **2D Analysis**: Use the 2D slices (`sampleImg`) for simpler models.

---



## Source and terms of use
The cubes are cut from CT scans of the public **LIDC-IDRI** collection of The Cancer Imaging
Archive (TCIA), which is distributed under the Creative Commons Attribution 3.0 licence (CC BY 3.0).
If you use them, follow the TCIA data usage policy and cite:

- S. G. Armato III et al., *The Lung Image Database Consortium (LIDC) and Image Database Resource
  Initiative (IDRI): a completed reference database of lung nodules on CT scans*, Medical Physics
  38(2):915–931, 2011. https://doi.org/10.1118/1.3528204
- *Data From LIDC-IDRI* [Data set], The Cancer Imaging Archive, 2015.
  https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX

The MIT licence of this repository covers the code, not these data.
