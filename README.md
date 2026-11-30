# Asthma and COPD Classification from 129Xe MRI

Trained vision transformer that classifies patients as asthma or COPD from hyperpolarised 129Xe ventilation MRI,
with occlusion sensitivity maps showing which regions influenced the prediction.

## Paper

If you use this model, please cite:

Astley JR, Smith LJ, Biancardi AM, Hughes R, Lawson R, Tahir BA, Marshall H, Wild JM. **Explainable artificial intelligence-based classification of asthma and COPD from xenon-129 ventilation magnetic resonance imaging**. *ERJ Open Research*, 2026. [https://doi.org/10.1183/23120541.00234-2026](https://doi.org/10.1183/23120541.00234-2026)

## 1. Install

You need [conda](https://docs.conda.io) and [Git LFS](https://git-lfs.com) (the trained model is stored with Git LFS).

```bash
git lfs install
git clone https://github.com/josh-astleyK/Asthma-COPD-Classification.git
cd Asthma-COPD-Classification
conda env create -f environment.yml
conda activate asthma-copd-classification
```

## 2. Prepare your images

- One 129Xe ventilation scan per participant, as a 3D NIfTI file (`.nii` or `.nii.gz`)
- Any image size: padding, intensity scaling and resizing to 128 x 128 x 32 are done automatically

## 3. Run inference

From the repository folder, for one scan or a folder of scans:

```bash
python predict.py --input path/to/scan.nii.gz
```

```bash
python predict.py --input path/to/folder
```

The trained model is loaded automatically. Results are printed and saved to `predictions.csv` (change the name with
`--output`):

| Column | Meaning |
|---|---|
| `prediction` | `asthma` or `COPD` |
| `probability_asthma`, `probability_copd` | Softmax outputs of the network (they add up to 1) |

The model only chooses between asthma and COPD. It will give one of these two answers for any image, including
healthy lungs, other diseases or unsuitable scans.

### Occlusion sensitivity maps

```bash
python predict.py --input path/to/folder --maps maps
```

For each scan this saves a map on the same voxel grid as the input, so the two can be overlaid. Each value is the
network's score for the predicted class when that region is hidden: **lower values mark regions that mattered more**.

With `--maps`, `predictions.csv` also gets two sphericity scores for each scan (0 to 1, where 1 is most sphere-like):

| Column | Meaning |
|---|---|
| `sphericity_largest` | Sphericity of the largest region |
| `sphericity_mean_top3` | Mean sphericity of the three largest regions |

The regions are the 10% of voxels with the **highest** map values (where hiding the region left the predicted-class
score highest), measured on the 128 x 128 x 32 network grid after 3 x 3 x 3 closing and opening, with surface area
counted in boundary voxels.

Maps are slow to compute without a GPU (several minutes per scan) and can need about 17 GB of memory.

## Testing

Installation and inference were tested on Linux and macOS (CPU) using synthetic images. Classification was also tested
on the study's held-out test set.

## Intended use

Research use only. This is not a medical device and must not be used for clinical decision-making.
