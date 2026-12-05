# Medical Image Denoising with Anatomical Probability Maps

## Overview

This project explores a method for reducing noise in medical images while preserving fine anatomical structures.

The main idea is to build an anatomical probability map from annotated images and use it to control the strength of denoising. Regions with a higher probability of containing important structures receive less smoothing.

The implementation uses Python, OpenCV and NumPy, without neural networks.

## Research project report

A detailed research report, including the theoretical background,
proposed methodology, experimental setup, results on the DRIVE
and OCT datasets, and comparative analysis, is available here:
**[Read the research report](researchProj.md)**. 
A revised version of the report, formatted as a scientific article
following the editorial guidelines of Medical Image Analysis,
is available here:
**[Read the scientific article](researchRedactedMd.md)**.

## Datasets

Two retinal imaging datasets were used:

- **Duke OCT:** Retinal OCT images with annotated layers, used to investigate the preservation of the Outer Plexiform Layer (OPL).
- **DRIVE:** Retinal fundus images, used to investigate the preservation of blood vessels. RITE vessel annotations were used for test evaluation.

Training and test images are kept separate when constructing the anatomical probability maps.

## Method

The main steps are:

1. Load and preprocess the medical images.
2. Align anatomical structures across training images.
3. Build an anatomical probability map from the annotations.
4. Apply adaptive Gaussian filtering, using weaker smoothing in regions with higher anatomical probability.
5. Evaluate the results against standard Gaussian filtering and a noise-aware control method.

For DRIVE, the final adaptive method uses a smoothed probability map with a weighting factor of `alpha = 0.5`.

## Results

### OCT

Experiments on the Duke OCT dataset showed that anatomical probability maps can help preserve the OPL during denoising, particularly at lower noise levels.

### DRIVE

The final evaluation used 20 DRIVE test images.

| Metric | Adaptive Tuned | Noise-Aware Control | Strong Gaussian |
|---|---:|---:|---:|
| Global PSNR (dB) | 32.9566 | 32.9226 | 32.9458 |
| Vessel PSNR (dB) | 32.7241 | 32.6839 | 32.6314 |
| Thin-vessel centerline PSNR (dB) | 32.7604 | 32.7089 | 32.6554 |
| Thick-vessel centerline PSNR (dB) | 32.5663 | 32.5449 | 32.4301 |

The adaptive method achieved small average improvements, especially for thin-vessel centerline reconstruction.

The weighting factor was subsequently validated using
leave-one-out cross-validation on the 20 DRIVE training
images, selecting alpha = 0.5 based on mean vessel PSNR.

The DRIVE test set was previously used during exploratory
experiments. Further validation on an independent dataset
is therefore needed.

## Technologies

- Python
- OpenCV
- NumPy
- Matplotlib
- Pandas
- scikit-image
- SciPy
- scikit-learn
- SimpleITK

## Conclusion

The experiments suggest that anatomical probability maps can improve the preservation of fine retinal structures during image denoising.

The improvements are relatively small, and further validation
on independent datasets and under different noise conditions
is needed to assess the generalizability of the proposed method.

## Dataset References

### Duke OCT Dataset

Chiu, S. J., Allingham, M. J., Mettu, P. S., Cousins, S. W., Izatt, J. A., & Farsiu, S. (2015). *Kernel regression based segmentation of optical coherence tomography images with diabetic macular edema*. Biomedical Optics Express, 6(4), 1172–1194.

- [Dataset – Duke VIP Laboratory](https://people.duke.edu/~sf59/Chiu_BOE_2015_dataset.htm)
- [Publication](https://doi.org/10.1364/BOE.6.001172)

### DRIVE Dataset

Staal, J., Abràmoff, M. D., Niemeijer, M., Viergever, M. A., & van Ginneken, B. (2004). *Ridge-based vessel segmentation in color images of the retina*. IEEE Transactions on Medical Imaging, 23(4), 501–509.

- [DRIVE Dataset](https://drive.grand-challenge.org/)
- [Publication](https://doi.org/10.1109/TMI.2004.825627)

### RITE Annotations

Hu, Q., Abràmoff, M. D., & Garvin, M. K. (2013).
*Automated separation of binary overlapping trees in
low-contrast color retinal images*.
MICCAI 2013, 436–443.

- [Dataset](https://eye.medicine.uiowa.edu/rite-dataset)
- [Publication](https://doi.org/10.1007/978-3-642-40763-5_54)

### Dataset Usage

The datasets are used for academic research and educational purposes. Original medical images and annotations are not included in this repository.

The Duke OCT dataset prohibits redistribution and commercialization. Users should consult the original dataset sources for applicable usage conditions.

## Running the Experiments

### 1. Project Setup

Clone the repository:

```bash
git clone https://github.com/daisy1237/MedicalImageDenoising.git
cd MedicalImageDenoising
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

All commands below must be executed from the project root.

### 2. Dataset Preparation

Download the DRIVE, RITE and Duke OCT datasets from
the sources listed in the Dataset References section.

Organize the datasets using the following structure:

```text
data/
├── DRIVE/
│   ├── training/
│   │   ├── images/
│   │   ├── 1st_manual/
│   │   └── mask/
│   └── test/
│       ├── images/
│       ├── mask/
│       └── rite_manual/
└── 2015_BOE_Chiu/
    ├── Subject_01.mat
    ├── Subject_02.mat
    ├── ...
    └── Subject_10.mat
```

RITE vessel masks must be prepared as binary PNG
files named `01_rite.png` through `20_rite.png`
and placed in the `rite_manual/` directory.

Original datasets are not included in the repository
due to their usage and redistribution conditions.

### 3. Synthetic Experiment

Run the synthetic experiment to illustrate the
construction of an anatomical probability map
and the adaptive filtering process:

```bash
python -m experiments.syntheticExample
```

This experiment does not require medical datasets.

The generated figure is saved in:

`results/synthetic_example/synthetic_example.png`

### 4. DRIVE Experiments

#### Build the anatomical probability maps

```bash
python -c "from experiments.buildProbabilityMap import buildDriveProbabilityMaps; buildDriveProbabilityMaps()"
```

#### Evaluate the probability maps using leave-one-out validation

```bash
python -c "from experiments.evaluateDriveProbabilityMap import evaluateLeaveOneOut; evaluateLeaveOneOut()"
```

#### Reproduce the alpha parameter selection

```bash
python -m experiments.tuneDriveAlpha
```

#### Run the final adaptive filtering evaluation

```bash
python -m experiments.evaluateDriveAdaptive
```

#### Generate final figures and vessel thickness statistics

```bash
python -m experiments.generateDriveFinalFigures
```

### 5. OCT Experiments

The final OCT evaluation requires the probability map
and validity count generated from training subjects 1–8:

- `results/opl_probability_map_v4_train.npy`
- `results/opl_valid_count_v4_train.npy`

Run the final Adaptive V4 evaluation on test
subjects 9 and 10:

```bash
python -c "from experiments.evaluateAdaptiveV4Final import evaluateAdaptiveV4Final; evaluateAdaptiveV4Final()"
```

Analyze the variability of the results:

```bash
python -c "from experiments.analyzeFinalVariability import analyzeFinalVariability; analyzeFinalVariability()"
```

### 6. Results

Experimental results are stored in the `results/`
directory, including:

- Anatomical probability maps (`.npy`)
- Individual and aggregated evaluation metrics (`.csv`)
- Statistical analysis results (`.csv`)
- Visual comparisons and figures (`.png`)

The experimental methodology, mathematical models
and interpretation of the results are presented in
the research report and scientific article.
