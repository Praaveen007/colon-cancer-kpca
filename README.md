# Colon Cancer Detection and Prognosis from Microarray Gene Expression Data Using Machine Learning

IEEE CISCON 2026 (Paper ID 357) — published on IEEE Xplore: https://ieeexplore.ieee.org/document/11709116

Colon tumour vs. normal tissue from microarray gene-expression profiles. Gene-expression features are
reduced with **Kernel PCA (KPCA)** and passed through a parallel optimisation-enhanced classification
stage (AAO / FPO), compared against standard classifiers.

## Results reported in the paper (Table VI, accuracy %)

| Classifier | KPCA | KPCA + AAO | KPCA + FPO |
|---|---|---|---|
| LDC | 72.58 | 83.87 | 88.71 |
| BLDC | 72.58 | 83.87 | 88.71 |
| GMM | 80.65 | 83.87 | 93.55 |
| NBC | 83.87 | 88.71 | 95.16 |
| DT | 82.26 | 85.48 | 91.94 |
| RF | 87.10 | 90.32 | 96.77 |
| SVM (RBF) | 85.48 | 90.32 | 95.16 |

Significance (`code/significance_tests.py`, output in `results/significance_tests.txt`):
Mann–Whitney U, AAO vs FPO: U = 5.0, p = 0.0070; KPCA vs FPO: p = 0.0010; KPCA vs AAO: p = 0.0259.
Friedman (KPCA, AAO, FPO): χ² = 14.0, p = 0.0009.

## Code in this repository

`code/kpca_pipeline.py` is a Python implementation of the KPCA and KPCA + FPO branches. Every step
(KPCA, component scaling, FPO selection) is fitted inside the training folds of a stratified
10-fold cross-validation, so test samples never influence the model.

| Step | Setting |
|---|---|
| Pre-processing | log₂, z-score per patient |
| KPCA | RBF kernel, 40 components; kernel width set relative to the median squared distance |
| FPO | 20 flowers, 30 iterations, switch probability 0.8, Lévy flights; selects a subset of the 40 components (fitness: inner 5-fold CV accuracy) |
| Classifiers | LDC, BLDC (shrinkage LDA), GMM (one per class), NBC, DT, RF, SVM (RBF) |

Measured with this script (`results/kpca_run_log.txt`, seed 7):

| Classifier | KPCA acc % | KPCA + FPO acc % |
|---|---|---|
| LDC | 87.10 | 87.10 |
| BLDC | 90.32 | 88.71 |
| GMM | 87.10 | 87.10 |
| NBC | 87.10 | 87.10 |
| DT | 79.03 | 82.26 |
| RF | 69.35 | 80.65 |
| SVM (RBF) | 83.87 | 83.87 |

These figures differ from the paper's because this script keeps feature extraction and optimisation
strictly inside each training fold; the AAO branch is not included here.

```
pip install numpy scipy scikit-learn
python code/kpca_pipeline.py        # about 1 minute
python code/significance_tests.py
```

## Data

Alon et al., PNAS 96(12), 1999 — 62 samples (40 tumour, 22 normal), 2000 genes
(`data/colon_alon_62x2000.csv`, last column 1 = tumour), from https://github.com/ramey/datamicroarray.

## Authors

Praaveen Hari G S, Dr. R. Harikumar — Bannari Amman Institute of Technology;
Dr. C. Ganesh Babu — PPG Institute of Technology.
