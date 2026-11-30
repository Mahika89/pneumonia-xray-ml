# Pediatric chest X-ray pneumonia benchmark

A reproducible comparison of classical machine learning and a small convolutional neural network on PneumoniaMNIST. The task is binary image classification: normal or pneumonia.

## Test results

The validation-selected **Compact CNN** achieved **86.9% test accuracy** on 624 images. It classified 542 correctly.

| Model | Accuracy | Sensitivity | Specificity | Balanced accuracy | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 62.5% | 100.0% | 0.0% | 50.0% | 0.500 |
| **Compact CNN** (selected on validation) | 86.9% | 98.2% | 67.9% | 83.1% | 0.959 |
| Histogram logistic regression | 75.0% | 78.5% | 69.2% | 73.8% | 0.814 |
| Pixel logistic regression | 87.3% | 97.2% | 70.9% | 84.1% | 0.927 |
| HOG extra trees | 84.5% | 97.7% | 62.4% | 80.0% | 0.911 |
| PIXELS RBF SVM | 87.8% | 97.9% | 70.9% | 84.4% | 0.945 |
| HOG RBF SVM | 87.5% | 98.7% | 68.8% | 83.8% | 0.948 |

![Test ROC curves and the validation-selected model's confusion matrix](results/evaluation.png)

## Dataset and protocol

PneumoniaMNIST is a MedMNIST v2 dataset of 5,856 pediatric chest X-rays, center-cropped and resized to 28 × 28 grayscale. The official split contains 4,708 training images, 524 validation images, and 624 test images. The test split contains 390 pneumonia and 234 normal images. The archive shared 8 distinct pixel-identical images between training and validation. Those images were excluded from validation before tuning, leaving 516 validation images. The test images had zero exact pixel matches in either other split.

- **Models.** Majority-class baseline, intensity-histogram logistic regression, pixel logistic regression, extra trees on histograms of oriented gradients (HOG), RBF SVMs on pixels and HOG, and a compact CNN trained from scratch. The histogram-only model measures how much information global brightness provides after removing spatial layout.
- **Selection.** Model fitting uses the training split. The validation split selects hyperparameters and score cutoffs by balanced accuracy, with ROC AUC breaking model-setting ties. The official test split is used to score the frozen candidates. The results identify the model selected using validation scores.
- **Scope.** The benchmark images are low resolution and pediatric. The supplied archive has no patient identifiers for independently verifying patient-level isolation, and this run has no external cohort. The results describe performance on this benchmark for research and education.

## Reproduce

The reported environment used Python 3.12 on Linux with CPU PyTorch. The first run fetches the dataset from the official Zenodo distribution and checks its SHA-256 digest.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python benchmark.py --output results-local
```

| File | Contents |
| --- | --- |
| `benchmark.py` | Dataset download, preprocessing, model selection, and evaluation |
| `cnn.py` | Compact CPU-trainable convolutional network |
| `results/validation_trials.csv` | Validation thresholds, hyperparameters, and metrics |
| `results/test_metrics.csv` | Test performance and confusion counts for each model |
| `results/run.json` | Checksums, class counts, exact image overlap checks, and package versions |

## References

- [Official MedMNIST dataset on Zenodo](https://doi.org/10.5281/zenodo.10519652)
- [Yang et al., MedMNIST v2, Scientific Data](https://doi.org/10.1038/s41597-022-01721-8)
