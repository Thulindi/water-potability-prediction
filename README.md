# Water Potability Prediction

Can nine water quality measurements predict a sample's potability label? This team project compares five scikit-learn classifiers and a TensorFlow neural network. Each notebook includes the original semester outputs so you can inspect the results without training a model.

The neural network classified **436 of 656 samples correctly** in its saved run. It also labeled 98 non-potable samples as potable. That error count matters when interpreting the 66.46% accuracy. This is an academic experiment. Never use its predictions to decide whether to drink water.

## Explore the experiments

| Notebook | What it covers |
| --- | --- |
| [Deep neural network](deep-neural-network.ipynb) | Missing values, class balance, correlations, SMOTE, training logs and a confusion matrix |
| [Logistic regression](logistic-regression.ipynb) | Regularization strength, solver choice and ROC curves |
| [Decision tree](decision-tree.ipynb) | Depth and minimum sample counts for splits and leaves |
| [Random forest](random-forest.ipynb) | Tree count, split criteria, depth and ROC curves |
| [Support vector machine](support-vector-machine.ipynb) | Kernels, regularization, gamma and ROC curves |
| [K-nearest neighbors](k-nearest-neighbors.ipynb) | Neighbor count, weighting and distance metrics |

[Read the experiment report](REPORT.md) for the recorded scores, the different evaluation splits and the limits of the comparison.

## Run locally

Use Python 3.12 in a virtual environment. Start in the repository root.

```sh
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux. Then run the following commands in the same shell.

```sh
python -m pip install -r requirements.txt
python prepare_data.py
python -m jupyterlab
```

Open any notebook and run its cells in order. The decision tree is a quick starting point. The full random forest grid evaluates 216 configurations across five folds, so it takes longer. The neural network writes `water_quality_model_ALT.h5` and `scaler_ALT.joblib` in the working directory.

## Data and reproducibility

[Water Quality on Kaggle](https://www.kaggle.com/datasets/adityakadiwal/water-potability) provides the 3,276-row CSV. The [setup script](prepare_data.py) downloads the archive and verifies the CSV checksum. If the download is unavailable, extract `water_potability.csv` beside the notebooks and rerun the script.

- **Neural network** uses `water_potability.csv` directly. Rerunning training can produce different results.
- **Other five notebooks** use `train_preprocessed.csv`. The original intermediate file was missing from the submission. If you have it, place it in the repository root before running setup. Otherwise, the script creates a replacement from the raw data, with median imputation and standardization fitted on the training split. It preserves the raw row order and all 3,276 records. Existing files are left in place.

The replacement supports new experiments. It cannot reproduce the exact semester scores. The original training code is preserved in each notebook, including the evaluation choices discussed in the report.

## Credits

Group coursework for IT2011, Artificial Intelligence and Machine Learning, Year 2 Semester 1 (2025), Sri Lanka Institute of Information Technology. Six team members each worked on a classifier. The report summarizes the group submission without publishing the student roster.
