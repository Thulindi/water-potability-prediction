# Water potability experiment report

The project asks how well different classifiers distinguish the two values of `Potability`. The dataset records pH, hardness, solids, chloramines, sulfate, conductivity, organic carbon, trihalomethanes and turbidity. A label of 1 denotes potable water and 0 denotes non-potable water.

## Data quality

The [original CSV](https://www.kaggle.com/datasets/adityakadiwal/water-potability) contains 1,998 negative and 1,278 positive examples. Predicting class 0 for every row would give 60.99% accuracy on the full dataset and miss every positive example. This imbalance makes it useful to compare precision, recall and confusion matrices alongside accuracy.

| Feature | Missing values out of 3,276 |
| --- | ---: |
| Sulfate | 781 |
| pH | 491 |
| Trihalomethanes | 162 |

The [neural network notebook](deep-neural-network.ipynb) visualizes missing values, distributions, outliers, class counts and correlations. It uses KNN imputation, a stratified split, SMOTE on the training data and standardization. The saved model has two 32-unit ReLU layers with 20% dropout and a sigmoid output. This is the alternative architecture recorded in the submitted notebook.

## What the saved runs show

Each row below describes **one configuration**. The five classical models use the grid search results recorded in their notebooks. The metrics for class 1 describe how often predicted positives were correct (precision) and how many actual positives the model found (recall).

| Saved run | Evaluated rows | Accuracy | Precision | Recall | F1 | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Neural network](deep-neural-network.ipynb) | 656 | 66.46% | 0.58 | 0.52 | 0.55 | — |
| [Logistic regression](logistic-regression.ipynb) | 519 | 60.69% | 0.667 | 0.010 | 0.019 | 0.515 |
| [Decision tree](decision-tree.ipynb) | 519 | 60.50% | 0.500 | 0.054 | 0.097 | 0.490 |
| [Support vector machine](support-vector-machine.ipynb) | 519 | 60.31% | 0.333 | 0.005 | 0.010 | 0.488 |
| [Random forest](random-forest.ipynb) | 519 | 60.31% | 0.000 | 0.000 | 0.000 | 0.505 |
| [K-nearest neighbors](k-nearest-neighbors.ipynb) | 519 | 57.80% | 0.444 | 0.273 | 0.338 | 0.500 |

The original comparison sheet selected each metric's best value across configurations. This can combine results from different runs. For example, the default decision tree recorded an F1 of 0.391 while the grid search tree reached 60.50% accuracy with an F1 of only 0.097. The table uses values from the same run across each row. The neural network did not report ROC AUC.

### Neural network errors

| Actual label | Predicted non-potable | Predicted potable |
| --- | ---: | ---: |
| Non-potable | 302 | 98 |
| Potable | 122 | 134 |

Of 232 positive predictions, 98 were false positives. The network also missed 122 of the 256 positive examples. The overall accuracy alone hides both errors.

## Evaluation limits

- The neural network and the five classical models used different sample sets. Comparing these scores cannot establish a winning model.
- The neural network imputes before splitting and includes the target in the imputation input. It also uses the evaluation partition for early stopping. Both choices can bias evaluation.
- The five classical notebooks expect an earlier preprocessing export and include preprocessing before the train/test split. The logistic regression notebook ends with an illustrative chart of hard-coded values. Use the recorded metrics above when comparing runs.
- For a fresh benchmark, reserve one test split for all six models. Fit imputation, scaling and any resampling inside the training folds. Use a separate validation set for early stopping, and evaluate the final choices on the untouched test partition.
- The data alone cannot show how performance changes across water sources or communities. The models are educational and cannot establish drinking-water safety.
