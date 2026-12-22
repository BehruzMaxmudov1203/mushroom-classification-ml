# Mushroom Classification: Edible vs. Poisonous (UCI Mushroom data)

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Not a safety tool.** This is an educational machine-learning project on a benchmark dataset. It must not be used to decide whether a mushroom is edible.

A study of how much of the UCI Mushroom benchmark is explained by a few simple attributes, with a leakage-free model comparison: four classifiers are compared by cross-validation on the training set, the test set is used once, and the decision rules of a shallow tree are exported as text.

## Key findings

All results come from `reports/metrics.json`, written by `python -m src.train`.

- The dataset is almost deterministic. A decision tree that sees only `odor` reaches a cross-validated accuracy of **0.9851 ± 0.0032**; with all 21 attributes a decision tree reaches 0.9997 ± 0.0006.
- With one-hot encoding, the four models' mean CV accuracies range from 0.9994 to 1.0000, so the ranking between them is not meaningful. The earlier version encoded nominal attributes as integers with `LabelEncoder`; with such integer codes Logistic Regression reaches only 0.9477 ± 0.0043 CV accuracy (one-hot: 0.9994 ± 0.0012), so the old ranking was an encoding artefact.
- Selected by CV: **Random Forest**. On the held-out test set (1,625 rows, used once) it has accuracy 1.0000 and 0 false negatives. A perfect score on this split says nothing about real mushrooms (see Limitations).

## Results

### Model comparison: stratified 5-fold CV on the training set (6,499 rows)

| Model | Accuracy | F1 (poisonous) | Recall (poisonous) |
| --- | --- | --- | --- |
| Decision Tree | 0.9997 ± 0.0006 | 0.9997 ± 0.0006 | 0.9994 ± 0.0013 |
| Logistic Regression | 0.9994 ± 0.0012 | 0.9994 ± 0.0013 | 0.9987 ± 0.0026 |
| K-Nearest Neighbors | 0.9994 ± 0.0012 | 0.9994 ± 0.0013 | 0.9987 ± 0.0026 |
| Random Forest | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

Selection rule: highest mean F1; ties broken by mean accuracy, then lower standard deviation, then the order in the table.

### Test set: Random Forest, used once (1,625 rows)

| Accuracy | F1 | Precision | Recall | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.0000 | 1.0000 | 1.0000 | 1.0000 | 842 | 0 | 0 | 783 |

<p align="center">
  <img src="figures/model_comparison.png" width="48%" alt="Cross-validated accuracy and F1 per model" />
  <img src="figures/confusion_matrix.png" width="40%" alt="Test-set confusion matrix of the selected model" />
</p>

### How much does one attribute explain?

Cross-validated accuracy of a decision tree that sees a single attribute (training set, top 5 of 21):

| Attribute | CV accuracy |
| --- | --- |
| `odor` | 0.9851 ± 0.0032 |
| `spore-print-color` | 0.8692 ± 0.0089 |
| `gill-color` | 0.8043 ± 0.0098 |
| `stalk-surface-above-ring` | 0.7767 ± 0.0119 |
| `ring-type` | 0.7752 ± 0.0162 |

Accuracy of decision trees limited to a maximum depth (all attributes, CV on the training set):

| Max depth | CV accuracy |
| --- | --- |
| 1 | 0.8871 ± 0.0047 |
| 2 | 0.9555 ± 0.0045 |
| 3 | 0.9860 ± 0.0030 |
| 4 | 0.9926 ± 0.0022 |
| 5 | 0.9997 ± 0.0006 |
| 6 | 0.9997 ± 0.0006 |

![Class distribution and class by odor code](figures/eda_distribution.png)

### Decision rules of a depth-3 tree

The tree has 7 leaves and a CV accuracy of 0.9860 ± 0.0030. `odor_n > 0.50` means "odor code is `n` (none)"; all codes are listed in [`data/README.md`](data/README.md). Full output: [`reports/decision_rules.txt`](reports/decision_rules.txt).

```text
|--- odor_n <= 0.50
|   |--- stalk-root_c <= 0.50
|   |   |--- stalk-surface-below-ring_y <= 0.50
|   |   |   |--- class: poisonous
|   |   |--- stalk-surface-below-ring_y >  0.50
|   |   |   |--- class: edible
|   |--- stalk-root_c >  0.50
|   |   |--- habitat_d <= 0.50
|   |   |   |--- class: edible
|   |   |--- habitat_d >  0.50
|   |   |   |--- class: poisonous
|--- odor_n >  0.50
|   |--- spore-print-color_r <= 0.50
|   |   |--- stalk-surface-below-ring_y <= 0.50
|   |   |   |--- class: edible
|   |   |--- stalk-surface-below-ring_y >  0.50
|   |   |   |--- class: poisonous
|   |--- spore-print-color_r >  0.50
|   |   |--- class: poisonous
```

## Method

1. Load `data/mushrooms.csv` and drop `veil-type`, which has a single value.
2. Stratified 80/20 train/test split (`random_state=42`).
3. Every model is a `Pipeline(OneHotEncoder(handle_unknown="ignore"), model)`, so the encoder is fitted inside each training fold only and unseen categories do not break prediction.
4. Compare Decision Tree, Logistic Regression, K-Nearest Neighbors and Random Forest with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the training set.
5. Refit the selected model on the full training set and evaluate it once on the test set.
6. Interpretability: single-attribute CV accuracy, accuracy by tree depth, and `sklearn.tree.export_text` rules of a depth-limited tree.
7. Split diagnostics, after model selection: for each test row, the training rows that differ from it in one attribute, and the test accuracy of always predicting the more frequent training class.

## Dataset

UCI Machine Learning Repository, Mushroom data set: 8,124 rows (4,208 edible, 3,916 poisonous) and 22 nominal attributes. `stalk-root` uses `?` for missing values in 2,480 rows; the pipeline keeps `?` as its own category. The data set is distributed under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence ([doi:10.24432/C5959T](https://doi.org/10.24432/C5959T)). Details, citation and the code meanings: [`data/README.md`](data/README.md).

## Project structure

```text
mushroom-classification-ml/
├── data/
│   ├── mushrooms.csv                  # UCI Mushroom data (CSV copy)
│   └── README.md                      # source notes and codebook
├── figures/                           # charts written by src/train.py
├── notebooks/
│   └── mushroom_classification.ipynb  # original exploratory notebook (superseded, see note inside)
├── reports/
│   ├── metrics.json                   # all results quoted in this README
│   └── decision_rules.txt             # export_text rules of the depth-limited tree
├── src/
│   └── train.py                       # pipeline and CLI
├── tests/                             # unit, smoke and contract tests
├── requirements.txt                   # runtime dependencies
└── requirements-dev.txt               # test and lint tools
```

## Quick start

```bash
git clone https://github.com/BehruzMaxmudov1203/mushroom-classification-ml.git
cd mushroom-classification-ml
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.train                # or: python src/train.py
```

Options: `--data-path`, `--reports-dir`, `--figures-dir`, `--rules-depth`, `--no-plots`.

Tests and lint:

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check .
pytest --cov
```

The contract tests re-run the pipeline, compare the fresh results with `reports/metrics.json`, and check that the numbers quoted in this README match that file and the data. All random seeds are fixed (`random_state=42`); library versions used for the committed reports are recorded in `reports/metrics.json`.

## Limitations

- **Do not use this model, or any model trained on this dataset, to decide whether a mushroom is edible.** According to the UCI description, the rows are hypothetical samples of 23 species of the Agaricus and Lepiota family derived from a field guide, and species of unknown edibility were merged into the poisonous class. The data cover a small part of real mushroom diversity, and in practice attributes such as odor would have to be judged by a person, which adds errors this dataset does not contain.
- **Near-duplicate rows.** No test row is an exact copy of a training row, but every test row has at least 2 (median 9) training rows that differ from it in exactly one of the 21 attributes, and all of those rows have the same class. The perfect test score therefore shows that the classes are separable inside this generated table; it is not evidence that a model generalises. For scale, always predicting the more frequent class scores 0.5182 on the test set. These figures are recorded under `split_diagnostics` in `reports/metrics.json`.
- The near-perfect scores reflect how separable this benchmark is, not the quality of the models. A single split and 5-fold CV on 8,124 rows cannot show how a model behaves on mushrooms outside the dataset.
- The selected model is not saved and there is no prediction interface; the project is an analysis, not an application.
- The notebook in `notebooks/` is the original exploratory version and uses the superseded protocol.

## License

The code is released under the MIT License, see [LICENSE](LICENSE). The data in `data/mushrooms.csv` are not covered by it: they come from the UCI Machine Learning Repository and are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The citation is in [`data/README.md`](data/README.md).

## Authorship and AI assistance

The December 2026 revision (one-hot encoding pipeline, cross-validated model selection with a single test evaluation, interpretability analysis and rule export, removal of unsupported safety claims, tests and CI) was implemented with an AI coding assistant (Claude); the commits carry a `Co-Authored-By` trailer.
