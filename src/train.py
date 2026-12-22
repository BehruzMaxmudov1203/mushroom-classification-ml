"""Mushroom classification: model comparison with an untouched test set.

Pipeline
--------
1. Load the UCI Mushroom data and drop the constant ``veil-type`` column.
2. Stratified 80/20 train/test split (``random_state=42``).
3. Every model is a ``Pipeline(OneHotEncoder(handle_unknown="ignore"), model)``,
   so the encoder is fitted inside each training fold only.
4. Models are compared with stratified 5-fold cross-validation on the training
   set; the model with the best mean F1 (poisonous = positive class) is
   selected. The test set is used once, for the selected model only.
5. Interpretability: cross-validated accuracy of one-feature models, accuracy
   of shallow trees by depth, and the decision rules of a depth-limited tree
   (``sklearn.tree.export_text``).
6. Split diagnostics: how close each test row is to the training rows, and the
   test accuracy of always predicting the more frequent training class. They
   describe the split and are not used to select a model.

All numbers are written to ``reports/metrics.json``; the rules go to
``reports/decision_rules.txt``.

This is an educational project on a benchmark dataset. It must not be used to
decide whether a real mushroom is safe to eat.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "data" / "mushrooms.csv"
DEFAULT_REPORTS_DIR = ROOT / "reports"
DEFAULT_FIGURES_DIR = ROOT / "figures"
# Official UCI archive; data/mushrooms.csv is its agaricus-lepiota.data file
# with a header row added.
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/73/mushroom.zip"
UCI_DATA_MEMBER = "agaricus-lepiota.data"
UCI_DATA_SHA256 = "e65d082030501a3ebcbcd7c9f7c71aa9d28fdfff463bf4cf4716a3fe13ac360e"
COLUMNS = (
    "class",
    "cap-shape",
    "cap-surface",
    "cap-color",
    "bruises",
    "odor",
    "gill-attachment",
    "gill-spacing",
    "gill-size",
    "gill-color",
    "stalk-shape",
    "stalk-root",
    "stalk-surface-above-ring",
    "stalk-surface-below-ring",
    "stalk-color-above-ring",
    "stalk-color-below-ring",
    "veil-type",
    "veil-color",
    "ring-number",
    "ring-type",
    "spore-print-color",
    "population",
    "habitat",
)

TARGET = "class"
POSITIVE_LABEL = "p"  # poisonous
CONSTANT_COLUMNS = ("veil-type",)
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
RULES_MAX_DEPTH = 3
DEPTH_CURVE = (1, 2, 3, 4, 5, 6)
CV_SCORING = ("accuracy", "f1", "precision", "recall")


def download_data(destination: Path, url: str = UCI_ZIP_URL) -> Path:
    """Rebuild ``mushrooms.csv`` from the UCI archive after checking its SHA-256."""
    with urlopen(url, timeout=60) as response:
        archive = response.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        raw = zf.read(UCI_DATA_MEMBER)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != UCI_DATA_SHA256:
        raise ValueError(
            f"{UCI_DATA_MEMBER} from {url} has SHA-256 {digest}, expected {UCI_DATA_SHA256}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes((",".join(COLUMNS) + "\n").encode("ascii") + raw)
    return destination


def load_data(data_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the dataset and drop constant columns.

    If the default ``data/mushrooms.csv`` is missing, it is rebuilt from the UCI
    archive. A custom path that does not exist is an error.
    """
    path = Path(data_path)
    if not path.exists():
        if path.resolve() != DEFAULT_DATA_PATH.resolve():
            raise FileNotFoundError(f"{path} not found")
        print(f"[WARN] {path} not found; downloading {UCI_ZIP_URL}")
        download_data(path, url=UCI_ZIP_URL)
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"column {TARGET!r} not found in {path}")
    return df.drop(columns=[c for c in CONSTANT_COLUMNS if c in df.columns])


def split_data(
    df: pd.DataFrame, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Stratified train/test split; the target is encoded as 1 = poisonous, 0 = edible."""
    X = df.drop(columns=TARGET)
    y = (df[TARGET] == POSITIVE_LABEL).astype(int).to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def make_pipeline(estimator: BaseEstimator) -> Pipeline:
    """One-hot encode the nominal features, then fit ``estimator``."""
    return Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore")), ("model", estimator)])


def candidate_models(random_state: int = RANDOM_STATE) -> dict[str, BaseEstimator]:
    """Models to compare. The order is the tie-break order (simpler models first)."""
    return {
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "K-Nearest Neighbors": KNeighborsClassifier(),
        "Random Forest": RandomForestClassifier(random_state=random_state),
    }


def make_cv(random_state: int = RANDOM_STATE) -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=random_state)


def cross_validate_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    models: dict[str, BaseEstimator] | None = None,
    cv: StratifiedKFold | None = None,
) -> pd.DataFrame:
    """Cross-validate every model on the training set only.

    Returns one row per model with ``<metric>_mean`` and ``<metric>_std`` columns.
    """
    models = candidate_models() if models is None else models
    cv = make_cv() if cv is None else cv
    rows = {}
    for name, estimator in models.items():
        scores = cross_validate(
            make_pipeline(estimator), X_train, y_train, cv=cv, scoring=CV_SCORING
        )
        rows[name] = {
            f"{metric}_{stat}": float(getattr(np, stat)(scores[f"test_{metric}"]))
            for metric in CV_SCORING
            for stat in ("mean", "std")
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def select_model(cv_results: pd.DataFrame) -> str:
    """Best mean CV F1; ties -> higher mean accuracy -> lower F1 std -> candidate order."""
    order = {name: i for i, name in enumerate(cv_results.index)}
    return min(
        cv_results.index,
        key=lambda name: (
            -round(cv_results.loc[name, "f1_mean"], 12),
            -round(cv_results.loc[name, "accuracy_mean"], 12),
            round(cv_results.loc[name, "f1_std"], 12),
            order[name],
        ),
    )


def evaluate_on_test(model: Pipeline, X_test: pd.DataFrame, y_test: np.ndarray) -> dict:
    """Metrics of a fitted model on the held-out test set (call once)."""
    y_pred = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    return {
        "n_samples": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _cv_accuracy(
    X: pd.DataFrame,
    y: np.ndarray,
    estimator: BaseEstimator,
    cv: StratifiedKFold,
    pipeline: Pipeline | None = None,
) -> tuple[float, float]:
    pipeline = make_pipeline(estimator) if pipeline is None else pipeline
    scores = cross_validate(pipeline, X, y, cv=cv, scoring="accuracy")
    return float(scores["test_score"].mean()), float(scores["test_score"].std())


def encoding_comparison(
    X_train: pd.DataFrame, y_train: np.ndarray, cv: StratifiedKFold | None = None
) -> dict[str, dict[str, float]]:
    """CV accuracy of every model with integer (ordinal) codes instead of one-hot.

    Integer codes, as produced by the earlier per-column ``LabelEncoder``,
    impose an arbitrary order on nominal categories.
    """
    cv = make_cv() if cv is None else cv
    out = {}
    for name, estimator in candidate_models().items():
        ordinal = Pipeline(
            [
                ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                ("model", estimator),
            ]
        )
        mean, std = _cv_accuracy(X_train, y_train, estimator, cv, pipeline=ordinal)
        out[name] = {"accuracy_mean": mean, "accuracy_std": std}
    return out


def single_feature_accuracy(
    X_train: pd.DataFrame, y_train: np.ndarray, cv: StratifiedKFold | None = None
) -> pd.DataFrame:
    """CV accuracy of a decision tree that sees one feature at a time (training set only)."""
    cv = make_cv() if cv is None else cv
    rows = []
    for feature in X_train.columns:
        mean, std = _cv_accuracy(
            X_train[[feature]], y_train, DecisionTreeClassifier(random_state=RANDOM_STATE), cv
        )
        rows.append({"feature": feature, "accuracy_mean": mean, "accuracy_std": std})
    return pd.DataFrame(rows).sort_values("accuracy_mean", ascending=False, ignore_index=True)


def depth_curve(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    depths: Sequence[int] = DEPTH_CURVE,
    cv: StratifiedKFold | None = None,
) -> dict[int, dict[str, float]]:
    """CV accuracy of decision trees limited to each depth (all features)."""
    cv = make_cv() if cv is None else cv
    out = {}
    for depth in depths:
        tree = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        mean, std = _cv_accuracy(X_train, y_train, tree, cv)
        out[depth] = {"accuracy_mean": mean, "accuracy_std": std}
    return out


def extract_rules(
    X_train: pd.DataFrame, y_train: np.ndarray, max_depth: int = RULES_MAX_DEPTH
) -> tuple[str, Pipeline]:
    """Fit a depth-limited tree on the training set and return its rules as text.

    Feature names look like ``odor_n`` (column ``odor`` has code ``n``); see
    ``data/README.md`` for the code meanings.
    """
    pipeline = make_pipeline(
        DecisionTreeClassifier(max_depth=max_depth, random_state=RANDOM_STATE)
    ).fit(X_train, y_train)
    names = list(pipeline.named_steps["onehot"].get_feature_names_out())
    rules = export_text(
        pipeline.named_steps["model"], feature_names=names, class_names=["edible", "poisonous"]
    )
    return rules, pipeline


def split_diagnostics(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """How close the test rows are to the training rows, and a majority-class baseline.

    For every test row, count the training rows that differ from it in exactly
    one attribute (Hamming distance 1) and check whether any of them has the
    other class. Computed after model selection; not used by it.
    """
    distance = np.zeros((len(X_test), len(X_train)), dtype=np.int16)
    for column in X_train.columns:
        categories = pd.Index(sorted(set(X_train[column]) | set(X_test[column])))
        test_codes = categories.get_indexer(X_test[column])
        train_codes = categories.get_indexer(X_train[column])
        distance += test_codes[:, None] != train_codes[None, :]
    one_apart = distance == 1
    neighbours = one_apart.sum(axis=1)
    other_class = one_apart & (y_train[None, :] != y_test[:, None])
    majority = int(np.bincount(y_train).argmax())
    return {
        "n_attributes": int(X_train.shape[1]),
        "test_rows_with_exact_copy_in_train": int((distance == 0).any(axis=1).sum()),
        "train_rows_one_attribute_apart": {
            "min": int(neighbours.min()),
            "median": float(np.median(neighbours)),
            "max": int(neighbours.max()),
        },
        "test_rows_without_such_a_neighbour": int((neighbours == 0).sum()),
        "neighbours_with_the_other_class": int(other_class.sum()),
        "majority_class_baseline_test_accuracy": float(np.mean(y_test == majority)),
    }


def environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
    }


def run(data_path: str | Path = DEFAULT_DATA_PATH, rules_depth: int = RULES_MAX_DEPTH) -> dict:
    """Run the full protocol and return a JSON-serialisable result dictionary."""
    df = load_data(data_path)
    X_train, X_test, y_train, y_test = split_data(df)
    cv = make_cv()

    cv_results = cross_validate_models(X_train, y_train, cv=cv)
    selected = select_model(cv_results)
    final_model = make_pipeline(candidate_models()[selected]).fit(X_train, y_train)
    test_metrics = evaluate_on_test(final_model, X_test, y_test)  # the only use of the test set

    single = single_feature_accuracy(X_train, y_train, cv=cv)
    all_features = cv_results.loc["Decision Tree", ["accuracy_mean", "accuracy_std"]]
    rules, rules_model = extract_rules(X_train, y_train, rules_depth)
    rules_cv = _cv_accuracy(
        X_train,
        y_train,
        DecisionTreeClassifier(max_depth=rules_depth, random_state=RANDOM_STATE),
        cv,
    )

    return {
        "data": {
            "n_samples": int(len(df)),
            "n_features": int(df.shape[1] - 1),
            "class_counts": {str(k): int(v) for k, v in df[TARGET].value_counts().items()},
            "dropped_constant_columns": list(CONSTANT_COLUMNS),
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
        },
        "protocol": {
            "split": f"stratified train/test split, test_size={TEST_SIZE}, "
            f"random_state={RANDOM_STATE}",
            "encoding": "OneHotEncoder(handle_unknown='ignore') inside each Pipeline",
            "cv": f"StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, "
            f"random_state={RANDOM_STATE}) on the training set",
            "selection": "highest mean CV F1 (poisonous = positive); ties: accuracy, "
            "lower std, candidate order",
            "test_set": "used once, for the selected model only",
            "split_diagnostics": "computed after model selection; not used by it",
        },
        "cv_results": {name: row.to_dict() for name, row in cv_results.iterrows()},
        "selected_model": selected,
        "test": test_metrics,
        "interpretability": {
            "all_features_decision_tree_cv_accuracy": {
                "mean": float(all_features["accuracy_mean"]),
                "std": float(all_features["accuracy_std"]),
            },
            "single_feature_cv_accuracy": {
                r.feature: {"mean": r.accuracy_mean, "std": r.accuracy_std}
                for r in single.itertuples()
            },
            "depth_curve_cv_accuracy": {
                str(k): v for k, v in depth_curve(X_train, y_train, cv=cv).items()
            },
            "ordinal_encoding_cv_accuracy": encoding_comparison(X_train, y_train, cv=cv),
            "rules_tree": {
                "max_depth": rules_depth,
                "n_leaves": int(rules_model.named_steps["model"].get_n_leaves()),
                "cv_accuracy_mean": rules_cv[0],
                "cv_accuracy_std": rules_cv[1],
            },
        },
        "split_diagnostics": split_diagnostics(X_train, X_test, y_train, y_test),
        "rules_text": rules,
        "environment": environment(),
        "_models": {
            "final": final_model,
            "X_test": X_test,
            "y_test": y_test,
            "cv_results": cv_results,
            "df": df,
        },
    }


def write_reports(result: dict, reports_dir: Path) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics = {k: v for k, v in result.items() if not k.startswith("_") and k != "rules_text"}
    metrics_path = reports_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    rules_path = reports_dir / "decision_rules.txt"
    depth = result["interpretability"]["rules_tree"]["max_depth"]
    header = (
        f"# Decision rules of a depth-{depth} tree fitted on the training set.\n"
        "# Feature 'odor_n' = 1 means odor code 'n'; codes are listed in data/README.md.\n"
        "# Educational example only: not a guide for deciding whether a mushroom is edible.\n\n"
    )
    rules_path.write_text(header + result["rules_text"], encoding="utf-8")
    return metrics_path, rules_path


def save_visualizations(result: dict, output_dir: Path) -> list[Path]:
    """Write the EDA chart, the CV comparison and the test confusion matrix."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    models = result["_models"]
    df, cv_results = models["df"], models["cv_results"]
    palette = {"e": "#2ecc71", "p": "#e74c3c"}  # edible green, poisonous red
    classes = ["e", "p"]
    paths = []

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = sns.countplot(
        data=df,
        x=TARGET,
        hue=TARGET,
        order=classes,
        hue_order=classes,
        palette=palette,
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Class distribution (e = edible, p = poisonous)", fontweight="bold")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Samples")
    for patch in ax.patches:
        ax.annotate(
            f"{int(patch.get_height())}",
            (patch.get_x() + patch.get_width() / 2.0, patch.get_height()),
            ha="center",
            va="center",
            xytext=(0, 5),
            textcoords="offset points",
        )
    sns.countplot(
        data=df,
        x="odor",
        hue=TARGET,
        order=sorted(df["odor"].unique()),
        hue_order=classes,
        palette=palette,
        ax=axes[1],
    )
    axes[1].set_title("Class by odor code", fontweight="bold")
    axes[1].set_xlabel("Odor code (see data/README.md)")
    axes[1].set_ylabel("Samples")
    fig.tight_layout()
    paths.append(output_dir / "eda_distribution.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    # Points, not bars: the y-axis is zoomed in, and bar lengths would exaggerate
    # differences of a few thousandths. Error bars stop at 1, the highest possible score.
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(cv_results))
    offset = 0.12
    for shift, metric, color, marker in (
        (-offset, "accuracy", "#257de0", "o"),
        (offset, "f1", "#f47230", "s"),
    ):
        mean = cv_results[f"{metric}_mean"].to_numpy()
        std = cv_results[f"{metric}_std"].to_numpy()
        ax.errorbar(
            x + shift,
            mean,
            yerr=[std, np.minimum(std, 1.0 - mean)],
            fmt=marker,
            markersize=8,
            capsize=4,
            elinewidth=2,
            label=f"{metric} (CV mean ± std, capped at 1)",
            color=color,
        )
    ax.set_xticks(x, cv_results.index, rotation=15)
    lowest = float(
        (
            cv_results[["accuracy_mean", "f1_mean"]].to_numpy()
            - cv_results[["accuracy_std", "f1_std"]].to_numpy()
        ).min()
    )
    ax.set_ylim(max(0.0, lowest - 0.001), 1.0005)
    ax.set_ylabel("Score (axis does not start at 0)")
    ax.grid(axis="x", visible=False)
    ax.set_title(f"{N_SPLITS}-fold cross-validation on the training set", fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    paths.append(output_dir / "model_comparison.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    cm = result["test"]["confusion_matrix"]
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        xticklabels=["edible", "poisonous"],
        yticklabels=["edible", "poisonous"],
    )
    ax.set_title(f"Test set confusion matrix: {result['selected_model']}", fontweight="bold")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    fig.tight_layout()
    paths.append(output_dir / "confusion_matrix.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mushroom classification pipeline")
    parser.add_argument(
        "--data_path",
        "--data-path",
        dest="data_path",
        default=DEFAULT_DATA_PATH,
        help="path to mushrooms.csv",
    )
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--rules-depth", type=int, default=RULES_MAX_DEPTH)
    parser.add_argument(
        "--save_plots",
        "--save-plots",
        dest="save_plots",
        action="store_true",
        default=True,
        help="save figures (default)",
    )
    parser.add_argument(
        "--no-plots", dest="save_plots", action="store_false", help="skip figure generation"
    )
    args = parser.parse_args(argv)

    result = run(args.data_path, args.rules_depth)
    print(f"{N_SPLITS}-fold CV on the training set (mean ± std):")
    for name, row in result["_models"]["cv_results"].iterrows():
        print(
            f"  {name:<20} accuracy {row.accuracy_mean:.4f} ± {row.accuracy_std:.4f} | "
            f"F1 {row.f1_mean:.4f} ± {row.f1_std:.4f}"
        )
    test = result["test"]
    print(f"Selected by CV: {result['selected_model']}")
    print(
        f"Test set (used once): accuracy {test['accuracy']:.4f}, F1 {test['f1']:.4f}, "
        f"false negatives {test['confusion_matrix']['fn']} of {test['n_samples']}"
    )
    for path in write_reports(result, args.reports_dir):
        print(f"Wrote {path}")
    if args.save_plots:
        for path in save_visualizations(result, args.figures_dir):
            print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
