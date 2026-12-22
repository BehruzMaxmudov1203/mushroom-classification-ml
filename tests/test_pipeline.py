"""Smoke and contract tests for the full pipeline and the committed reports."""

import json
import re

import pandas as pd
import pytest

from src import train

ROOT = train.ROOT
COMMITTED = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_cli_writes_reports_and_figures(pipeline_run):
    out, metrics = pipeline_run
    assert (out / "reports" / "decision_rules.txt").read_text().count("class:") >= 2
    for name in ("eda_distribution.png", "model_comparison.png", "confusion_matrix.png"):
        assert (out / "figures" / name).stat().st_size > 10_000
    assert metrics["selected_model"] in train.candidate_models()
    assert metrics["test"]["n_samples"] == 1625


def test_committed_metrics_are_reproducible(pipeline_run):
    _, fresh = pipeline_run
    assert fresh["selected_model"] == COMMITTED["selected_model"]
    assert fresh["test"]["confusion_matrix"] == COMMITTED["test"]["confusion_matrix"]
    for model, scores in COMMITTED["cv_results"].items():
        for key, value in scores.items():
            assert fresh["cv_results"][model][key] == pytest.approx(value, abs=1e-3), (model, key)
    odor = COMMITTED["interpretability"]["single_feature_cv_accuracy"]["odor"]["mean"]
    fresh_odor = fresh["interpretability"]["single_feature_cv_accuracy"]["odor"]["mean"]
    assert fresh_odor == pytest.approx(odor, abs=1e-3)
    assert fresh["split_diagnostics"] == COMMITTED["split_diagnostics"]


def _pm(scores: dict, metric: str = "accuracy") -> str:
    return f"{scores[f'{metric}_mean']:.4f} ± {scores[f'{metric}_std']:.4f}"


def test_readme_tables_match_the_metrics_file():
    data = COMMITTED["data"]
    assert f"on the training set ({data['n_train']:,} rows)" in README
    for model, scores in COMMITTED["cv_results"].items():
        row = f"| {model} | {_pm(scores)} | {_pm(scores, 'f1')} | {_pm(scores, 'recall')} |"
        assert row in README, row
    test, cm = COMMITTED["test"], COMMITTED["test"]["confusion_matrix"]
    assert (
        f"### Test set: {COMMITTED['selected_model']}, used once ({test['n_samples']:,} rows)"
        in README
    )
    row = (
        f"| {test['accuracy']:.4f} | {test['f1']:.4f} | {test['precision']:.4f} "
        f"| {test['recall']:.4f} | {cm['tn']} | {cm['fp']} | {cm['fn']} | {cm['tp']} |"
    )
    assert row in README, row
    interp = COMMITTED["interpretability"]
    for feature, s in list(interp["single_feature_cv_accuracy"].items())[:5]:
        assert f"| `{feature}` | {s['mean']:.4f} ± {s['std']:.4f} |" in README, feature
    for depth, s in interp["depth_curve_cv_accuracy"].items():
        assert f"| {depth} | {_pm(s)} |" in README, depth
    tree = interp["rules_tree"]
    assert (
        f"The tree has {tree['n_leaves']} leaves and a CV accuracy of "
        f"{tree['cv_accuracy_mean']:.4f} ± {tree['cv_accuracy_std']:.4f}" in README
    )


def test_readme_key_findings_match_the_metrics_file():
    interp, cv = COMMITTED["interpretability"], COMMITTED["cv_results"]
    odor = interp["single_feature_cv_accuracy"]["odor"]
    assert f"**{odor['mean']:.4f} ± {odor['std']:.4f}**" in README
    full = interp["all_features_decision_tree_cv_accuracy"]
    assert f"decision tree reaches {full['mean']:.4f} ± {full['std']:.4f}" in README
    means = [s["accuracy_mean"] for s in cv.values()]
    assert f"range from {min(means):.4f} to {max(means):.4f}" in README
    ordinal = interp["ordinal_encoding_cv_accuracy"]["Logistic Regression"]
    one_hot = cv["Logistic Regression"]
    assert f"reaches only {_pm(ordinal)} CV accuracy (one-hot: {_pm(one_hot)})" in README
    test = COMMITTED["test"]
    assert f"Selected by CV: **{COMMITTED['selected_model']}**" in README
    assert (
        f"({test['n_samples']:,} rows, used once) it has accuracy {test['accuracy']:.4f} "
        f"and {test['confusion_matrix']['fn']} false negatives" in README
    )


def test_readme_limitations_match_the_split_diagnostics():
    diag = COMMITTED["split_diagnostics"]
    # The README states these three facts in words.
    assert diag["test_rows_with_exact_copy_in_train"] == 0
    assert diag["test_rows_without_such_a_neighbour"] == 0
    assert diag["neighbours_with_the_other_class"] == 0
    near = diag["train_rows_one_attribute_apart"]
    assert f"at least {near['min']} (median {near['median']:g}) training rows" in README
    assert f"exactly one of the {diag['n_attributes']} attributes" in README
    baseline = diag["majority_class_baseline_test_accuracy"]
    assert f"scores {baseline:.4f} on the test set" in README


def test_readme_dataset_counts_match_the_data():
    raw = pd.read_csv(ROOT / "data" / "mushrooms.csv")
    edible, poisonous = (int((raw["class"] == c).sum()) for c in ("e", "p"))
    assert f"{len(raw):,} rows ({edible:,} edible, {poisonous:,} poisonous)" in README
    missing = int((raw["stalk-root"] == "?").sum())
    assert f"missing values in {missing:,} rows" in README


def test_readme_has_no_safety_claims():
    lowered = README.lower()
    for phrase in ("zero false negatives", "maximum safety", "core engine", "safety checklist"):
        assert phrase not in lowered
    assert "must not be used to decide whether a mushroom is edible" in lowered


def test_codebook_covers_every_code_in_the_data(df):
    raw = pd.read_csv(ROOT / "data" / "mushrooms.csv")
    codebook = (ROOT / "data" / "README.md").read_text(encoding="utf-8")
    for column in raw.columns.drop("class"):
        match = re.search(rf"^\| `{re.escape(column)}` \| (.+) \|$", codebook, re.MULTILINE)
        assert match, column
        codes = {pair.split(" = ")[0].strip() for pair in match.group(1).split(", ")}
        assert codes == set(raw[column].unique()), column
