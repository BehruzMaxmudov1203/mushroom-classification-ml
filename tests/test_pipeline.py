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


def test_readme_numbers_come_from_metrics_file():
    for model, scores in COMMITTED["cv_results"].items():
        row = f"| {model} | {scores['accuracy_mean']:.4f} ± {scores['accuracy_std']:.4f} |"
        assert row in README, row
    single = COMMITTED["interpretability"]["single_feature_cv_accuracy"]
    assert f"{single['odor']['mean']:.4f}" in README
    cm = COMMITTED["test"]["confusion_matrix"]
    assert f"{cm['fn']} false negatives" in README
    ordinal = COMMITTED["interpretability"]["ordinal_encoding_cv_accuracy"]["Logistic Regression"]
    assert f"{ordinal['accuracy_mean']:.4f} ± {ordinal['accuracy_std']:.4f}" in README
    depth = COMMITTED["interpretability"]["rules_tree"]
    assert f"{depth['cv_accuracy_mean']:.4f} ± {depth['cv_accuracy_std']:.4f}" in README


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
