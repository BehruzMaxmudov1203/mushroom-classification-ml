import zipfile

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import OneHotEncoder

from src import train

ROOT = train.ROOT


def test_load_data_drops_constant_column(df):
    assert "veil-type" not in df.columns
    assert df.shape == (8124, 22)
    assert set(df["class"]) == {"e", "p"}


def test_split_is_stratified_and_disjoint(df, split):
    X_train, X_test, y_train, y_test = split
    assert len(X_train) == 6499 and len(X_test) == 1625
    assert set(X_train.index).isdisjoint(X_test.index)
    assert abs(y_train.mean() - y_test.mean()) < 1e-3
    assert set(np.unique(y_train)) == {0, 1}
    # 1 = poisonous
    assert y_test.sum() == (df.loc[X_test.index, "class"] == "p").sum()


def test_pipeline_one_hot_encodes_inside_the_model():
    pipe = train.make_pipeline(train.candidate_models()["Logistic Regression"])
    encoder = pipe.named_steps["onehot"]
    assert isinstance(encoder, OneHotEncoder)
    assert encoder.handle_unknown == "ignore"


def test_unknown_category_at_prediction_time():
    X = pd.DataFrame({"odor": ["a", "f", "n", "f"], "habitat": ["d", "g", "d", "u"]})
    y = np.array([0, 1, 0, 1])
    pipe = train.make_pipeline(train.candidate_models()["Decision Tree"]).fit(X, y)
    unseen = pd.DataFrame({"odor": ["z"], "habitat": ["d"]})
    assert pipe.predict(unseen).shape == (1,)


def test_only_the_final_evaluation_and_the_diagnostics_see_test_rows(monkeypatch, split):
    """Spy on run(): every training-side step receives training rows only."""
    test_rows = set(split[1].index)
    seen = []

    def spy(name):
        original = getattr(train, name)

        def wrapper(X, *args, **kwargs):
            seen.append((name, set(X.index)))
            return original(X, *args, **kwargs)

        monkeypatch.setattr(train, name, wrapper)

    for name in (
        "cross_validate_models",
        "single_feature_accuracy",
        "depth_curve",
        "encoding_comparison",
        "extract_rules",
        "_cv_accuracy",
    ):
        spy(name)
    evaluated = []
    original_evaluate = train.evaluate_on_test

    def evaluate(model, X, y):
        evaluated.append(set(X.index))
        return original_evaluate(model, X, y)

    monkeypatch.setattr(train, "evaluate_on_test", evaluate)
    tree = train.candidate_models()["Decision Tree"]
    monkeypatch.setattr(train, "candidate_models", lambda random_state=42: {"Decision Tree": tree})

    result = train.run()

    assert {name for name, _ in seen} >= {"cross_validate_models", "_cv_accuracy"}
    for name, rows in seen:
        assert rows and rows.isdisjoint(test_rows), name
    assert evaluated == [test_rows]
    assert result["test"]["n_samples"] == len(test_rows)


def _cv_table(rows):
    return pd.DataFrame.from_dict(rows, orient="index")


def test_select_model_prefers_higher_f1_then_accuracy_then_order():
    base = {"f1_mean": 0.99, "accuracy_mean": 0.99, "f1_std": 0.01}
    table = _cv_table({"A": base, "B": {**base, "f1_mean": 0.995}, "C": base})
    assert train.select_model(table) == "B"
    table = _cv_table({"A": base, "B": {**base, "accuracy_mean": 0.995}})
    assert train.select_model(table) == "B"
    table = _cv_table({"A": base, "B": {**base, "f1_std": 0.001}})
    assert train.select_model(table) == "B"
    table = _cv_table({"A": base, "B": dict(base)})
    assert train.select_model(table) == "A"


def test_evaluate_on_test_counts_errors():
    class Fixed:
        def predict(self, X):
            return np.array([0, 1, 1, 0])

    metrics = train.evaluate_on_test(Fixed(), None, np.array([0, 1, 0, 1]))
    assert metrics["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert metrics["accuracy"] == 0.5 and metrics["n_samples"] == 4


def test_cross_validation_reports_mean_and_std_per_model(split):
    X_train, _, y_train, _ = split
    table = train.cross_validate_models(
        X_train, y_train, models={"Decision Tree": train.candidate_models()["Decision Tree"]}
    )
    assert list(table.index) == ["Decision Tree"]
    assert {"accuracy_mean", "f1_std", "recall_mean"} <= set(table.columns)
    assert 0.99 < table.loc["Decision Tree", "accuracy_mean"] <= 1.0


def test_odor_is_the_most_informative_single_feature(split):
    X_train, _, y_train, _ = split
    single = train.single_feature_accuracy(X_train[["odor", "cap-shape", "habitat"]], y_train)
    assert single.iloc[0]["feature"] == "odor"
    assert single.iloc[0]["accuracy_mean"] > 0.98


def test_rules_are_human_readable(split):
    X_train, _, y_train, _ = split
    rules, model = train.extract_rules(X_train, y_train, max_depth=2)
    assert "odor_" in rules
    assert "class: poisonous" in rules and "class: edible" in rules
    assert model.named_steps["model"].get_depth() <= 2


def test_missing_target_column_is_reported(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("odor,habitat\na,d\n")
    with pytest.raises(ValueError, match="class"):
        train.load_data(path)


def test_split_diagnostics_on_a_toy_split():
    X_train = pd.DataFrame({"a": ["x", "x", "y"], "b": ["p", "q", "p"]})
    X_test = pd.DataFrame({"a": ["x"], "b": ["p"]})
    result = train.split_diagnostics(X_train, X_test, np.array([0, 0, 1]), np.array([0]))
    assert result["test_rows_with_exact_copy_in_train"] == 1
    assert result["train_rows_one_attribute_apart"] == {"min": 2, "median": 2.0, "max": 2}
    assert result["neighbours_with_the_other_class"] == 1
    assert result["majority_class_baseline_test_accuracy"] == 1.0


def _uci_member() -> bytes:
    """The committed CSV without its header row, as stored in the UCI archive."""
    body = (ROOT / "data" / "mushrooms.csv").read_bytes().split(b"\n", 1)[1]
    return body if body.endswith(b"\n") else body + b"\n"


def _uci_archive(tmp_path, member: bytes) -> str:
    path = tmp_path / "mushroom.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(train.UCI_DATA_MEMBER, member)
    return path.as_uri()


def test_committed_csv_matches_the_uci_archive(tmp_path):
    url = _uci_archive(tmp_path, _uci_member())
    out = train.download_data(tmp_path / "data" / "mushrooms.csv", url=url)
    committed = pd.read_csv(ROOT / "data" / "mushrooms.csv")
    pd.testing.assert_frame_equal(pd.read_csv(out), committed)
    assert list(committed.columns) == list(train.COLUMNS)


def test_download_rejects_a_changed_archive(tmp_path):
    extra_row = b"p,x,s,n,t,p,f,c,n,k,e,e,s,s,w,w,p,w,o,p,k,s,u\n"
    url = _uci_archive(tmp_path, _uci_member() + extra_row)
    with pytest.raises(ValueError, match="SHA-256"):
        train.download_data(tmp_path / "mushrooms.csv", url=url)
    assert not (tmp_path / "mushrooms.csv").exists()


def test_missing_default_file_is_rebuilt(tmp_path, monkeypatch):
    target = tmp_path / "data" / "mushrooms.csv"
    monkeypatch.setattr(train, "DEFAULT_DATA_PATH", target)
    monkeypatch.setattr(train, "UCI_ZIP_URL", _uci_archive(tmp_path, _uci_member()))
    df = train.load_data(target)
    assert target.exists()
    assert df.shape == (8124, 22)


def test_missing_custom_path_is_not_downloaded(tmp_path, monkeypatch):
    def no_download(*args, **kwargs):
        raise AssertionError("download attempted")

    monkeypatch.setattr(train, "urlopen", no_download)
    with pytest.raises(FileNotFoundError):
        train.load_data(tmp_path / "missing.csv")
