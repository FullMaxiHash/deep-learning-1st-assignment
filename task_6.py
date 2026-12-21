import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from task_1 import publish_summary, exact_overlap, hashes, load_raw, output, require
from task_2 import SPLITS, inputs, labels_for, pipeline, split_data, split_indices
from task_3 import build, predict, train
from task_5 import THRESHOLD_RULE, metrics, select_threshold

MODEL = "tree_model"


def clean_row_ids(raw, normalized_labels, keys):
    selected = {}
    used = np.zeros(len(raw), dtype=bool)
    provenance = raw.loc[:, ["Label", "source_day"]]
    for split in SPLITS:
        metadata = pd.read_csv(require(output(2) / f"{split}_metadata.csv"),
                               dtype={"row_id": np.int64, "raw_feature_hash": np.uint64})
        if "raw_feature_hash" not in metadata:
            raise SystemExit("Task 2 metadata predates raw-row verification. Rerun Tasks 2 through 5.")
        ids = metadata.row_id.to_numpy()
        if ids.size == 0 or np.any((ids < 0) | (ids >= len(raw))) or len(np.unique(ids)) != len(ids) or used[ids].any():
            raise ValueError(f"Invalid or repeated raw row identifiers in {split}.")
        used[ids] = True
        original = provenance.iloc[ids]
        expected = normalized_labels.iloc[ids].to_numpy()
        _, target = split_data(split)
        if (not np.array_equal(keys[ids], metadata.raw_feature_hash)
                or not np.array_equal(original.Label, metadata.raw_label)
                or not np.array_equal(original.source_day, metadata.source_day)
                or not np.array_equal(expected, metadata.attack_label)
                or not np.array_equal(expected != "BENIGN", target)):
            raise ValueError(f"Raw dataset or metadata does not match saved Task 2 {split} rows.")
        selected[split] = ids
    return selected


def overlap_counts(name, features, train_ids, test_ids, keys, raw_labels):
    matches, distinct, labeled, conflicts = exact_overlap(
        features, train_ids, test_ids, keys, raw_labels, include_conflicts=True
    )
    return dict(pipeline=name, feature_space="original_numeric_features", test_rows=len(test_ids),
                test_rows_with_train_copy=int(matches.sum()), distinct_overlapping_vectors=distinct,
                test_rows_with_train_feature_and_label_copy=labeled, conflicting_label_overlap_rows=conflicts)


def write_summary(out):
    results = pd.read_csv(out / "leakage_comparison.csv")
    results = results.rename(columns={"pipeline": "pipeline_type", "test_rows_with_train_copy": "overlap_count"})
    first = ["pipeline_type", "model", "overlap_count", "pr_auc", "f1", "recall", "fpr"]
    results = results[first + [column for column in results if column not in first]].assign(record_type="comparison")
    changes = pd.read_csv(out / "naive_minus_clean.csv").rename(
        columns={"test_rows_with_train_copy": "overlap_count"}
    ).assign(record_type="naive_minus_clean", model=MODEL)
    interpretation = json.loads((out / "leakage_summary.json").read_text(encoding="utf-8"))["explanation"]
    notes = pd.DataFrame([dict(record_type="interpretation", model=MODEL, details=interpretation)])
    publish_summary(6, pd.concat([results, changes, notes], ignore_index=True))


def plot_leakage_delta(delta, destination):
    labels = {"pr_auc": "PR-AUC (AP)", "f1": "F1", "precision": "Precision",
              "recall": "Recall", "fpr": "False-positive rate", "roc_auc": "ROC-AUC"}
    values = delta[list(labels)].astype(float) * 100
    extent = float(np.abs(values).max())
    bound = max(extent * 1.45, .0001)
    fig, ax = plt.subplots(figsize=(9.0, 4.8), layout="constrained")
    colors = ["#236b8e" if value >= 0 else "#ac522c" for value in values]
    ax.barh(list(labels.values()), values, color=colors, height=.57)
    ax.axvline(0, color="#282e34", linewidth=1)
    ax.set_xlim(-bound, bound)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.22)
    ax.set_axisbelow(True)
    for i, value in enumerate(values):
        side = 1 if value >= 0 else -1
        ax.annotate(f"{value:+.5f}", (value, i), xytext=(side * 5, 0),
                    textcoords="offset points", ha="left" if side > 0 else "right", va="center")
    ax.set(title="Leakage experiment: Naive minus Clean",
           xlabel="Difference in percentage points (positive = higher in Naive)")
    fig.savefig(destination, dpi=260)
    plt.close(fig)


def main():
    comparison = pd.read_csv(require(output(5) / "final_comparison.csv"))
    clean = comparison.loc[comparison.model == MODEL].copy()
    summary = json.loads(require(output(3) / "model_summary.json").read_text(encoding="utf-8"))
    config = summary[MODEL]["config"]
    clean_model = joblib.load(require(output(3) / "tree_model.joblib"))
    expected_model = build(MODEL, config)
    if type(clean_model) is not type(expected_model) or clean_model.get_params() != expected_model.get_params():
        raise ValueError("The clean tree checkpoint and Task 3 configuration disagree.")
    out = output(6)
    raw = load_raw()
    normalized = labels_for(raw)
    y = normalized.ne("BENIGN").to_numpy(dtype=np.uint8)
    raw_features = raw.drop(columns=["Label", "source_day"])
    raw_labels = pd.factorize(raw.Label)[0]
    exact_keys = hashes(raw_features)
    ids = clean_row_ids(raw, normalized, exact_keys)
    print("Validated all saved clean split row IDs against the raw dataset.", flush=True)
    clean_overlap = overlap_counts("clean", raw_features, ids["train"], ids["test"],
                                   exact_keys, raw_labels)
    if clean.empty or not (clean[["tn", "fp", "fn", "tp"]].sum(axis=1) == len(ids["test"])).all():
        raise ValueError("Task 5 tree results do not match the clean test partition.")
    del raw
    # Deliberate leakage: keep every row and fit preprocessing globally before the split.
    # Match the clean model's final feature schema and apply the same fixed value rules.
    feature_names = json.loads(require(output(2) / "feature_names.json").read_text(encoding="utf-8"))
    clean_preprocessing = joblib.load(require(output(2) / "preprocessing_pipeline.joblib"))
    if (list(clean_preprocessing.get_feature_names_out()) != feature_names
            or clean_model.n_features_in_ != len(feature_names)):
        raise ValueError("The clean model and feature manifest disagree.")
    x = inputs(raw_features, feature_names)
    print(f"Fitting naive preprocessing on all {len(x):,} rows with {len(feature_names)} matched features.",
          flush=True)
    fitted = pipeline().fit(x)
    if list(fitted.get_feature_names_out()) != feature_names:
        raise ValueError("Naive preprocessing changed the clean model's feature schema.")
    splits = split_indices(y, stratified=False)
    tr, va, te = (splits[name] for name in ("train", "validation", "test"))
    naive_overlap = overlap_counts("naive", raw_features, tr, te, exact_keys, raw_labels)
    del raw_features
    train_x = fitted.transform(x.iloc[tr])
    print(f"Training the naive histogram booster on {len(tr):,} rows.", flush=True)
    model, seconds = train(MODEL, config, train_x, y[tr])
    del train_x
    validation_scores, _ = predict(model, fitted.transform(x.iloc[va]))
    threshold = select_threshold(y[va], validation_scores)
    test_scores, inference = predict(model, fitted.transform(x.iloc[te]))
    naive = pd.DataFrame([dict(model=MODEL, rule=THRESHOLD_RULE, operating_point="primary",
                               soc_reference="1000000 benign flows", threshold=threshold,
                               training_seconds=seconds, inference_seconds_per_10000=inference,
                               **metrics(y[te], test_scores, threshold))])
    clean["pipeline"] = "clean"
    naive["pipeline"] = "naive"
    overlap_metrics = ["test_rows_with_train_copy", "distinct_overlapping_vectors",
                       "test_rows_with_train_feature_and_label_copy", "conflicting_label_overlap_rows"]
    for name in overlap_metrics:
        clean[name] = clean_overlap[name]
        naive[name] = naive_overlap[name]
    table = pd.concat([clean, naive], ignore_index=True)
    table.to_csv(out / "leakage_comparison.csv", index=False)
    values = ["pr_auc", "f1", "precision", "recall", "fpr", "roc_auc", "training_seconds",
              "inference_seconds_per_10000", *overlap_metrics]
    delta = naive.set_index("rule")[values] - clean.set_index("rule")[values]
    delta.to_csv(out / "naive_minus_clean.csv")
    pd.DataFrame([clean_overlap, naive_overlap]).to_csv(out / "overlap_report.csv", index=False)
    figures = out / "leakage_figures"
    figures.mkdir(exist_ok=True)
    plot_leakage_delta(delta.iloc[0], figures / "leakage_comparison.png")
    largest = delta.iloc[0][values[:6]].abs().idxmax()
    difference = delta.iloc[0][largest]
    explanation = (
        "Both pipelines use the selected clean histogram boosting configuration. The naive "
        "pipeline keeps every raw row and fits preprocessing globally before a random row split. "
        "Both overlap measurements use the same original numeric columns and verify matches exactly. "
        "Both models use the same ordered features and fixed input-value rules. Each uses a threshold "
        "chosen on its own validation split. Equal raw observations can place essentially the same "
        "traffic in training and testing. Global preprocessing also exposes "
        "held-out distribution information. The measured changes combine these effects with "
        "changes in sample composition and cannot isolate individual causes."
    )
    (out / "leakage_summary.json").write_text(json.dumps(dict(
        model=MODEL, config=config, feature_names=feature_names,
        shared_feature_count=len(feature_names), clean_overlap=clean_overlap, naive_overlap=naive_overlap,
        explanation=explanation,
        metric_deltas=delta.to_dict(orient="index")
    ), indent=2), encoding="utf-8")
    (out / "conclusions.md").write_text(
        f"Matched feature schema: {len(feature_names)} columns. {explanation}\n\n{naive_overlap['test_rows_with_train_copy']:,} of {len(te):,} naive test "
        f"rows and {clean_overlap['test_rows_with_train_copy']:,} of {len(ids['test']):,} clean test "
        "rows matched an original training vector. "
        f"Naive minus clean test average precision was {delta.iloc[0].pr_auc:+.6f}.\n\n"
        "### Answers to Task 6 questions\n\n"
        f"1. Of the unitless prediction metrics, {largest} changed most ({difference:+.6f} "
        "naive minus clean). Duplicate retention and global preprocessing expose held-out information, "
        "and the protocols also produce different split membership. The combined experiment does "
        "not identify a causal contribution for each change or require an improvement.\n"
        "2. A reviewer should ask for preprocessing fit scope, row IDs or vector hashes, deduplication "
        "order and cross-split overlap counts. Independent later-capture testing can assess generalization. "
        "Use the clean results for the controlled comparison.\n",
        encoding="utf-8")
    write_summary(out)
    print("---------END----")

if __name__ == "__main__":
    main()
