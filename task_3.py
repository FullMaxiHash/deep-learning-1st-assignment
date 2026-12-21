import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from task_1 import publish_summary, output, require
from task_2 import SEED, require_binary, split_data

CONFIGS = {
    "logistic_regression": [dict(C=.1), dict(C=1.), dict(C=10.)],
    "tree_model": [dict(max_leaf_nodes=15, max_iter=100),
                   dict(max_leaf_nodes=31, max_iter=100),
                   dict(max_leaf_nodes=31, max_iter=150)],
}


def build(name, config):
    if name == "logistic_regression":
        return LogisticRegression(class_weight="balanced", max_iter=500, random_state=SEED, **config)
    if name != "tree_model":
        raise ValueError(f"Unknown baseline model: {name}")
    return HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False,
                                          random_state=SEED, **config)


def train(name, config, x, y):
    require_binary(y, f"{name} training")
    model = build(name, config)
    with threadpool_limits(limits=4):
        start = perf_counter()
        model.fit(x, y)
        elapsed = perf_counter() - start
    return model, elapsed


def predict(model, x):
    if not len(x):
        raise ValueError("Inference requires at least one flow.")
    with threadpool_limits(limits=4):
        start = perf_counter()
        scores = model.predict_proba(x)[:, 1]
        elapsed = perf_counter() - start
    return scores, elapsed * 10_000 / len(x)


def write_summary(out):
    trials = pd.read_csv(out / "hyperparameter_search.csv").assign(stage="tuning")
    best = pd.read_csv(out / "baseline_metrics.csv").assign(stage="final_refit")
    saved = json.loads((out / "model_summary.json").read_text(encoding="utf-8"))
    best["config"] = best.model.map(lambda name: json.dumps(saved[name]["config"], sort_keys=True))
    summary = pd.concat([trials, best], ignore_index=True)
    summary = summary.rename(columns={"config": "hyperparameters"})
    summary["training_rows"] = summary["training_rows"].astype("Int64")
    publish_summary(3, summary[["model", "stage", "hyperparameters", "validation_pr_auc",
                               "training_seconds", "training_rows", "inference_seconds_per_10000"]])


def main():
    x, y = split_data("train")
    val, target = split_data("validation")
    require_binary(target, "Baseline validation")
    out = output(3)
    sample = np.arange(len(y))
    if len(y) > 200_000:
        sample, _ = train_test_split(sample, train_size=200_000, stratify=y, random_state=SEED)
    sx, sy = x[sample], y[sample]
    search, metrics, summary = [], [], {}
    metadata = pd.read_csv(require(output(2) / "validation_metadata.csv"), usecols=["row_id"])
    if len(metadata) != len(target) or metadata.row_id.duplicated().any():
        raise ValueError("Task 2 validation metadata is inconsistent with its target array.")
    metadata["target"] = target
    for name, configs in CONFIGS.items():
        best = -1
        for config in configs:
            model, seconds = train(name, config, sx, sy)
            scores, _ = predict(model, val)
            ap = average_precision_score(target, scores)
            print(f"{name} {config}: validation AP {ap:.6f}", flush=True)
            search.append(dict(model=name, config=json.dumps(config), training_rows=len(sample),
                               validation_pr_auc=ap, training_seconds=seconds))
            if ap > best:
                best, chosen = ap, config
        model, seconds = train(name, chosen, x, y)
        scores, inference = predict(model, val)
        joblib.dump(model, out / f"{name}.joblib")
        metadata[name] = scores
        summary[name] = dict(config=chosen, training_seconds=seconds, training_rows=len(y))
        metrics.append(dict(model=name, validation_pr_auc=average_precision_score(target, scores),
                            training_rows=len(y), training_seconds=seconds,
                            inference_seconds_per_10000=inference))
    pd.DataFrame(search).to_csv(out / "hyperparameter_search.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "baseline_metrics.csv", index=False)
    metadata.to_csv(out / "validation_predictions.csv", index=False)
    (out / "model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    best = max(metrics, key=lambda row: row["validation_pr_auc"])
    (out / "conclusions.md").write_text(
        "Class weights address binary class imbalance for both baselines. "
        f"Each configuration used the same {len(sample):,} training rows for tuning, "
        f"and each winning configuration was refit on all {len(y):,} training rows. "
        f"The strongest refitted baseline by validation average precision was "
        f"{best['model']} ({best['validation_pr_auc']:.6f}). "
        "The metrics table reports fit time and validation inference time per 10,000 flows.\n",
        encoding="utf-8")
    with (out / "conclusions.md").open("a", encoding="utf-8") as stream:
        stream.write(
            "\n### Answers to Task 3 questions\n\n"
            "1. Weighted logistic regression measures how far a linear boundary goes and provides "
            "a low-cost reference. Histogram boosting tests nonlinear splits and interactions without "
            "the MLP optimization loop. Both separate the added value of the MLP from the common data preparation.\n"
            "2. Boosted trees partition heterogeneous tabular features into useful ranges and can "
            "combine thresholds across features. Histogram binning limits search cost on millions of flows.\n"
        )
    write_summary(out)
    print("---------END----")


if __name__ == "__main__":
    main()
