import argparse
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (average_precision_score, confusion_matrix, roc_auc_score,
                             precision_recall_curve)

from task_1 import publish_summary, output, require
from task_2 import require_binary, split_data
from task_3 import predict
from task_4 import build, device_options, get_device, infer

THRESHOLD_RULE = "maximum_f1"


def validate_scores(y, scores):
    require_binary(y, "Evaluation")
    if scores.shape != y.shape or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Evaluation requires one finite probability in [0, 1] per target.")


def select_threshold(y, scores):

    validate_scores(y, scores)
    precision, recall, levels = precision_recall_curve(y, scores)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=p + r > 0)
    # Resolve tied F1 values with the highest (most conservative) threshold.
    return float(levels[np.flatnonzero(f1 == f1.max())[-1]])


def metrics(y, scores, threshold):
    validate_scores(y, scores)
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return dict(pr_auc=average_precision_score(y, scores), roc_auc=roc_auc_score(y, scores),
                accuracy=(tp + tn) / len(y),
                f1=2 * tp / max(1, 2 * tp + fp + fn), precision=tp / max(1, tp + fp),
                recall=tp / max(1, tp + fn), fpr=fp / (fp + tn),
                tn=tn, fp=fp, fn=fn, tp=tp, false_alarms_per_million=1_000_000 * fp / (fp + tn))


def write_summary(out):
    tables = [
        pd.read_csv(out / "final_comparison.csv").assign(record_type="test_metric"),
        pd.read_csv(out / "threshold_selection.csv").assign(record_type="validation_threshold"),
        pd.read_csv(out / "per_attack_recall.csv").assign(record_type="attack_recall"),
        pd.read_csv(out / "misclassified_flows.csv", usecols=[
            "row_id", "source_day", "raw_label", "attack_label", "target", "predicted", "score", "error"
        ]).assign(record_type="misclassified_flow"),
    ]
    publish_summary(5, pd.concat(tables, ignore_index=True))


def main():
    parser = argparse.ArgumentParser()
    device_options(parser)
    args = parser.parse_args()
    device = get_device(args)
    train_summary = json.loads(require(output(3) / "model_summary.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(require(output(4) / "best_mlp.pt"), map_location="cpu", weights_only=True)
    models = {
        name: joblib.load(require(output(3) / f"{name}.joblib"))
        for name in train_summary
    }
    mlp = build(checkpoint["features"], checkpoint["widths"], checkpoint["dropout"]).to(device)
    mlp.load_state_dict(checkpoint["state"])
    models["mlp"] = mlp
    val, vy = split_data("validation")
    test, ty = split_data("test")
    metadata = pd.read_csv(require(output(2) / "test_metadata.csv"))
    if (len(metadata) != len(ty) or metadata.row_id.duplicated().any()
            or not np.array_equal(metadata.attack_label.ne("BENIGN"), ty)):
        raise ValueError("Test metadata does not match Task 2 target rows.")
    features = json.loads(require(output(2) / "feature_names.json").read_text(encoding="utf-8"))
    preprocessor = joblib.load(require(output(2) / "preprocessing_pipeline.joblib"))
    scaler = preprocessor.named_steps["standardscaler"]
    if list(preprocessor.get_feature_names_out()) != features or scaler.n_features_in_ != test.shape[1]:
        raise ValueError("Saved Task 2 feature names and test features do not match the scaler.")
    if (checkpoint["features"] != test.shape[1] or val.shape[1] != test.shape[1]
            or any(model.n_features_in_ != test.shape[1] for name, model in models.items() if name != "mlp")):
        raise ValueError("Task 2 model features and the saved Tasks 3?4 checkpoints disagree.")
    out = output(5)
    figures = out / "evaluation_figures"
    figures.mkdir(exist_ok=True)
    selection, results, test_scores, validation_ap = [], [], {}, {}
    for name, model in models.items():
        if name == "mlp":
            vs, _ = infer(model, val, vy, args.batch_size, device)
            elapsed = checkpoint["stats"]["training_seconds"]
        else:
            vs, _ = predict(model, val)
            elapsed = train_summary[name]["training_seconds"]
        threshold = select_threshold(vy, vs)
        validation_ap[name] = average_precision_score(vy, vs)
        if name == "mlp":
            ts, inference = infer(model, test, ty, args.batch_size, device)
        else:
            ts, inference = predict(model, test)
        test_scores[name] = ts
        common = dict(model=name, rule=THRESHOLD_RULE, operating_point="primary", threshold=threshold,
                      soc_reference="1000000 benign flows")
        selection.append(dict(**common, **metrics(vy, vs, threshold)))
        results.append(dict(**common, training_seconds=elapsed, inference_seconds_per_10000=inference,
                            **metrics(ty, ts, threshold)))
    comparison = pd.DataFrame(results)
    comparison.to_csv(out / "final_comparison.csv", index=False)
    pd.DataFrame(selection).to_csv(out / "threshold_selection.csv", index=False)
    best = max(validation_ap, key=validation_ap.get)
    chosen = comparison.loc[comparison.model.eq(best)].iloc[0]
    scores = test_scores[best]
    predicted = scores >= chosen.threshold
    ax = sns.heatmap(confusion_matrix(ty, predicted, labels=[0, 1]), annot=True, fmt="d",
                     cmap="Blues", xticklabels=["BENIGN", "ATTACK"], yticklabels=["BENIGN", "ATTACK"])
    ax.set(xlabel="Predicted", ylabel="Actual", title=best)
    ax.figure.tight_layout()
    ax.figure.savefig(out / "confusion_matrix.png")
    plt.close(ax.figure)
    metadata = metadata.assign(target=ty, predicted=predicted.astype(int), score=scores)
    counts = (metadata[metadata.target == 1].groupby(["attack_label"], as_index=False)
              .predicted.agg(detected="sum", total="size"))
    all_attacks = pd.concat([
        pd.read_csv(require(output(2) / f"{split}_metadata.csv"), usecols=["attack_label"])
        .attack_label.drop_duplicates() for split in ("train", "validation", "test")
    ]).drop_duplicates()
    all_attacks = set(all_attacks) - {"BENIGN"}
    all_attacks.update(["Heartbleed", "Web Attack - SQL Injection", "Infiltration"])
    counts = counts.set_index("attack_label").reindex(sorted(all_attacks), fill_value=0).reset_index()
    rare_labels = {"Heartbleed", "Web Attack - SQL Injection", "Infiltration"}
    supported = counts.total.gt(0) & ~counts.attack_label.isin(rare_labels)
    counts["recall"] = counts.detected / counts.total.where(supported)
    counts["support_note"] = np.select([counts.total.eq(0), counts.total.lt(10)],
                                       ["no test examples", "sparse test support"], default="")
    counts.to_csv(out / "per_attack_recall.csv", index=False)
    errors = metadata[metadata.target != metadata.predicted].copy()
    errors["error"] = np.where(errors.target == 0, "FP", "FN")
    errors.groupby(["error", "source_day", "attack_label"]).size().rename("rows").to_csv(
        out / "error_breakdown.csv")
    top_fp = errors.loc[errors.error.eq("FP"), "source_day"].value_counts().head(3)
    top_fn = errors.loc[errors.error.eq("FN"), "attack_label"].value_counts().head(3)
    fp_summary = ", ".join(f"{day} ({count:,})" for day, count in top_fp.items()) or "none"
    fn_summary = ", ".join(f"{label} ({count:,})" for label, count in top_fn.items()) or "none"
    examples = pd.concat([errors[errors.error == "FP"].nlargest(15, "score"),
                          errors[errors.error == "FN"].nsmallest(15, "score")])
    pd.concat([examples.reset_index(drop=True), pd.DataFrame(test[examples.index], columns=features)],
              axis=1).to_csv(out / "misclassified_flows.csv", index=False)
    profiles, descriptions = [], []
    for kind, actual, wrong in (("FP", 0, True), ("FN", 1, False)):
        error_mask = (ty == actual) & (predicted == wrong)
        control_mask = (ty == actual) & (predicted != wrong)
        if not error_mask.any() or not control_mask.any():
            continue
        for index, feature in enumerate(features):
            values = test[:, index]
            error_values = values[error_mask]
            control_values = values[control_mask]
            error_median = float(np.median(error_values))
            control_median = float(np.median(control_values))
            profiles.append(dict(error=kind, feature=feature, error_rows=len(error_values),
                                 control_rows=len(control_values), error_median=error_median,
                                 correct_median=control_median,
                                 error_median_unscaled=error_median * scaler.scale_[index] + scaler.mean_[index],
                                 correct_median_unscaled=control_median * scaler.scale_[index] + scaler.mean_[index],
                                 median_difference=error_median - control_median))
        ranked = sorted((row for row in profiles if row["error"] == kind),
                        key=lambda row: abs(row["median_difference"]), reverse=True)
        details = ", ".join(f"{row['feature']} ({row['error_median_unscaled']:.4g} vs "
                            f"{row['correct_median_unscaled']:.4g})" for row in ranked[:3])
        descriptions.append(f"{kind} versus correctly classified flows of the same binary class "
                            f"had these largest standardized median differences, shown in feature units: {details}.")
    pd.DataFrame(profiles, columns=["error", "feature", "error_rows", "control_rows",
                                    "error_median", "correct_median", "error_median_unscaled",
                                    "correct_median_unscaled", "median_difference"]).to_csv(
        out / "error_feature_profiles.csv", index=False)
    ax = None
    for name, values in test_scores.items():
        precision, recall, _ = precision_recall_curve(ty, values)
        if ax is None:
            _, ax = plt.subplots()
        ax.plot(recall, precision, label=name)
    ax.set(xlabel="Recall", ylabel="Precision")
    ax.legend()
    ax.figure.savefig(figures / "precision_recall.png")
    plt.close(ax.figure)
    (out / "conclusions.md").write_text(
        f"Validation average precision selected {best}. Its maximum-F1 threshold yielded "
        f"{chosen.fp} false positives and {chosen.fn} false negatives. At the same FPR, "
        f"one million benign flows would yield {chosen.false_alarms_per_million:,.0f} alerts. "
        f"The days with the most false positives were {fp_summary}. "
        f"The attack labels with the most misses were {fn_summary}. "
        "These counts depend on the number of flows in each group. "
        + " ".join(descriptions) + " Feature medians include training-median imputed observations. "
        "These descriptive differences may reflect the mix of attack types. "
        f"The examples table includes {len(examples)} observed errors with transformed features. "
        "Heartbleed, SQL Injection and Infiltration are summarized as detected/total counts. "
        "Small counts provide limited evidence about future attack recall.\n\n"
        "### Answers to Task 5 questions\n\n"
        f"1. An always-benign model attains {1 - ty.mean():.2%} accuracy on this split while detecting "
        "zero attacks. AP summarizes how well scores place attacks ahead of benign flows across "
        "precision-recall operating points.\n"
        f"2. {best} has test FPR {chosen.fpr:.6f}, implying about "
        f"{chosen.false_alarms_per_million:,.0f} false alerts for one million benign flows. "
        "For a mixed traffic stream, multiply by its benign count.\n"
        f"3. The vendor's 99.9% claim needs independent splits, a stated threshold and alarm costs. "
        f"Here {best} achieved accuracy {chosen.accuracy:.4%} with AP {chosen.pr_auc:.6f}, "
        f"yet still missed {chosen.fn} attacks. Its fit time was {chosen.training_seconds:.2f} s "
        f"and its inference time was {chosen.inference_seconds_per_10000:.5f} s per 10,000 flows. "
        "That measured trade-off favors the validation-selected model for this benchmark.\n", encoding="utf-8")
    write_summary(out)
    print("---------END----")

if __name__ == "__main__":
    main()
