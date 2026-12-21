import json

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from task_1 import publish_summary, exact_groups, exact_overlap, hashes, identical_columns, load_raw, output, require

SEED = 42
SPLITS = ("train", "validation", "test")


WINDOW_FIELDS = {"Init_Win_bytes_forward", "Init_Win_bytes_backward"}
NONNEGATIVE_FIELDS = {
    "Flow Duration", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean", "Flow IAT Max",
    "Flow IAT Min", "Fwd IAT Min", "Fwd Header Length", "Bwd Header Length",
    "Fwd Header Length.1", "min_seg_size_forward",
}


def inputs(data, columns):
    features = {}
    for name in columns:
        col = data[name]
        finite = np.isfinite(col)
        if name in WINDOW_FIELDS or name in NONNEGATIVE_FIELDS:
            finite &= col.ge(0)
        features[name] = col.where(finite).astype(np.float32)
    return pd.DataFrame(features, index=data.index, copy=False)


def negative_value_audit(data, columns):
    records = []
    for name in columns:
        values = data[name]
        negatives = values[np.isfinite(values) & values.lt(0)]
        if negatives.empty:
            continue
        sentinel = int(negatives.eq(-1).sum()) if name in WINDOW_FIELDS else 0
        invalid = len(negatives) - sentinel if name in WINDOW_FIELDS | NONNEGATIVE_FIELDS else 0
        reason = ("TCP window sizes are nonnegative; -1 denotes unavailable window measurement."
                  if name in WINDOW_FIELDS else
                  "This feature is a duration, rate, interval or byte length and should be nonnegative."
                  if name in NONNEGATIVE_FIELDS else
                  "No invalid-negative rule is established for this feature; finite values are retained.")
        records.append(dict(feature=name, negative_rows=len(negatives), minimum=negatives.min(),
                            sentinel_rows=sentinel, invalid_rows=invalid,
                            retained_rows=len(negatives) - sentinel - invalid, reason=reason))
    return pd.DataFrame(records, columns=["feature", "negative_rows", "minimum", "sentinel_rows",
                                          "invalid_rows", "retained_rows", "reason"])


def labels_for(data):
    labels = data.Label.str.replace(
        r"^(Web Attack).*?(Brute Force|XSS|Sql Injection)$", r"\1 - \2", regex=True, case=False
    ).replace({"Web Attack - Sql Injection": "Web Attack - SQL Injection"})
    if labels.isna().any() or labels.eq("").any():
        raise SystemExit("Missing labels require review before training.")
    return labels


def split_indices(y, stratified=True):
    rows = np.arange(len(y))
    train, rest = train_test_split(rows, test_size=.3, random_state=SEED,
                                   stratify=y if stratified else None)
    val, test = train_test_split(rest, test_size=.5, random_state=SEED,
                                 stratify=y[rest] if stratified else None)
    return dict(zip(SPLITS, (train, val, test)))


def pipeline():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         VarianceThreshold(), StandardScaler())


def require_binary(y, context):
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError(f"{context} requires both binary classes (0 and 1).")


def split_data(split):
    folder = output(2)
    features = np.load(require(folder / f"{split}_X.npy"), mmap_mode="r")
    labels = np.load(require(folder / f"{split}_y.npy"), mmap_mode="r")
    if features.ndim != 2 or features.dtype != np.float32 or not features.shape[1] or labels.shape != (len(features),):
        raise ValueError(f"Invalid Task 2 arrays for {split}. Rerun Task 2.")
    require_binary(labels, f"Task 2 {split}")
    return features, labels


def write_summary(out):
    manifest = pd.read_csv(out / "split_manifest.csv").assign(section="split")
    labels = pd.read_csv(out / "split_label_distribution.csv").rename(
        columns={"proposed": "proposed_rows", "retained": "rows"}
    ).assign(section="attack_label")
    labels = labels.merge(manifest[["split", "rows"]].rename(columns={"rows": "partition_rows"}),
                          on="split", validate="many_to_one")
    labels["percentage_within_split"] = 100 * labels.rows / labels.partition_rows
    verification = pd.read_csv(out / "split_verification.csv").assign(section="split_verification")
    preprocessing = pd.read_csv(out / "preprocessing_summary.csv").melt(
        var_name="preprocessing_metric", value_name="preprocessing_value"
    ).assign(section="preprocessing")
    sensitivity = pd.read_csv(out / "destination_port_sensitivity.csv").assign(section="port_sensitivity")
    summary = pd.concat([manifest, labels, verification, preprocessing, sensitivity], ignore_index=True)
    publish_summary(2, summary.rename(columns={"rows": "sample_count"}))


def duplicate_policy(features, labels):
    groups = pd.Series(exact_groups(features), index=features.index)
    conflicting = labels.groupby(groups, sort=False).transform("nunique").gt(1)
    repeated = groups.duplicated() & ~conflicting
    return conflicting, repeated


def port_sensitivity(x, port_values, labels, train_ids, validation_ids):
    sample = train_ids
    if len(sample) > 150_000:
        sample, _ = train_test_split(sample, train_size=150_000, stratify=labels[sample],
                                     random_state=SEED)
    scores = []
    for include_port in (False, True):
        train = x.iloc[sample].copy()
        valid = x.iloc[validation_ids].copy()
        if include_port:
            train["Destination Port"] = port_values[sample]
            valid["Destination Port"] = port_values[validation_ids]
        transformer = pipeline().fit(train)
        estimator = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, random_state=SEED)
        with threadpool_limits(limits=4):
            estimator.fit(transformer.transform(train), labels[sample])
            probabilities = estimator.predict_proba(transformer.transform(valid))[:, 1]
        scores.append(dict(include_port=include_port, train_rows=len(sample), validation_rows=len(valid),
                           validation_pr_auc=average_precision_score(labels[validation_ids], probabilities),
                           model="balanced_logistic_C_1", seed=SEED))
    return pd.DataFrame(scores)


def main():
    require(output(1) / "audit_table.csv")
    data = load_raw()
    out = output(2)
    raw_rows = len(data)
    raw_columns = [name for name in data if name not in {"Label", "source_day"}]
    raw_hash = hashes(data[raw_columns])
    negative_value_audit(data, raw_columns).to_csv(out / "negative_value_strategy.csv", index=False)
    # Structural column equality is audited before row identity is defined.
    duplicate_columns = identical_columns(data[raw_columns])
    same_header = duplicate_columns.get("Fwd Header Length.1") == "Fwd Header Length"
    ignored = {"Destination Port", "Fwd Header Length.1", *duplicate_columns}
    columns = [name for name in raw_columns if name not in ignored]
    (out / "dropped_duplicate_columns.json").write_text(
        json.dumps(duplicate_columns, indent=2), encoding="utf-8"
    )
    port = data["Destination Port"].to_numpy(dtype=np.float32, copy=True)
    conflicts, repeated = duplicate_policy(data[columns], data.Label)
    first_keep = ~(conflicts | repeated)
    retained = data.loc[first_keep, [*columns, "Label", "source_day"]]
    labels = labels_for(retained)
    del data
    x = inputs(retained, columns)
    # Fixed repair and sanitization can create ties, so resolve the new groups before splitting.
    sanitized_conflicts, sanitized_repeats = duplicate_policy(x, labels)
    keep = ~(sanitized_conflicts | sanitized_repeats)
    source = retained.loc[keep, ["source_day", "Label"]].rename(columns={"Label": "raw_label"})
    source["raw_feature_hash"] = raw_hash[source.index]
    source["attack_label"] = labels[keep]
    port_values = port[source.index]
    del retained, port
    x = x.loc[keep].reset_index(drop=True)
    y = source.attack_label.ne("BENIGN").to_numpy(dtype=np.uint8)
    splits = split_indices(y)
    fitted = pipeline().fit(x.iloc[splits["train"]])
    names = fitted.get_feature_names_out().tolist()
    joblib.dump(fitted, out / "preprocessing_pipeline.joblib")
    (out / "feature_names.json").write_text(json.dumps(names, indent=2), encoding="utf-8")
    (out / "label_mapping.json").write_text(json.dumps({"BENIGN": 0, "ATTACK": 1}), encoding="utf-8")
    manifest, checks, frames, removed, label_counts, saved_ids = [], [], {}, {}, [], {}
    for split, proposed in splits.items():
        matrix = fitted.transform(x.iloc[proposed]).astype(np.float32, copy=False)
        frame = pd.DataFrame(matrix)
        keys = hashes(frame)
        independent = np.ones(len(proposed), dtype=bool)
        for earlier, (previous, previous_keys) in frames.items():
            left = np.arange(len(previous))
            right = np.arange(len(frame))
            pre, distinct, _ = exact_overlap(previous, left, right, previous_keys,
                                             right_frame=frame, right_keys=keys)
            independent &= ~pre
            checks.append(dict(left=earlier, right=split, candidate_rows=int(pre.sum()),
                               candidate_distinct_vectors=distinct))
        removed[split] = int((~independent).sum())
        ids = proposed[independent]
        saved_ids[split] = ids
        if np.unique(y[ids]).size != 2:
            raise SystemExit(f"Both binary classes are required in {split}.")
        retained = frame.iloc[np.flatnonzero(independent)].reset_index(drop=True)
        frames[split] = retained, keys[independent]
        np.save(out / f"{split}_X.npy", retained.to_numpy())
        np.save(out / f"{split}_y.npy", y[ids])
        source.iloc[ids].to_csv(out / f"{split}_metadata.csv", index_label="row_id")
        counts = pd.concat([source.iloc[proposed].attack_label.value_counts().rename("proposed"),
                            source.iloc[ids].attack_label.value_counts().rename("retained")], axis=1)
        counts = counts.reindex(sorted(labels.unique()), fill_value=0).fillna(0).astype(int)
        label_counts.append(counts.rename_axis("attack_label").reset_index().assign(split=split))
        manifest.append(dict(split=split, proposed_rows=len(proposed), rows=len(ids),
                             benign=int((y[ids] == 0).sum()), attack=int(y[ids].sum()),
                             removed_benign=int((y[proposed[~independent]] == 0).sum()),
                             removed_attack=int(y[proposed[~independent]].sum())))
    del frame, matrix
    for check in checks:
        left, left_keys = frames[check["left"]]
        right, right_keys = frames[check["right"]]
        matches, distinct, _ = exact_overlap(left, np.arange(len(left)), np.arange(len(right)),
                                              left_keys, right_frame=right, right_keys=right_keys)
        hash_overlap = np.intersect1d(left_keys, right_keys).size
        check.update(overlap=distinct, overlapping_right_rows=int(matches.sum()), hash_overlap=hash_overlap)
        if matches.any() or hash_overlap:
            raise RuntimeError("Exact processed feature overlap remains after filtering.")
    breakdown = pd.concat(label_counts, ignore_index=True)
    breakdown.to_csv(out / "split_label_distribution.csv", index=False)
    rare = breakdown[(breakdown.attack_label != "BENIGN") & (breakdown.retained < 10)]
    rare_text = ", ".join(f"{row.split} {row.attack_label} ({row.retained})"
                          for row in rare.itertuples()) or "none"
    pd.DataFrame(manifest).to_csv(out / "split_manifest.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "split_verification.csv", index=False)
    sensitivity = port_sensitivity(x, port_values, y, saved_ids["train"], saved_ids["validation"])
    sensitivity.to_csv(out / "destination_port_sensitivity.csv", index=False)
    pd.DataFrame([dict(raw_rows=raw_rows, after_projected_dedup=int(first_keep.sum()),
                       before_split_rows=len(source), conflicting_rows=int(conflicts.sum()),
                       exact_repeats_removed=int(repeated.sum()),
                       additional_sanitized_conflicts=int(sanitized_conflicts.sum()),
                       additional_sanitized_repeats=int(sanitized_repeats.sum()),
                       verified_duplicate_fwd_header=bool(same_header),
                       duplicate_columns_removed=len(set(duplicate_columns) | {"Fwd Header Length.1"}),
                       constant_features_removed=len(columns) - len(names),
                       validation_posttransform_removed=removed["validation"],
                       test_posttransform_removed=removed["test"])]).to_csv(
        out / "preprocessing_summary.csv", index=False)
    split_info = {row["split"]: {**row, "metadata": f"{row['split']}_metadata.csv"}
                  for row in manifest}
    np.savez_compressed(out / "split_row_ids.npz", **{
        split: source.index.to_numpy()[saved_ids[split]] for split in SPLITS
    })
    (out / "split_manifest.json").write_text(json.dumps({
        "seed": SEED, "proportions": [0.70, 0.15, 0.15], "stratified_by": "binary_label",
        "original_row_index": "zero-based index from canonical raw file concatenation",
        "row_id_archive": "split_row_ids.npz",
        "archive_order": "each split key stores original row IDs in processed-array order",
        "splits": split_info, "overlap_checks": checks
    }, indent=2), encoding="utf-8")
    (out / "conclusions.md").write_text(
        f"Column cleaning found {len(duplicate_columns)} exact repeat columns. The projected-row "
        f"conflict and repeat policies reduced {raw_rows:,} rows to {first_keep.sum():,}. "
        f"Fixed label and value repair followed by another identity check left {len(source):,} rows. "
        "Whole contradictory groups are excluded to avoid arbitrary labels. The first row of "
        "nonconflicting repeated groups is retained. The proposed split is binary-stratified at "
        "70/15/15 with seed 42. Post-transform matches are resolved in train, validation, test "
        "priority and removals are recorded. The final exact and hash overlaps are zero. "
        f"Sparse attack support: {rare_text}.\n\n"
        "### Answers to Task 2 questions\n\n"
        "1. Remove copies before splitting to keep multiple records of one vector from becoming "
        "apparently independent observations and inflating held-out performance.\n"
        "2. Compare rows in the feature space the model will use. Different raw port values "
        "can keep otherwise identical rows apart during deduplication. Dropping port later can "
        "therefore leave model-input duplicates across partitions. The matched validation "
        f"sensitivity check measured AP {sensitivity.iloc[0].validation_pr_auc:.6f} without "
        f"port and {sensitivity.iloc[1].validation_pr_auc:.6f} with port. The clean design "
        "excludes port to limit dependence on testbed-specific service assignments.\n"
        "3. Schema projection, fixed label/negative/Infinity rules and exact identity checks "
        "are deterministic data preparation. Imputation medians, training variance and scaling "
        "statistics are fitted on train. Held-out rows are transformed with that frozen fit. "
        "Using their distribution to estimate these values would leak information.\n",
        encoding="utf-8")
    write_summary(out)
    print("---------END----")


if __name__ == "__main__":
    main()
