import codecs
import os
import re
from tempfile import NamedTemporaryFile
from pathlib import Path
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
pd.options.mode.copy_on_write = True
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
EXPECTED_FILES = (
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
)
WINDOW_FIELDS = {"Init_Win_bytes_forward", "Init_Win_bytes_backward"}
NONNEGATIVE_FIELDS = {
    "Flow Duration": "Elapsed flow duration should be nonnegative in an ordered capture.",
    "Flow Bytes/s": "Bytes divided by a positive duration should be nonnegative.",
    "Flow Packets/s": "Packets divided by a positive duration should be nonnegative.",
    "Flow IAT Mean": "A mean of elapsed inter-arrival times should be nonnegative in an ordered capture.",
    "Flow IAT Max": "The maximum elapsed inter-arrival time should be nonnegative in an ordered capture.",
    "Flow IAT Min": "The minimum elapsed inter-arrival time should be nonnegative in an ordered capture.",
    "Fwd IAT Min": "The minimum forward elapsed inter-arrival time should be nonnegative in an ordered capture.",
    "Fwd Header Length": "An accumulated byte length cannot be negative.",
    "Bwd Header Length": "An accumulated byte length cannot be negative.",
    "Fwd Header Length.1": "A repeated forward byte-length field cannot be negative.",
    "min_seg_size_forward": "A segment's byte length cannot be negative.",
}

WEB_LABEL = re.compile(
    r"Web Attack\s*([-\u2013\u2014\ufffd]|\u00ef\u00bf\u00bd)?\s*(Brute Force|XSS|SQL Injection)", re.IGNORECASE
)
WEB_CLASSES = {name.casefold(): name for name in ("Brute Force", "XSS", "SQL Injection")}


def output(task):
    path = ROOT / "results" / "artifacts" / f"task_{task}"
    run = os.environ.get("DLP_RESULTS_RUN")
    if run:
        if not run.isalnum():
            raise SystemExit("DLP_RESULTS_RUN must be an alphanumeric run name.")
        path /= run
    path.mkdir(parents=True, exist_ok=True)
    return path


def publish_summary(task, frame):
    directory = ROOT / "results"
    directory.mkdir(parents=True, exist_ok=True)
    if frame.empty:
        raise ValueError(f"Task {task} produced an empty summary.")
    with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as temporary:
        path = Path(temporary.name)
    try:
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        path.replace(directory / f"task_{task}.csv")
    finally:
        path.unlink(missing_ok=True)


def require(path):
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run the prerequisite task or obtain the dataset.")
    return path


def detect_encoding(path):
    with path.open("rb") as stream:
        prefix = stream.read(3)
        stream.seek(0)
        encoding = "utf-8-sig" if prefix == codecs.BOM_UTF8 else "utf-8"
        decoder = codecs.getincrementaldecoder(encoding)(errors="strict")
        try:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                decoder.decode(chunk)
            decoder.decode(b"", final=True)
        except UnicodeDecodeError:
            # Escaped bytes remain visible in the audit even for mixed encodings.
            return encoding, "backslashreplace", "invalid UTF-8 byte sequences; escaped for review"
    return encoding, "strict", "valid UTF-8 with BOM" if encoding == "utf-8-sig" else "valid UTF-8"


def load_raw(*, audit_sources=None, numeric_dtype="float64"):
    folder = Path(os.environ.get("CIC_IDS2017_DIR", ROOT.parent / "DLP-CIC-IDS2017"))
    files = sorted(folder.rglob("*.csv"))
    by_day = {day: [p for p in files if p.name.startswith(day + "-")] for day in DAYS}
    expected = dict(zip(DAYS, (1, 1, 1, 2, 3)))
    counts = {day: len(paths) for day, paths in by_day.items()}
    if counts != expected or audit_sources is not None:
        found = {}
        for path in files:
            found.setdefault(path.name.casefold(), []).append(path)
        missing = [name for name in EXPECTED_FILES if name.casefold() not in found]
        repeated = [name for name in EXPECTED_FILES if len(found.get(name.casefold(), ())) > 1]
        if missing or repeated:
            raise SystemExit(f"Dataset folder: {folder}. Missing CSVs: {missing}. Duplicate CSV names: {repeated}.")
        if counts != expected:
            raise SystemExit(f"Expected eight MachineLearningCSV files in {folder}. Found {counts}.")
        expected_names = {name.casefold() for name in EXPECTED_FILES}
        by_day = {day: [p for p in paths if p.name.casefold() in expected_names]
                  for day, paths in by_day.items()}
    frames = []
    schema = None
    for day, paths in by_day.items():
        for path in paths:
            if audit_sources is None:
                encoding, errors, _ = detect_encoding(path)
                if errors != "strict":
                    raise SystemExit(f"Repair the encoding of {path.name} before modeling.")
            else:
                encoding, errors, status = detect_encoding(path)
                audit_sources[path.name] = dict(encoding=encoding, encoding_status=status,
                                                encoding_errors=errors, path=path)
            names = pd.read_csv(path, nrows=0, encoding=encoding, encoding_errors=errors).columns
            columns = [name.strip() for name in names]
            if schema is None:
                schema = columns
            if columns != schema or "Label" not in columns or len(set(columns)) != len(columns):
                raise SystemExit(f"Unexpected CSV schema in {path}")
            dtypes = {name: "category" if name.strip() == "Label" else numeric_dtype for name in names}
            if audit_sources is not None:
                label_column = next(name for name in names if name.strip() == "Label")
                del dtypes[label_column]
                converters = {label_column: str}
            else:
                converters = None
            for chunk in pd.read_csv(path, dtype=dtypes, chunksize=100_000, encoding=encoding,
                                     encoding_errors=errors, converters=converters,
                                     float_precision="round_trip"):
                chunk.columns = columns
                if audit_sources is not None:
                    chunk.rename(columns={"Label": "raw_label"}, inplace=True)
                    chunk["source_file"] = path.name
                else:
                    chunk["Label"] = chunk["Label"].str.strip()
                chunk["source_day"] = day
                frames.append(chunk)
    data = pd.concat(frames, ignore_index=True)
    data["source_day"] = data["source_day"].astype("category")
    if audit_sources is not None:
        data["source_file"] = data["source_file"].astype("category")
    return data


def identical_columns(features):
    candidates, duplicates = {}, {}
    for name, column in features.items():
        values = column.to_numpy(copy=True)
        values[values == 0] = 0
        values[np.isnan(values)] = np.nan
        key = (values.dtype.str, hash(values.tobytes()))
        for previous in candidates.get(key, ()):
            if column.equals(features[previous]):
                duplicates[name] = previous
                break
        else:
            candidates.setdefault(key, []).append(name)
    return duplicates


def hashes(frame):
    columns = {}
    for name, col in frame.items():
        values = col.to_numpy()
        if values.dtype.kind == "f":
            if np.any((values == 0) & np.signbit(values)):
                col = col.mask(col.eq(0), 0)
            if col.hasnans:
                col = col.mask(col.isna(), np.nan)
        columns[name] = col
    return pd.util.hash_pandas_object(pd.DataFrame(columns, copy=False), index=False).to_numpy()


def vector_batches(frame, indices):
    """Yield exact numeric row representations with canonical zero and missing values."""
    for start in range(0, len(indices), 8192):
        ids = indices[start:start + 8192]
        values = np.ascontiguousarray(frame.iloc[ids].to_numpy(copy=True))
        values[values == 0] = 0
        values[np.isnan(values)] = np.nan
        yield ids, values


def exact_groups(frame):
    """Hash singletons cheaply and resolve every repeated hash with exact comparisons."""
    keys = pd.Series(hashes(frame))
    groups, unique = pd.factorize(keys, sort=False)
    candidates = np.flatnonzero(keys.duplicated(keep=False).to_numpy())
    verified = {}
    next_group = len(unique)
    for ids, values in vector_batches(frame, candidates):
        for index, row in zip(ids, values):
            key = row.tobytes()
            group = verified.get(key)
            if group is None:
                group = next_group
                verified[key] = group
                next_group += 1
            groups[index] = group
    return groups


def exact_overlap(frame, left, right, keys=None, labels=None, right_frame=None, right_keys=None,
                  *, include_conflicts=False):
    """Return matches by right-hand row, distinct vectors and exact label matches."""
    if keys is None:
        keys = hashes(frame)
    if right_frame is None:
        right_frame = frame
        right_keys = keys
    elif right_keys is None:
        right_keys = hashes(right_frame)
    common = np.intersect1d(keys[left], right_keys[right])
    candidates = left[np.isin(keys[left], common)]
    right_candidates = np.flatnonzero(np.isin(right_keys[right], common))
    train = {}
    for ids, values in vector_batches(frame, candidates):
        for index, row in zip(ids, values):
            key = row.tobytes()
            if labels is None:
                train[key] = None
            else:
                train.setdefault(key, set()).add(labels[index])
    matches = np.zeros(len(right), dtype=bool)
    distinct = set()
    labeled = conflicts = 0
    for positions, (ids, values) in zip(
        (right_candidates[i:i + 8192] for i in range(0, len(right_candidates), 8192)),
        vector_batches(right_frame, right[right_candidates]),
    ):
        for position, index, row in zip(positions, ids, values):
            key = row.tobytes()
            if key in train:
                matches[position] = True
                distinct.add(key)
                if labels is not None:
                    same = labels[index] in train[key]
                    labeled += same
                    conflicts += len(train[key]) > int(same)
    result = matches, len(distinct), labeled
    return (*result, conflicts) if include_conflicts else result



def normalize_label(raw):
    label = raw.strip()
    match = WEB_LABEL.fullmatch(label)
    if match:
        return "Web Attack – " + WEB_CLASSES[match.group(2).casefold()], "known_web_label_normalized"
    if not label:
        return "<missing>", "missing"
    if not label.isascii() or re.search(r"\\(?:x|u)[0-9a-fA-F]", label) or label.startswith("Web Attack"):
        return f"<unresolved {ascii(label)}>", "unresolved"
    return label, "unchanged"


def audit_labels(data, sources, out):
    aliases = {value: normalize_label(value) for value in data.raw_label.unique()}
    data["normalized_label"] = data.raw_label.map({key: value[0] for key, value in aliases.items()}).astype("category")
    encoding = data.groupby(["source_file", "raw_label", "normalized_label"], observed=True).size()
    encoding = encoding.rename("rows").reset_index()
    encoding["escaped_label"] = encoding.raw_label.map(ascii)
    encoding["label_status"] = encoding.raw_label.map({key: value[1] for key, value in aliases.items()})
    for field in ("encoding", "encoding_status"):
        encoding[field] = encoding.source_file.map({key: value[field] for key, value in sources.items()})
    encoding.to_csv(out / "label_encoding.csv", index=False)
    daily = data.groupby(["source_day", "raw_label", "normalized_label"], observed=True).size()
    daily = daily.rename("flow_count").reset_index()
    daily["source_day"] = pd.Categorical(daily.source_day, categories=DAYS, ordered=True)
    daily["percentage_within_day"] = (
        100 * daily.flow_count / daily.groupby("source_day", observed=True).flow_count.transform("sum")
    )
    daily.sort_values(["source_day", "normalized_label", "raw_label"]).to_csv(
        out / "label_distribution_by_day.csv", index=False
    )
    display = daily.groupby(["source_day", "normalized_label"], observed=True).flow_count.sum()
    display.rename("rows").rename_axis(["source_day", "Label"]).reset_index().to_csv(
        out / "label_distribution.csv", index=False
    )
    totals = daily.groupby("normalized_label", observed=True).flow_count.sum()
    totals.drop("BENIGN", errors="ignore").sort_values(ascending=False).rename_axis("Label").to_csv(
        out / "attack_distribution.csv", header=["rows"]
    )
    return encoding, daily, totals


def audit_source_identity(features, sources):
    """Use float32 to find candidates and stream original precision to resolve equality."""
    narrow_groups = exact_groups(features)
    narrowed = pd.Series(narrow_groups)
    candidates = np.flatnonzero(narrowed.duplicated(keep=False).to_numpy())
    groups = narrow_groups.copy()
    verified = {}
    next_group = int(groups.max()) + 1
    duplicate_columns = identical_columns(features)
    column_groups = {}
    for name in features:
        column_groups.setdefault(duplicate_columns.get(name, name), []).append(name)
    pairs = {pair for names in column_groups.values() for pair in combinations(names, 2)}
    constants = {name: None for name in features if features[name].nunique(dropna=True) <= 1}
    offset = 0
    for source in sources.values():
        chunks = pd.read_csv(
            source["path"], usecols=lambda name: name.strip() != "Label", dtype=np.float64,
            chunksize=100_000, encoding=source["encoding"], encoding_errors=source["encoding_errors"],
            float_precision="round_trip",
        )
        for chunk in chunks:
            chunk.columns = chunk.columns.str.strip()
            end = offset + len(chunk)
            lo, hi = np.searchsorted(candidates, [offset, end])
            selected = candidates[lo:hi]
            for local_ids, values in vector_batches(chunk, selected - offset):
                for index, row in zip(local_ids + offset, values):
                    key = row.tobytes()
                    group = verified.get(key)
                    if group is None:
                        group = next_group
                        verified[key] = group
                        next_group += 1
                    groups[index] = group
            pairs = {(left, right) for left, right in pairs if chunk[left].equals(chunk[right])}
            for name, first in list(constants.items()):
                observed = chunk[name].dropna().unique()
                if len(observed) > 1 or (len(observed) and first is not None and observed[0] != first):
                    del constants[name]
                elif len(observed):
                    constants[name] = observed[0]
            offset = end
    if offset != len(features):
        raise RuntimeError("The precision-check pass does not match the float32 audit row count.")
    exact_columns = {}
    for left in features:
        for right in features:
            if (left, right) in pairs:
                exact_columns.setdefault(right, left)
    extra_matches = int(pd.Series(narrow_groups).duplicated().sum() - pd.Series(groups).duplicated().sum())
    return groups, exact_columns, constants.keys(), extra_matches


def audit_duplicates(data, features, out, groups=None):
    rows = data[["source_day", "raw_label", "normalized_label"]].copy()
    rows["feature_group"] = exact_groups(features) if groups is None else groups
    pairs = rows.groupby(["feature_group", "raw_label"], sort=False, observed=True)
    vectors = rows.groupby("feature_group", sort=False)
    rows["exact_excess_rows"] = rows.duplicated(["feature_group", "raw_label"])
    rows["exact_duplicate_group_rows"] = pairs.raw_label.transform("size").gt(1)
    rows["duplicate_vector_excess_rows"] = rows.duplicated("feature_group")
    rows["duplicate_vector_group_rows"] = vectors.feature_group.transform("size").gt(1)
    rows["conflicting_rows"] = vectors.raw_label.transform("nunique").gt(1)
    rows["normalized_conflicting_rows"] = vectors.normalized_label.transform("nunique").gt(1)
    flags = ["exact_excess_rows", "exact_duplicate_group_rows", "duplicate_vector_excess_rows",
             "duplicate_vector_group_rows", "conflicting_rows", "normalized_conflicting_rows"]
    summary = rows[flags].sum().to_dict()
    summary["conflicting_vectors"] = rows.loc[rows.conflicting_rows, "feature_group"].nunique()
    summary["normalized_conflicting_vectors"] = rows.loc[
        rows.normalized_conflicting_rows, "feature_group"
    ].nunique()
    pd.DataFrame([summary]).to_csv(out / "duplicate_report.csv", index=False)
    day_counts = None
    for field, filename in (("source_day", "duplicate_distribution_by_day.csv"),
                            ("normalized_label", "duplicate_analysis.csv")):
        grouped = rows.groupby(field, observed=True)
        counts = grouped[flags].sum()
        counts.insert(0, "flow_count", grouped.size())
        if field == "source_day":
            counts = counts.reindex(DAYS, fill_value=0)
            day_counts = counts
        counts.to_csv(out / filename)
    conflict_rows = rows.loc[rows.conflicting_rows].copy()
    conflict_rows["source_row_id"] = conflict_rows.index
    groups = conflict_rows.groupby("feature_group", sort=False)
    conflict_rows["group_rows"] = groups.source_row_id.transform("size")
    conflict_rows["distinct_raw_labels"] = groups.raw_label.transform("nunique")
    conflict_rows["distinct_normalized_labels"] = groups.normalized_label.transform("nunique")
    conflict_rows[["feature_group", "source_row_id", "source_day", "raw_label", "normalized_label",
                   "group_rows", "distinct_raw_labels", "distinct_normalized_labels"]].sort_values(
        ["feature_group", "source_row_id"]
    ).to_csv(out / "conflicting_labels.csv", index=False)
    return summary, day_counts


def audit_quality(features, out, *, duplicates=None, constants=None):
    if duplicates is None:
        duplicates = identical_columns(features)
    quality, negative_table = [], []
    for name, column in features.items():
        values = column.to_numpy()
        missing = int(column.isna().sum())
        negative = column[np.isfinite(values) & (values < 0)]
        count = len(negative)
        unique = int(column.nunique(dropna=True))
        sentinel = int(negative.eq(-1).sum()) if name in WINDOW_FIELDS else 0
        known = name in WINDOW_FIELDS or name in NONNEGATIVE_FIELDS
        if not count:
            interpretation, treatment = "No finite negatives observed.", "No negative-value action."
        elif name in WINDOW_FIELDS:
            interpretation = ("The repeated -1 is treated as an unavailable TCP window sentinel "
                              "for this export. Other negatives are potentially invalid window sizes.")
            treatment = "Map the sentinel to missing and review any other negative window values."
        elif known:
            interpretation = NONNEGATIVE_FIELDS[name]
            treatment = ("Review potentially anomalous measurements. Negative timing values can reflect packet "
                         "ordering. The audit retains the recorded values.")
        else:
            interpretation = "The meaning of the observed negatives is unresolved."
            treatment = "Retain until feature semantics justify any change."
        negative_table.append(dict(
            feature=name, negative_count=count, negative_percentage=100 * count / len(features),
            most_frequent_negative_values=", ".join(f"{value:g} ({number:,})"
                                                     for value, number in negative.value_counts().head(5).items()),
            sentinel_count=sentinel, potentially_invalid_count=count - sentinel if known else 0,
            unresolved_count=0 if known else count, interpretation=interpretation,
            recommended_treatment_task_2=treatment
        ))
        quality.append(dict(
            feature=name, data_type=str(column.dtype), missing_count=missing,
            missing_percentage=100 * missing / len(features),
            positive_infinity_count=int(np.isposinf(values).sum()),
            negative_infinity_count=int(np.isneginf(values).sum()),
            negative_count=count, unique_value_count=unique,
            constant=(unique <= 1 if constants is None else name in constants),
            identical_column=name in duplicates, identical_to=duplicates.get(name, "")
        ))
    report = pd.DataFrame(quality)
    negatives = pd.DataFrame(negative_table)
    report.to_csv(out / "data_quality_report.csv", index=False)
    negatives.to_csv(out / "negative_values_analysis.csv", index=False)
    legacy = report[["feature", "missing_count", "negative_count", "constant", "identical_to"]].rename(
        columns={"missing_count": "nan", "negative_count": "negative"}
    )
    legacy.insert(2, "infinity", report.positive_infinity_count + report.negative_infinity_count)
    legacy.to_csv(out / "audit_table.csv", index=False)
    return report, negatives


def quality_by_day_label(data, features, out):
    """Count each issue per numeric feature and observed (day, raw label) group."""
    categories = data[["source_day", "raw_label", "normalized_label"]]
    codes = categories.groupby(
        ["source_day", "raw_label", "normalized_label"], observed=True, sort=False
    ).ngroup().to_numpy()
    group_counts = np.bincount(codes)
    group_labels = categories.loc[~pd.Series(codes).duplicated().to_numpy()].reset_index(drop=True)
    if not np.array_equal(codes[~pd.Series(codes).duplicated().to_numpy()], np.arange(len(group_counts))):
        raise RuntimeError("Data-quality group alignment failed.")
    groups = group_labels.assign(flow_rows=group_counts)
    metric_names = ("nan", "positive_infinity", "negative_infinity", "finite_negative",
                    "window_sentinel", "potentially_anomalous_negative", "unclassified_negative")
    frames = []
    zeros = np.zeros(len(group_counts), dtype=np.int64)
    for name, column in features.items():
        values = column.to_numpy()
        negative = np.isfinite(values) & (values < 0)
        def count(mask):
            return np.bincount(codes[mask], minlength=len(group_counts))

        negatives = count(negative)
        sentinel = count(values == -1) if name in WINDOW_FIELDS else zeros
        anomalous = negatives - sentinel if name in NONNEGATIVE_FIELDS or name in WINDOW_FIELDS else zeros
        frame = groups.assign(feature=name)
        counts = (count(np.isnan(values)), count(np.isposinf(values)), count(np.isneginf(values)),
                  negatives, sentinel, anomalous, negatives - sentinel - anomalous)
        for metric, values in zip(metric_names, counts):
            frame[f"{metric}_count"] = values
            frame[f"{metric}_pct"] = 100 * values / group_counts
        frames.append(frame)
    detailed = pd.concat(frames, ignore_index=True)
    detailed.to_csv(out / "data_quality_by_day_label_feature.csv", index=False)

    # Heatmap denominator is all numerical cells of the day/label group.
    plotted = metric_names[:4]
    cols = [f"{metric}_count" for metric in plotted]
    summary = detailed.groupby(
        ["source_day", "raw_label", "normalized_label"], observed=True, sort=False
    )[cols].sum().reset_index()
    summary["numeric_cells"] = group_counts * len(features.columns)
    for metric in plotted:
        summary[f"{metric}_pct"] = 100 * summary[f"{metric}_count"] / summary.numeric_cells
    summary.to_csv(out / "data_quality_by_day_label.csv", index=False)
    plot_quality_breakdown(summary, plotted, out / "figures" / "data_quality_by_day_label.png")
    return detailed


def plot_quality_breakdown(summary, metrics, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = summary[[f"{name}_count" for name in metrics]].to_numpy()
    percentages = summary[[f"{name}_pct" for name in metrics]].to_numpy()
    # Apply the logarithmic mapping to colour only. Annotations are untransformed percentages.
    colors = np.log10(1 + percentages * 1000)
    vmax = max(float(colors.max()), 1.0)
    fig, ax = plt.subplots(figsize=(9, max(5.5, len(summary) * .30)), layout="constrained")
    image = ax.imshow(colors, cmap="YlGnBu", vmin=0, vmax=vmax, aspect="auto")
    for row, col in np.ndindex(counts.shape):
        value = percentages[row, col]
        label = "0" if not counts[row, col] else f"{value:.3g}%"
        ax.text(col, row, label, ha="center", va="center", fontsize=8,
                color="white" if colors[row, col] > .63 * vmax else "#182532")
    ax.set_xticks(range(len(metrics)), ["NaN", "+Infinity", "-Infinity", "Finite negative"])
    ax.set_yticks(range(len(summary)),
                  [f"{r.source_day} / {r.normalized_label}" for r in summary.itertuples()])
    ax.set(title="Numerical data quality by capture day and attack label",
           xlabel="Share of numeric cells in the day/label group")
    ax.tick_params(length=0)
    bar = fig.colorbar(image, ax=ax, pad=.02)
    ticks = [p for p in (0, .001, .01, .1, 1, 10) if np.log10(1 + p * 1000) <= vmax]
    bar.set_ticks([np.log10(1 + p * 1000) for p in ticks], labels=[f"{p:g}%" for p in ticks])
    bar.set_label("Affected cells (log-mapped colour)")
    fig.savefig(path, dpi=260)
    plt.close(fig)


def audit_figures(out, daily, totals, quality, duplicates):
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    attacks = totals.drop("BENIGN", errors="ignore").sort_values()
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    if len(attacks):
        attacks.plot.barh(logx=True, ax=ax, color="#24758b")
    else:
        ax.text(.5, .5, "No attack flows observed", transform=ax.transAxes, ha="center")
    ax.set(title="CIC-IDS2017 overall attack distribution", xlabel="Flow count (log scale)", ylabel="")
    for target in (figures / "attack_distribution.png", out / "attack_distribution.png"):
        fig.savefig(target, dpi=300)
    plt.close(fig)

    days = daily.pivot_table(index="normalized_label", columns="source_day", values="flow_count",
                             aggfunc="sum", observed=True, fill_value=0).reindex(
        index=sorted(totals.index, key=lambda label: (label != "BENIGN", label)),
        columns=DAYS, fill_value=0,
    )
    fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
    display = np.log10(days.to_numpy() + 1)
    heatmap = ax.imshow(display, cmap="Blues", aspect="auto")
    for row in range(len(days)):
        for col in range(len(DAYS)):
            ax.text(col, row, f"{int(days.iloc[row, col]):,}", ha="center", va="center", fontsize=8,
                    color="white" if display[row, col] > display.max() * .62 else "#17293a")
    ax.set_xticks(range(len(DAYS)), DAYS)
    ax.set_yticks(range(len(days)), days.index)
    ax.set(title="CIC-IDS2017 flow labels by capture day", xlabel="Source day", ylabel="Traffic label")
    fig.colorbar(heatmap, ax=ax, label="log₁₀(flow count + 1)")
    fig.savefig(figures / "label_distribution_by_day.png", dpi=300)
    plt.close(fig)

    columns = ["missing_count", "positive_infinity_count", "negative_infinity_count", "negative_count"]
    affected = quality.set_index("feature")[columns]
    affected = affected[affected.gt(0).any(axis=1)]
    fig, ax = plt.subplots(figsize=(11, max(4, len(affected) * .37)), layout="constrained")
    if len(affected):
        affected.set_axis(["Missing", "+Infinity", "−Infinity", "Finite negative"], axis=1).plot.barh(
            ax=ax, color=["#336caa", "#d47d32", "#b85245", "#497a57"]
        )
        ax.set_xscale("symlog", linthresh=1)
        ax.legend(loc="lower right")
    else:
        ax.text(.5, .5, "No missing, infinite or finite negative cells", transform=ax.transAxes, ha="center")
    ax.set(title="CIC-IDS2017 numerical quality issues", xlabel="Affected cells (symmetric log scale)", ylabel="")
    fig.savefig(figures / "data_quality.png", dpi=300)
    plt.close(fig)

    columns = ["exact_excess_rows", "duplicate_vector_group_rows", "conflicting_rows"]
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    duplicates[columns].set_axis(["Exact excess rows", "Rows in repeated vectors", "Rows in conflicts"],
                                  axis=1).plot.bar(ax=ax, rot=0, color=["#24758b", "#77a5b3", "#bd634a"])
    ax.set(title="CIC-IDS2017 duplicates by capture day", xlabel="Source day", ylabel="Flow rows")
    ax.legend()
    fig.savefig(figures / "duplicate_distribution.png", dpi=300)
    plt.close(fig)


def write_conclusions(out, summary, sources, encoding, daily, totals, dup, quality, negatives):
    days = daily.groupby("source_day", observed=True).flow_count.sum().reindex(DAYS)
    monday = daily.loc[daily.source_day.eq("Monday"), "normalized_label"].unique()
    monday_note = ("Monday contains benign traffic only, consistent with the capture schedule."
                   if list(monday) == ["BENIGN"] else "Monday's observed labels appear in the day table.")
    benign = int(totals.get("BENIGN", 0))
    affected = negatives.loc[negatives.negative_count.gt(0)]
    sentinel = int(affected.sentinel_count.sum())
    invalid = int(affected.potentially_invalid_count.sum())
    unresolved = int(affected.unresolved_count.sum())
    constants = ", ".join(quality.loc[quality.constant, "feature"])
    identical = ", ".join(f"{row.feature} = {row.identical_to}"
                          for row in quality.loc[quality.identical_column].itertuples())
    modes = encoding.groupby("label_status").rows.sum()
    status = ", ".join(f"{value} ({sum(x['encoding_status'] == value for x in sources.values())})"
                       for value in sorted({x["encoding_status"] for x in sources.values()}))
    paragraphs = {
        "Dataset Overview": f"The audit processed {len(sources)} CIC-IDS2017 CSVs across five capture days. "
                            "Source file and day are retained as provenance.",
        "Dataset Size and Features": f"The dataset contains {summary['rows']:,} flows and "
            f"{summary['features']} numerical features stored as float32. Source values are streamed "
            "at round-trip precision to verify row candidates, constant columns and identical columns. "
            f"Treating float32 candidates as exact would add {summary['float32_extra_vector_matches']:,} "
            "false excess vector matches. Per-column unique-value counts describe the float32 representation.",
        "Class Distribution": f"BENIGN accounts for {benign:,} flows ({100 * benign / summary['rows']:.2f}%). "
            f"The remaining labels account for {summary['rows'] - benign:,} flows. "
            "The imbalance motivates class-aware evaluation and per-attack reporting.",
        "Daily Traffic Distribution": ", ".join(f"{day} {count:,}" for day, count in days.items()) + ". "
            + monday_note + " Day-specific class coverage can make capture conditions a model shortcut.",
        "Duplicate Records": f"There are {dup['exact_excess_rows']:,} excess exact records and "
            f"{dup['exact_duplicate_group_rows']:,} total rows in exact-record duplicate groups. "
            f"Features alone give {dup['duplicate_vector_excess_rows']:,} excess rows and "
            f"{dup['duplicate_vector_group_rows']:,} members of repeated vector groups. "
            "Exact records use the raw label and numeric features. Source day and file are excluded from identity. "
            "Excess excludes the first occurrence in fixed file order. Group membership includes it. "
            "Day and label summaries follow that ordering. Cross-split copies can inflate evaluation scores.",
        "Conflicting Labels": f"{dup['conflicting_vectors']:,} exact vectors carry multiple raw labels, "
            f"affecting {dup['conflicting_rows']:,} records. Display normalization leaves "
            f"{dup['normalized_conflicting_vectors']:,} groups and {dup['normalized_conflicting_rows']:,} "
            "affected records. Review groups and document conflict handling before splitting.",
        "Missing Values": f"There are {summary['nan']:,} missing numerical cells and "
            f"{summary['missing_labels']:,} blank labels. Fit numerical imputation using training data only.",
        "Infinite Values": f"There are {summary['positive_infinity']:,} positive and "
            f"{summary['negative_infinity']:,} negative infinite cells. Convert these to missing explicitly "
            "during preprocessing. Infinity and missing cells are counted separately.",
        "Negative Values": f"There are {summary['negatives']:,} finite negative cells across {len(affected)} "
            f"features. Of these, {sentinel:,} are treated as unavailable TCP window sentinels, "
            f"{invalid:,} are potentially invalid measurements and {unresolved:,} are unresolved. "
            "The sentinel interpretation is a policy for this export. The audit preserves observed values.",
        "Constant Features": f"{summary['constants']} features have at most one distinct nonmissing value "
            f"({constants or 'none'}). Check training variance before removing the features.",
        "Identical Columns": f"{summary['identical_columns']} columns repeat an earlier column "
            f"({identical or 'none'}). Exact verification includes missing positions. Redundancy can "
            "overweight repeated measurements.",
        "Label Encoding Issues": f"File-level decoding checks found {status}. "
            f"Normalization covers {modes.get('known_web_label_normalized', 0):,} Web Attack flows and "
            f"flags {modes.get('unresolved', 0):,} unresolved flows. Raw labels are preserved in the "
            "encoding and daily reports, with a distinct display name for each known web attack.",
        "Data quality by day and attack label": "The feature-level table reports counts and percentages "
            "per observed day and original label. The heatmap aggregates across numerical cells "
            "within each group. Finite negatives include window sentinels and are observations, "
            "not a count of invalid data. The negative-value table records the domain rules.",
        "Data Quality Implications": "Duplicate vectors can leak across random row splits. Conflicting "
            "labels obscure feature-target relationships. Rare classes and daily composition limit aggregate scores.",
        "Recommendations for Task 2": "Preserve provenance and raw labels. Review repeated and contradictory "
            "vectors before splitting, verify transformed overlap afterwards, and fit imputation, variance "
            "filtering and scaling on training data only.",
        "Official Task 1 Questions and Answers": (
            f"**1. Most dangerous audit problem.** Exact feature-vector repetition is the most direct "
            f"threat to independence. We counted {dup['duplicate_vector_excess_rows']:,} excess feature "
            "vectors before cleaning. A random split can place these vectors in both training and test, "
            "allowing memorization to appear as generalization.\n\n"
            f"**2. Why the benign-only day is useful.** Monday is the benchmark's benign capture "
            f"session and contains {days['Monday']:,} flows. A benign reference helps characterize normal "
            "traffic and study false positives. It cannot measure recall, and it represents one capture "
            "day rather than every benign deployment condition."
        ),
    }
    text = "# CIC-IDS2017 data audit\n\n" + "\n\n".join(
        f"## {name}\n\n{paragraph}" for name, paragraph in paragraphs.items()
    ) + "\n"
    (out / "conclusions.md").write_text(text, encoding="utf-8")


def write_summary(out):
    audit = pd.read_csv(out / "audit_summary.csv").iloc[0]
    duplicates = pd.read_csv(out / "duplicate_report.csv").iloc[0]
    quality = pd.read_csv(out / "data_quality_report.csv")
    labels = pd.read_csv(out / "label_distribution.csv")
    total = int(audit.rows)
    records = [
        ("dataset_size", "flows", total, 100.0, "Flows loaded from the source CSVs"),
        ("dataset_size", "numeric_features", int(audit.features), None, "Audited numerical features"),
        ("dataset_size", "source_files", int(audit.input_files), None, "CSV files processed"),
        ("precision_check", "float32_extra_vector_matches", int(audit.float32_extra_vector_matches), None,
         "Excess vector matches introduced by rounding and excluded by the source-precision check"),
        ("constant_features", "dataset", int(audit.constants),
         100 * audit.constants / audit.features, "At most one distinct nonmissing value"),
        ("identical_columns", "dataset", int(audit.identical_columns),
         100 * audit.identical_columns / audit.features, "Exact match to an earlier feature column"),
    ]
    for metric, interpretation in {
        "exact_excess_rows": "Exact records after the first occurrence",
        "exact_duplicate_group_rows": "All rows in exact-record duplicate groups",
        "duplicate_vector_excess_rows": "Repeated feature vectors after the first occurrence",
        "duplicate_vector_group_rows": "All rows in repeated feature-vector groups",
        "conflicting_rows": "Rows whose exact vector has multiple raw labels",
        "conflicting_vectors": "Distinct exact vectors with multiple raw labels",
    }.items():
        count = int(duplicates[metric])
        percentage = None if metric == "conflicting_vectors" else 100 * count / total
        records.append((metric, "dataset", count, percentage, interpretation))
    for feature in quality.itertuples():
        for metric, interpretation in {
            "missing_count": "Missing numerical values",
            "positive_infinity_count": "Positive infinities",
            "negative_infinity_count": "Negative infinities",
            "negative_count": "Finite negatives, including sentinels",
        }.items():
            count = getattr(feature, metric)
            if count:
                records.append((metric, feature.feature, count, 100 * count / total, interpretation))
    negative = pd.read_csv(out / "negative_values_analysis.csv")
    for feature in negative.loc[negative.negative_count.gt(0)].itertuples():
        for metric in ("sentinel_count", "potentially_invalid_count", "unresolved_count"):
            count = getattr(feature, metric)
            if count:
                records.append((metric, feature.feature, count, 100 * count / total, feature.interpretation))
    for label in labels.groupby("Label", observed=True).rows.sum().items():
        name, count = label
        records.append(("class_count", name, count, 100 * count / total, "Share of all flows"))
    for row in labels.itertuples():
        records.append(("daily_class_count", f"{row.source_day} / {row.Label}", row.rows,
                        100 * row.rows / labels.loc[labels.source_day.eq(row.source_day), "rows"].sum(),
                        "Share within the source day"))
    findings = pd.DataFrame(records, columns=[
        "audit_metric", "feature_or_category", "count", "percentage", "interpretation"
    ]).assign(record_type="audit_finding")
    groups = pd.read_csv(out / "data_quality_by_day_label_feature.csv").assign(
        record_type="day_label_feature_quality")
    publish_summary(1, pd.concat([findings, groups], ignore_index=True))


def main():
    sources = {}
    data = load_raw(audit_sources=sources, numeric_dtype="float32")
    out = output(1)
    features = data.select_dtypes(include="number")
    print(f"Loaded {len(data):,} rows from {len(sources)} CSVs.", flush=True)
    encoding, daily, totals = audit_labels(data, sources, out)
    port_counts = features["Destination Port"].value_counts(dropna=False).head(20)
    port_counts.rename("flows").rename_axis("destination_port").reset_index().to_csv(
        out / "destination_port_frequency.csv", index=False
    )
    groups, exact_columns, constants, extra_matches = audit_source_identity(features, sources)
    duplicates, duplicate_days = audit_duplicates(data, features, out, groups=groups)
    print(f"Exact duplicate counts verified. Float32 would add {extra_matches:,} false vector matches.",
          flush=True)
    quality, negatives = audit_quality(features, out, duplicates=exact_columns, constants=constants)
    breakdown = quality_by_day_label(data, features, out)
    reconciled = breakdown.groupby("feature")[["nan_count", "positive_infinity_count",
        "negative_infinity_count", "finite_negative_count"]].sum()
    expected = quality.set_index("feature")[["missing_count", "positive_infinity_count",
        "negative_infinity_count", "negative_count"]]
    if not np.array_equal(reconciled.loc[expected.index].to_numpy(), expected.to_numpy()):
        raise RuntimeError("Grouped quality counts do not reconcile with the feature totals.")
    positive_inf = int(quality.positive_infinity_count.sum())
    negative_inf = int(quality.negative_infinity_count.sum())
    summary = dict(
        rows=len(data), features=features.shape[1], input_files=len(sources),
        numeric_dtype="float32", float32_extra_vector_matches=extra_matches,
        missing_labels=int(data.raw_label.str.strip().eq("").sum()),
        nan=int(quality.missing_count.sum()), infinity=positive_inf + negative_inf,
        positive_infinity=positive_inf, negative_infinity=negative_inf,
        negatives=int(quality.negative_count.sum()), constants=int(quality.constant.sum()),
        identical_columns=int(quality.identical_column.sum()),
    )
    pd.DataFrame([summary]).to_csv(out / "audit_summary.csv", index=False)
    audit_figures(out, daily, totals, quality, duplicate_days)
    write_conclusions(out, summary, sources, encoding, daily, totals, duplicates, quality, negatives)
    write_summary(out)
    print(f"Completed audit. Outputs: {out}", flush=True)


if __name__ == "__main__":
    main()
