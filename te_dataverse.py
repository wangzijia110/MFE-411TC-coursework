"""Reproduce the Case 4 PCA comparison on the Rieth et al. Dataverse dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pyreadr

from pca_monitor import (
    PCAMonitor, alarm_episodes, calibration_cutoff, detection_summary,
    ewma, joint_scores, observations,
)


BUDGETS = (0.01, 0.025, 0.05)
FAULTS = (1, 4, 5, 6, 7)
WARMUP = 9
INJECTION_INDEX = 160  # 8 hours at three minutes, first affected label is sample 161.
OUTCOMES = ("fdr", "early_fdr", "late_fdr")
BOOTSTRAP_SEED = 20261201


def read_runs(folder: Path, stem: str, object_name: str, fault_ids: tuple[int, ...],
              run_length: int) -> tuple[dict[int, np.ndarray], list[str]]:
    """Read complete runs in sample order with validated identifiers and features."""
    file = folder / f"TEP_{stem}.RData"
    table = pyreadr.read_r(str(file), use_objects=[object_name])[object_name]
    signals = [f"xmeas_{n}" for n in range(1, 42)] + [f"xmv_{n}" for n in range(1, 12)]
    columns = ["faultNumber", "simulationRun", "sample", *signals]
    if table.columns.tolist() != columns:
        raise ValueError(f"Unexpected columns in {file.name}")

    raw_keys = table.iloc[:, :3].to_numpy(dtype=np.float64)
    limits = np.array([20 if stem == "Faulty_Testing" else 0, 500, run_length])
    minima = np.array([1 if stem == "Faulty_Testing" else 0, 1, 1])
    if not (np.isfinite(raw_keys).all() and np.all(raw_keys >= minima)
            and np.all(raw_keys <= limits) and np.all(raw_keys == np.floor(raw_keys))):
        raise ValueError(f"Invalid fault, simulation run or sample identifier in {file.name}")
    label, run, sample = raw_keys.astype(np.int64).T
    chosen = {}
    for fault_id in fault_ids:
        rows = np.flatnonzero(label == fault_id)
        key = (run[rows] - 1) * run_length + sample[rows] - 1
        order = np.argsort(key, kind="stable")
        if len(rows) != 500 * run_length or not np.array_equal(key[order], np.arange(len(rows))):
            raise ValueError(f"Incomplete or duplicated run/sample keys for fault {fault_id}")
        values = table.take(rows[order]).iloc[:, 3:].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite features for fault {fault_id}")
        chosen[fault_id] = values.reshape(500, run_length, len(signals))
    return chosen, signals


def fit_monitor(normal: np.ndarray, window: int) -> PCAMonitor:
    """Fit PCA from the scatter matrix accumulated over whole training runs."""
    flattened = normal.reshape(-1, normal.shape[-1])
    mean, scale = flattened.mean(axis=0), flattened.std(axis=0)
    scale[scale == 0] = 1.0
    width = window * flattened.shape[1]
    count = 0
    summed = np.zeros(width)
    cross = np.zeros((width, width))
    for run in normal:
        z = observations((run - mean) / scale, window)
        count += len(z)
        summed += z.sum(axis=0)
        cross += z.T @ z
    center = summed / count
    scatter = (cross - np.outer(summed, center)) / (count - 1)
    values, directions = np.linalg.eigh(scatter)
    values, directions = np.clip(values[::-1], 0.0, None), directions[:, ::-1]
    cumulative = values.cumsum() / values.sum()
    k = int(np.searchsorted(cumulative, 0.95)) + 1
    return PCAMonitor(window, mean, scale, center, directions[:, :k], values[:k],
                      float(cumulative[k - 1]))


def transform_scores(monitor: PCAMonitor, runs: np.ndarray) -> np.ndarray:
    """Collect per-run scores while preserving run boundaries."""
    return np.array([monitor.scores(run) for run in runs])


def score_variant(raw: np.ndarray, window: int, span: int) -> np.ndarray:
    """Smooth within runs when requested and align to the common scoring window."""
    if span:
        raw = np.array([ewma(values, span) for values in raw])
    return raw[:, WARMUP + 1 - window:]


def fingerprints(runs: np.ndarray, prefix: int) -> list[bytes]:
    """Hash binary feature prefixes to detect exact simulated overlaps."""
    return [hashlib.sha256(np.ascontiguousarray(run[:prefix], dtype="<f8").tobytes()).digest()
            for run in runs]


def duplicate_evidence(training: np.ndarray, testing: np.ndarray,
                       faults: dict[int, np.ndarray]) -> dict:
    """Audit exact normal overlaps separately from fault-prefix dependencies."""
    train_prefixes = set(fingerprints(training, training.shape[1]))
    test_prefixes = set(fingerprints(testing, training.shape[1]))
    normal_prefixes = set(fingerprints(testing, INJECTION_INDEX))
    fault_prefixes = {id_: fingerprints(runs, INJECTION_INDEX) for id_, runs in faults.items()}
    test_by_id = fingerprints(testing, INJECTION_INDEX)
    pairs = {f"{a}-{b}": len(set(fault_prefixes[a]) & set(fault_prefixes[b]))
             for a in FAULTS for b in FAULTS if a < b}
    return {
        "duplicate_full_normal_test_runs": len(testing) - len(set(fingerprints(testing, testing.shape[1]))),
        "matching_normal_training_and_test_prefixes": len(train_prefixes & test_prefixes),
        "fault_prefixes_matching_normal_test": {
            str(id_): len(set(values) & normal_prefixes) for id_, values in fault_prefixes.items()
        },
        "shared_exact_prefixes_between_fault_groups": pairs,
        "normal_test_prefix_matches_at_same_run_id": {
            str(id_): sum(a == b for a, b in zip(values, test_by_id, strict=True))
            for id_, values in fault_prefixes.items()
        },
        "first_post_injection_row_differs_from_normal_by_fault": {
            str(id_): int(np.any(runs[:, INJECTION_INDEX] != testing[:, INJECTION_INDEX], axis=1).sum())
            for id_, runs in faults.items()
        },
        "unique_fault_prefixes": len(set(v for values in fault_prefixes.values() for v in values)),
    }


def monitor_test(score: np.ndarray, onset: int) -> dict:
    """Adapt shared alarm metrics to the output schema of the main experiment."""
    summary = detection_summary(score, onset)
    return {
        "fdr": summary["fault_detection_rate"],
        "early_fdr": summary["early_detection_rate"],
        "late_fdr": summary["late_detection_rate"],
        "delay": summary["delay_elapsed_intervals"],
        "prefix_alarms": summary["normal_alarms"],
        "prefix_samples": summary["normal_samples"],
    }


def summarize_fault(rows: list[dict]) -> dict:
    """Summarize complete-run outcomes, keeping detections and misses distinct."""
    delays = [row["delay"] for row in rows if row["delay"] is not None]
    return {
        **{measure: float(np.mean([row[measure] for row in rows])) for measure in OUTCOMES},
        "runs": len(rows),
        "detected_runs": len(delays),
        "median_delay_intervals": float(np.median(delays)) if delays else None,
        "p90_delay_intervals": float(np.quantile(delays, 0.9)) if delays else None,
        "prefix_alarm_count": sum(row["prefix_alarms"] for row in rows),
        "prefix_sample_count": sum(row["prefix_samples"] for row in rows),
    }


def variable_profile(monitor: PCAMonitor, span: int, source: np.ndarray,
                     endpoints: np.ndarray, branches: np.ndarray) -> np.ndarray:
    """Average normalized first-alarm contributions across detected runs."""
    profiles = []
    for run, position, indicator in zip(source, endpoints, branches, strict=True):
        if position < 0:
            continue
        contribution = ewma(monitor.variable_contributions(run, int(indicator)), span)
        start = WARMUP + 1 - monitor.window + position
        averaged = contribution[start:start + 5].mean(axis=0)
        profiles.append(averaged / averaged.sum())
    return np.mean(profiles, axis=0) if profiles else np.zeros(source.shape[-1])


def evaluate(data_dir: Path) -> tuple[dict, list[dict]]:
    """Fit and compare the four variants at all three calibration targets."""
    train_groups, signals = read_runs(data_dir, "FaultFree_Training", "fault_free_training", (0,), 500)
    test_groups, _ = read_runs(data_dir, "FaultFree_Testing", "fault_free_testing", (0,), 960)
    training, testing = train_groups[0], test_groups[0]
    faults, _ = read_runs(data_dir, "Faulty_Testing", "faulty_testing", FAULTS, 960)
    audit = duplicate_evidence(training, testing, faults)
    if audit["matching_normal_training_and_test_prefixes"] or audit["duplicate_full_normal_test_runs"]:
        raise ValueError("Normal train/test overlap or duplicate normal test run requires review")
    print("Data overlap:", audit, flush=True)

    results = {"fault_onset_label": INJECTION_INDEX + 1, "sampling_minutes": 3,
               "normal_fitting_runs": [1, 300], "normal_calibration_runs": [301, 500],
               "normal_test_runs": 500, "faults": list(FAULTS),
               "python": platform.python_version(), "numpy": np.__version__,
               "pyreadr": pyreadr.__version__, "audit": audit, "comparisons": []}
    rows = []
    onset = INJECTION_INDEX - WARMUP
    for family, window in (("PCA", 1), ("DPCA", WARMUP + 1)):
        monitor = fit_monitor(training[:300], window)
        raw_calibration = transform_scores(monitor, training[300:])
        raw_testing = transform_scores(monitor, testing)
        raw_faults = {id_: transform_scores(monitor, runs) for id_, runs in faults.items()}
        for span in (0, 10):
            name = f"{family}+EWMA" if span else family
            calibration = score_variant(raw_calibration, window, span).reshape(-1, 2)
            scales = np.quantile(calibration, 0.99, axis=0)
            if np.any(scales <= 0):
                raise ValueError(f"Both calibration score percentiles must be positive for {name}")
            calibration_joint = joint_scores(calibration, scales)
            measured = (score_variant(raw_testing, window, span) / scales).max(axis=2)
            scaled = {id_: score_variant(value, window, span) / scales for id_, value in raw_faults.items()}
            joint = {id_: value.max(axis=2) for id_, value in scaled.items()}

            for budget in BUDGETS:
                cutoff = calibration_cutoff(calibration_joint, budget)
                normal = measured > cutoff
                counts = normal.sum(axis=1)
                episodes = np.array([alarm_episodes(run) for run in normal])
                result = {
                    "method": name, "budget": budget, "window": window, "span": span,
                    "components": len(monitor.eigenvalues), "retained_variance": monitor.retained_variance,
                    "joint_threshold": cutoff, "scale_t2": float(scales[0]), "scale_q": float(scales[1]),
                    "calibration_count": int((calibration_joint > cutoff).sum()),
                    "calibration_points": len(calibration_joint), "normal_test_count": int(counts.sum()),
                    "normal_test_points": int(normal.size), "normal_test_far": float(normal.mean()),
                    "normal_episodes_per_run": float(episodes.mean()),
                    "normal_runs_with_alarm_fraction": float((counts > 0).mean()), "by_fault": {},
                }
                for id_, values in joint.items():
                    flagged = values > cutoff
                    outcome = [monitor_test(run, onset) for run in flagged]
                    result["by_fault"][str(id_)] = summarize_fault(outcome)
                    rows.extend(dict(method=name, budget=budget, fault=id_, run=i, **row)
                                for i, row in enumerate(outcome, 1))
                    if id_ == 5 and budget == BUDGETS[0]:
                        endpoints = np.array([onset + row["delay"] if row["delay"] is not None else -1
                                              for row in outcome])
                        branches = scaled[id_][np.arange(len(outcome)), np.maximum(endpoints, 0)].argmax(axis=1)
                        profile = variable_profile(monitor, span, faults[id_], endpoints, branches)
                        result["idv5_first_alarm_contributions"] = dict(zip(signals, profile.tolist()))
                        times = np.arange(0, 391, 2)
                        trajectories = scaled[id_][:, times, :] / cutoff
                        medians = np.median(trajectories, axis=0)
                        result["idv5_median_score_trace"] = {
                            "sample": (times + WARMUP + 1).tolist(),
                            "t2_over_alarm_cutoff": medians[:, 0].tolist(),
                            "q_over_alarm_cutoff": medians[:, 1].tolist(),
                        }
                result["mean_fault_fdr"] = float(np.mean([v["fdr"] for v in result["by_fault"].values()]))
                results["comparisons"].append(result)
                f5 = result["by_fault"]["5"]
                print(name, budget, "FAR", round(result["normal_test_far"], 5),
                      "FDR(5)", round(f5["fdr"], 5), "delay", f5["median_delay_intervals"], flush=True)

    base = np.array([r["late_fdr"] for r in rows if r["budget"] == .01 and r["fault"] == 5 and r["method"] == "PCA"])
    seeds = np.random.default_rng(BOOTSTRAP_SEED)
    draws = seeds.integers(len(base), size=(2000, len(base)))
    intervals = {}
    for name in ("PCA+EWMA", "DPCA", "DPCA+EWMA"):
        alternative = np.array([r["late_fdr"] for r in rows
                                if r["budget"] == .01 and r["fault"] == 5 and r["method"] == name])
        difference = alternative - base
        lo, hi = np.quantile(difference[draws].mean(axis=1), [.025, .975])
        intervals[name] = {"mean_difference": float(difference.mean()),
                           "run_level_percentile_95_interval": [float(lo), float(hi)]}
    results["paired_idv5_late_fdr_vs_pca"] = intervals
    return results, rows


def main() -> None:
    """Parse local paths and serialize both summary and per-run output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing the three original RData files")
    parser.add_argument("--output", type=Path, required=True, help="Directory for aggregate JSON and run metrics")
    args = parser.parse_args()
    result, rows = evaluate(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (args.output / "run_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
