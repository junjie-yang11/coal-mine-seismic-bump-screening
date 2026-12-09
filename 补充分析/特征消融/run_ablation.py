"""Run the locked 3- and 15-input comparisons on the original saved folds."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
from time import monotonic
import warnings

LOCAL_DEPENDENCIES = Path(__file__).with_name("deps")
if LOCAL_DEPENDENCIES.is_dir():
    sys.path.insert(0, str(LOCAL_DEPENDENCIES))
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, ParameterGrid


GRADE_FIELDS = ("seismic", "seismoacoustic", "ghazard")
SOURCE_FILES = (
    "data/seismic-bumps.arff",
    "locked_plan.json",
    "common.py",
    "run_nested.py",
    "verify_nested.py",
    "requirements.txt",
    "checks/run.json",
    "checks/verification.json",
    "results/outer_assignments.csv",
    "results/inner_assignments.csv",
    "results/outer_predictions.csv",
    "results/outer_metrics.csv",
    "results/inner_candidates.csv",
    "results/frozen_choices.json",
    "results/model_summary.csv",
)
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "joblib")
TIME_ZONE = timezone(timedelta(hours=8))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_write(path, content, mode="w"):
    with path.open(mode, encoding="utf-8", newline="\n") as handle:
        json.dump(content, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_read(path):
    return pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def load_common(source):
    spec = importlib.util.spec_from_file_location("archived_mine_common", source / "common.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_versions(original_run):
    expected = {
        name: original_run["environment"][name.replace("-", "_")] for name in PACKAGES
    }
    expected["python"] = original_run["environment"]["python"]
    actual = {name: version(name) for name in PACKAGES}
    actual["python"] = platform.python_version()
    require(actual == expected, f"Original and current model environments differ: {expected} vs {actual}")
    actual["threadpoolctl"] = version("threadpoolctl")
    actual["cloudpickle"] = version("cloudpickle")
    actual["platform"] = platform.platform()
    return actual


def freeze(source, destination):
    source_plan = json_read(source / "locked_plan.json")
    original_run = json_read(source / "checks/run.json")
    environment = source_versions(original_run)
    common = load_common(source)
    frame, _, _, categories, _ = common.read_data(source_plan)
    excluded = set(GRADE_FIELDS)
    require(excluded.issubset(categories), "The predefined grade fields are not categorical inputs")
    features = {
        "18": list(frame.columns),
        "3": [field for field in frame.columns if field in excluded],
        "15": [field for field in frame.columns if field not in excluded],
    }
    plan = {
        "created_at_asia_shanghai": datetime.now(TIME_ZONE).isoformat(timespec="seconds"),
        "study_role": "Retrospective supplementary input-group comparison after the original comparison.",
        "source_sha256": {name: digest(source / name) for name in SOURCE_FILES},
        "feature_groups_in_arff_order": features,
        "baseline": "Reuse verified saved outer scores for the complete 18-input group.",
        "fit_groups": [3, 15],
        "split": {
            "outer": "Use the original outer_assignments.csv, joined by ARFF source_row starting at 1.",
            "inner": "Use the original inner_assignments.csv within each ordered outer-training set.",
            "group": "Use the original identical-full-input group even after selecting a subset of features.",
        },
        "models": source_plan["model_pool"],
        "grids": source_plan["grids"],
        "model_seed": source_plan["model_seed"],
        "xgboost_fixed": source_plan["xgboost_fixed"],
        "preprocessing": "Use archived common.pipeline with group-specific columns, fitted in each fold.",
        "tuning": "Use inner mean AP with refit on the outer-training set. Break ties by the first locked grid entry.",
        "score_methods": {name: common.score_method(name) for name in source_plan["model_pool"]},
        "metrics": {
            "primary": "Arithmetic mean of five outer-fold APs.",
            "secondary": "Arithmetic mean of five outer-fold ROC-AUCs.",
            "paired": "AP(18) - AP(3) and AP(18) - AP(15) in each identical outer fold.",
            "interpretation": "Description of the measured pipeline differences on these folds.",
            "ties": "Record exact score multiplicities and use AP and ROC-AUC with scores tied at their common value.",
        },
        "environment": environment,
    }
    json_write(destination, plan, mode="x")
    print("Frozen plan SHA256:", digest(destination), flush=True)


def original_folds(source, common, source_plan, x, y, groups):
    outer = csv_read(source / "results/outer_assignments.csv").sort_values("source_row")
    inner = csv_read(source / "results/inner_assignments.csv")
    row_id = np.arange(1, len(x) + 1)
    np.testing.assert_array_equal(outer.source_row, row_id)
    np.testing.assert_array_equal(outer.label, y)
    np.testing.assert_array_equal(outer.input_group, groups)
    require(set(outer.outer_fold) == {1, 2, 3, 4, 5}, "Unexpected outer fold indices")
    require(
        len(inner) == 4 * len(x) and not inner.duplicated(["outer_fold", "source_row"]).any(),
        "Invalid inner assignment length or repeated source row",
    )
    folds = {}
    original_outer = common.split_folds(x, y, groups, source_plan["outer"])
    for fold, (source_train, source_test) in enumerate(original_outer, 1):
        test = np.flatnonzero(outer.outer_fold.to_numpy() == fold)
        train = np.flatnonzero(outer.outer_fold.to_numpy() != fold)
        np.testing.assert_array_equal(train, np.sort(source_train))
        np.testing.assert_array_equal(test, np.sort(source_test))
        saved_inner = inner.loc[inner.outer_fold.eq(fold)].sort_values("source_row")
        np.testing.assert_array_equal(saved_inner.source_row, row_id[train])
        np.testing.assert_array_equal(saved_inner.input_group, groups[train])
        require(set(saved_inner.inner_fold) == {1, 2, 3, 4, 5}, "Unexpected inner fold indices")
        reproduced_inner = common.split_folds(x.iloc[train], y[train], groups[train], source_plan["inner"])
        folds_for_cv = []
        for index, (source_fit, source_val) in enumerate(reproduced_inner, 1):
            val = np.flatnonzero(saved_inner.inner_fold.to_numpy() == index)
            fit = np.flatnonzero(saved_inner.inner_fold.to_numpy() != index)
            np.testing.assert_array_equal(fit, np.sort(source_fit))
            np.testing.assert_array_equal(val, np.sort(source_val))
            folds_for_cv.append((fit, val))
        folds[fold] = (train, test, folds_for_cv)
    return folds


def reference_metrics(labels, scores):
    """Compute ranking metrics by grouping all records with the same exact score."""
    _, group, size = np.unique(scores, return_inverse=True, return_counts=True)
    positive = np.bincount(group, weights=labels, minlength=len(size)).astype(int)
    negative = size - positive
    tp = np.cumsum(positive[::-1])
    ap = np.sum(positive[::-1] * tp / np.cumsum(size[::-1])) / positive.sum()
    concordance = np.sum(positive * (np.cumsum(negative) - negative / 2))
    return (float(ap), float(concordance / (positive.sum() * negative.sum())), size, positive)


def audit_scores(predictions, metrics, folds, y, input_groups, expected_keys):
    keys = ["feature_count", "outer_fold", "model"]
    predictions_by = predictions.groupby(keys, sort=False)
    scores_by = metrics.set_index(keys)
    require(scores_by.index.is_unique, "Duplicate rows in the fold metrics")
    require(set(predictions_by.groups) == set(scores_by.index) == expected_keys, "Missing or extra evaluation groups")
    ties = []
    for key, records in predictions_by:
        test = folds[key[1]][1]
        ordered = records.sort_values("source_row")
        np.testing.assert_array_equal(ordered.source_row, test + 1)
        np.testing.assert_array_equal(ordered.label, y[test])
        np.testing.assert_array_equal(ordered.input_group, input_groups[test])
        score = ordered.score.to_numpy()
        require(np.isfinite(score).all(), f"Missing or nonfinite predictions in {key}")
        ap, auc, size, positive = reference_metrics(y[test], score)
        result = scores_by.loc[key]
        require(int(result.n) == len(test) and int(result.positives) == int(y[test].sum()), f"Count mismatch in {key}")
        np.testing.assert_allclose([result.ap, result.roc_auc], [ap, auc], atol=1e-12, rtol=0)
        tied = size > 1
        ties.append({
            **dict(zip(keys, key)),
            "test_rows": len(test),
            "distinct_scores": len(size),
            "tied_score_groups": int(tied.sum()),
            "rows_in_tied_groups": int(size[tied].sum()),
            "largest_tie_group": int(size.max()),
            "mixed_label_tie_groups": int(np.count_nonzero((positive > 0) & (positive < size))),
        })
    return pd.DataFrame(ties)


def audit_candidates(records, key, choices, frozen_index=None):
    records = records.sort_values("candidate")
    np.testing.assert_array_equal(records.candidate, np.arange(len(choices)))
    require([json.loads(p) for p in records.parameters] == choices, f"Candidate grid mismatch in {key}")
    by_fold = records[[f"inner_{j}_ap" for j in range(1, 6)]].to_numpy()
    require(np.isfinite(by_fold).all(), f"Missing inner-fold AP in {key}")
    np.testing.assert_allclose(by_fold.mean(axis=1), records.mean_ap, atol=1e-14, rtol=0)
    selected = records.loc[records.selected, "candidate"].tolist()
    require(selected == [int(np.argmax(records.mean_ap))], f"Inner AP selection mismatch in {key}")
    if frozen_index is not None:
        require(selected == [frozen_index], f"Archived selected configuration mismatch in {key}")


def model_grid(plan, model):
    return {"model__" + key: values for key, values in plan["grids"][model].items()}


def audit_baseline(source, frozen, folds, y, groups):
    locked_run = json_read(source / "checks/run.json")
    archived_check = json_read(source / "checks/verification.json")
    for record in (locked_run, archived_check):
        require(record["status"] == "completed" and record["passed"], "Original run or replay record failed")
        require(record["plan_sha256"] == frozen["source_sha256"]["locked_plan.json"], "Original plan hash mismatch")
    for field, filename in (
        ("training_code_sha256", "run_nested.py"),
        ("common_code_sha256", "common.py"),
        ("data_sha256", "data/seismic-bumps.arff"),
    ):
        require(locked_run[field] == frozen["source_sha256"][filename], f"Archived source hash mismatch: {filename}")
    require(archived_check["verifier_sha256"] == frozen["source_sha256"]["verify_nested.py"], "Original verifier hash mismatch")

    model_names = frozen["models"]
    results = source / "results"
    original_metrics = csv_read(results / "outer_metrics.csv").assign(feature_count=18)
    original_predictions = csv_read(results / "outer_predictions.csv").assign(feature_count=18)
    all_keys = {(18, fold, model) for fold in folds for model in ["Dummy", *model_names]}
    audit_scores(original_predictions, original_metrics, folds, y, groups, all_keys)

    candidates = csv_read(results / "inner_candidates.csv")
    choices = json_read(results / "frozen_choices.json")
    require(choices["plan_sha256"] == frozen["source_sha256"]["locked_plan.json"], "Original choices hash mismatch")
    saved_choices = {(c["outer_fold"], c["model"]): c for c in choices["choices"] if c["model"] in model_names}
    candidates_by = candidates.groupby(["outer_fold", "model"])
    require(set(candidates_by.groups) == set(saved_choices), "Original model candidates and choices differ")
    for key, records in candidates_by:
        grid = list(ParameterGrid(model_grid(frozen, key[1])))
        choice = saved_choices[key]
        audit_candidates(records, key, grid, choice["candidate"])
        require(choice["params"] == grid[choice["candidate"]], f"Archived parameter mismatch in {key}")
        require(choice["score_method"] == frozen["score_methods"][key[1]], f"Archived score method mismatch in {key}")

    archived_summary = csv_read(results / "model_summary.csv").set_index("model")
    require(archived_summary.index.is_unique, "Duplicate models in the archived summary")
    average = original_metrics.groupby("model")[["ap", "roc_auc"]].mean()
    np.testing.assert_allclose(
        average.loc[archived_summary.index].to_numpy(),
        archived_summary[["mean_ap", "mean_roc_auc"]].to_numpy(),
        rtol=0,
        atol=1e-14,
    )
    columns = ["feature_count", "outer_fold", "model"]
    print("Original source hashes, both saved fold levels, and all 25 score metrics verified.", flush=True)
    return (
        original_metrics.loc[original_metrics.model.isin(model_names), columns + ["n", "positives", "ap", "roc_auc"]],
        original_predictions.loc[original_predictions.model.isin(model_names), columns + ["source_row", "input_group", "label", "score"]],
    )


def fit_ablation(plan, common, folds, x, y, input_groups, categorical, numerical):
    predictions = []
    metrics = []
    candidates = []
    preprocess_checks = []
    for feature_count in plan["fit_groups"]:
        fields = plan["feature_groups_in_arff_order"][str(feature_count)]
        subset = x.loc[:, fields]
        active_categories = [name for name in categorical if name in fields]
        active_numbers = [name for name in numerical if name in fields]
        for fold, (train, test, inner_cv) in folds.items():
            train_frame, test_frame = subset.iloc[train], subset.iloc[test]
            unknown = {
                name: int((~test_frame[name].isin(train_frame[name])).sum()) for name in active_categories
            }
            for model in plan["models"]:
                pipeline = common.pipeline(model, active_categories, active_numbers, plan)
                grid = model_grid(plan, model)
                search = GridSearchCV(
                    pipeline, grid, scoring="average_precision", cv=inner_cv,
                    n_jobs=1, error_score="raise", refit=True,
                )
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter("always")
                    search.fit(train_frame, y[train])
                estimator = search.best_estimator_
                preprocessor = estimator.named_steps["preprocessing"]
                np.testing.assert_array_equal(estimator.classes_, [0, 1])
                np.testing.assert_array_equal(preprocessor.feature_names_in_, fields)
                encoded = preprocessor.named_transformers_["categorical"]
                for name, learned in zip(active_categories, encoded.categories_, strict=True):
                    require(set(learned) == set(train_frame[name]), f"Unexpected fitted categories in {name}")
                transformed = preprocessor.transform(test_frame)
                require(np.isfinite(transformed).all() and len(transformed) == len(test), "Invalid transformed test data")
                score_method = plan["score_methods"][model]
                scores = common.positive_scores(getattr(estimator, score_method)(test_frame))
                require(scores.shape == (len(test),) and np.isfinite(scores).all(), "Invalid test scores")
                key = {"feature_count": feature_count, "outer_fold": fold, "model": model}
                ap = average_precision_score(y[test], scores)
                auc = roc_auc_score(y[test], scores)
                metrics.append({**key, "n": len(test), "positives": int(y[test].sum()), "ap": ap, "roc_auc": auc})
                predictions.append(pd.DataFrame({
                    **key, "source_row": test + 1, "input_group": input_groups[test],
                    "label": y[test], "score": scores,
                }))
                preprocess_checks.append({
                    **key,
                    "categorical_inputs": len(active_categories),
                    "numeric_inputs": len(active_numbers),
                    "transformed_columns": transformed.shape[1],
                    "unique_test_input_combinations": len(test_frame.drop_duplicates()),
                    "unseen_category_test_counts": json_text(unknown),
                    "fit_warnings": json_text(dict(Counter(str(w.message) for w in captured))),
                })
                scores_inner = search.cv_results_
                for index, params in enumerate(scores_inner["params"]):
                    candidates.append({
                        **key, "candidate": index, "parameters": json_text(params),
                        "selected": index == search.best_index_, "mean_ap": scores_inner["mean_test_score"][index],
                        **{f"inner_{j + 1}_ap": scores_inner[f"split{j}_test_score"][index] for j in range(5)},
                    })
                print(f"{feature_count:2} features | fold {fold} | {model:7} | AP {ap:.6f} | ROC-AUC {auc:.6f}", flush=True)
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(metrics), pd.DataFrame(candidates), pd.DataFrame(preprocess_checks)


def summarize(metrics, model_names):
    wide = metrics.pivot(index=["model", "outer_fold"], columns="feature_count", values="ap")
    wide = wide.reindex(pd.MultiIndex.from_product([model_names, range(1, 6)], names=["model", "outer_fold"]))
    require(wide.shape == (20, 3) and wide.notna().all().all(), "Incomplete paired AP comparison")
    wide = wide.rename(columns={18: "ap_18", 3: "ap_3", 15: "ap_15"})
    wide = wide[["ap_18", "ap_3", "ap_15"]]
    wide.columns.name = None
    wide["delta_ap_18_minus_3"] = wide.ap_18 - wide.ap_3
    wide["delta_ap_18_minus_15"] = wide.ap_18 - wide.ap_15
    summary = wide.groupby("model", sort=False).mean()
    means_auc = metrics.groupby(["model", "feature_count"]).roc_auc.mean().unstack()
    for count in (18, 3, 15):
        summary[f"auc_{count}"] = means_auc[count]
    return summary.reset_index(), wide.reset_index()


def verify_reports(destination, plan, original_metrics, original_predictions, folds, y, groups):
    names = [
        "model_comparison.csv", "outer_fold_metrics.csv", "paired_fold_differences.csv",
        "outer_predictions.csv", "inner_candidates.csv", "score_tie_audit.csv", "preprocessing_audit.csv",
    ]
    summary, metrics, pairs, predictions, candidates, tie_rows, preprocessing = [
        csv_read(destination / name) for name in names
    ]
    group_columns = ["feature_count", "outer_fold", "model"]
    expected_keys = {(count, fold, model) for count in (18, 3, 15) for fold in folds for model in plan["models"]}
    recomputed_ties = audit_scores(predictions, metrics, folds, y, groups, expected_keys)
    pd.testing.assert_frame_equal(recomputed_ties, tie_rows)
    for saved, archive, key in (
        (metrics, original_metrics, group_columns),
        (predictions, original_predictions, [*group_columns, "source_row"]),
    ):
        actual = saved.loc[saved.feature_count.eq(18)].sort_values(key).reset_index(drop=True)
        expected = archive.sort_values(key).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected, atol=1e-14, rtol=0)
    recomputed_summary, recomputed_pairs = summarize(metrics, plan["models"])
    pd.testing.assert_frame_equal(recomputed_summary, summary, atol=1e-14, rtol=0)
    pd.testing.assert_frame_equal(recomputed_pairs, pairs, atol=1e-14, rtol=0)

    expected_new_keys = {key for key in expected_keys if key[0] != 18}
    selections = candidates.groupby(group_columns)
    require(set(selections.groups) == expected_new_keys, "Incomplete candidate records")
    for key, records in selections:
        audit_candidates(records, key, list(ParameterGrid(model_grid(plan, key[-1]))))
    require(
        len(preprocessing) == len(expected_new_keys)
        and set(map(tuple, preprocessing[group_columns].to_numpy())) == expected_new_keys,
        "Incomplete or duplicated preprocessing audit",
    )
    np.testing.assert_array_equal(preprocessing.categorical_inputs + preprocessing.numeric_inputs, preprocessing.feature_count)
    require(
        (preprocessing.transformed_columns >= preprocessing.feature_count).all(),
        "Unexpected number of transformed columns",
    )
    return summary, metrics, pairs, predictions, candidates, preprocessing, names


def run(source, plan_path, destination, training_snapshot=None):
    started = monotonic()
    plan = json_read(plan_path)
    frozen_plan_hash = digest(plan_path)
    for filename, expected in plan["source_sha256"].items():
        require(digest(source / filename) == expected, f"Frozen source file changed: {filename}")
    current_environment = source_versions(json_read(source / "checks/run.json"))
    for name in (*PACKAGES, "python", "threadpoolctl", "cloudpickle"):
        require(current_environment[name] == plan["environment"][name], f"Frozen software version changed: {name}")
    common = load_common(source)
    source_plan = json_read(source / "locked_plan.json")
    x, y, groups, categories, numbers = common.read_data(source_plan)
    expected_features = {
        "18": list(x.columns),
        "3": [name for name in x.columns if name in GRADE_FIELDS],
        "15": [name for name in x.columns if name not in GRADE_FIELDS],
    }
    require(plan["feature_groups_in_arff_order"] == expected_features, "Wrong feature groups")
    require(plan["fit_groups"] == [3, 15], "Unexpected groups selected for fitting")
    for key in ("grids", "model_seed", "xgboost_fixed"):
        require(plan[key] == source_plan[key], f"Original model configuration changed: {key}")
    require(plan["models"] == source_plan["model_pool"], "Model set differs from the original")
    folds = original_folds(source, common, source_plan, x, y, groups)
    original_metrics, original_predictions = audit_baseline(source, plan, folds, y, groups)

    if training_snapshot is None:
        training_snapshot = Path(__file__)
        destination.mkdir(parents=True, exist_ok=False)
        predictions, metrics, candidates, preprocessing = fit_ablation(plan, common, folds, x, y, groups, categories, numbers)
        metrics = pd.concat([original_metrics, metrics], ignore_index=True)
        predictions = pd.concat([original_predictions, predictions], ignore_index=True)
        expected_keys = {(count, fold, model) for count in (18, 3, 15) for fold in folds for model in plan["models"]}
        ties = audit_scores(predictions, metrics, folds, y, groups, expected_keys)
        summary, pairwise = summarize(metrics, plan["models"])
        reports = {
            "model_comparison.csv": summary,
            "outer_fold_metrics.csv": metrics,
            "paired_fold_differences.csv": pairwise,
            "outer_predictions.csv": predictions,
            "inner_candidates.csv": candidates,
            "score_tie_audit.csv": ties,
            "preprocessing_audit.csv": preprocessing,
        }
        for name, table in reports.items():
            table.to_csv(destination / name, index=False, encoding="utf-8-sig", float_format="%.17g")

    summary, metrics, pairwise, predictions, candidates, preprocessing, filenames = verify_reports(
        destination, plan, original_metrics, original_predictions, folds, y, groups
    )
    require(digest(plan_path) == frozen_plan_hash, "The frozen plan changed during the run")
    json_write(destination / "quality_checks.json", {
        "status": "passed",
        "completed_at_asia_shanghai": datetime.now(TIME_ZONE).isoformat(timespec="seconds"),
        "verification_command_elapsed_seconds": round(monotonic() - started, 3),
        "frozen_plan_sha256": frozen_plan_hash,
        "training_runner_sha256": digest(training_snapshot),
        "verification_runner_sha256": digest(Path(__file__)),
        "verification_mode": "saved CSV replay" if training_snapshot != Path(__file__) else "fit and CSV replay",
        "original_archive": {
            "provenance_hashes": "passed",
            "matched_outer_and_inner_splits": "passed",
            "source_rows_and_original_input_groups": "passed",
            "saved_score_ap_and_roc_auc": "25 of 25 matched",
            "logged_model_selection": "passed",
            "baseline_rows_in_comparison": 20,
        },
        "new_outer_model_fits": len(preprocessing),
        "new_selected_inner_configurations": int(candidates.selected.sum()),
        "new_grid_candidates": len(candidates),
        "new_inner_candidate_fits": len(candidates) * 5,
        "outer_evaluation_groups": len(metrics),
        "outer_scores": len(predictions),
        "new_outer_scores": int(predictions.feature_count.ne(18).sum()),
        "unique_test_records_per_model_and_group": len(x),
        "paired_delta_rows": len(pairwise),
        "checks": [
            "Exact source row, label and input-group alignment with the original outer test sets.",
            "Original split list compared with independently regenerated splits.",
            "Fitted category sets and selected input columns match the training data.",
            "Complete finite transformed features and outer scores.",
            "Ranking metrics independently recomputed with score groups preserved across CSV serialization.",
            "Selected parameters match the original grids and maximal inner mean AP.",
        ],
        "environment": current_environment,
        "result_sha256": {name: digest(destination / name) for name in filenames},
    }, mode="x")
    print(summary.to_string(index=False, float_format="%.6f"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run", "verify"])
    parser.add_argument("--source", type=Path, required=True, help="Original experiment directory")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Results directory for the run or verification")
    parser.add_argument("--training-snapshot", type=Path, help="Script that wrote the existing results")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.source, args.plan)
    else:
        if args.out is None:
            parser.error("--out is required for run and verify")
        if args.action == "verify" and args.training_snapshot is None:
            parser.error("--training-snapshot is required for verify")
        if args.action == "run" and args.training_snapshot is not None:
            parser.error("--training-snapshot is only used by verify")
        run(args.source, args.plan, args.out, args.training_snapshot)
