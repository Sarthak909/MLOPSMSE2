"""Evaluate a champion on a labelled batch and train a gated candidate.

The latest tail of the incoming batch is held out from candidate training. Both
models are scored on that same chronological holdout; the champion is only
replaced when ``--promote`` is supplied and the recorded quality gate passes.

Usage: python -m src.monitor_retrain --batch data/incoming_batch.csv
"""
import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from src import config
from src.features import build_dataset
from src.train import _load_champion, candidate_models

LABELS = {"Low": 0, "Moderate": 1, "High": 2}
ID_COL = "date"
REQUIRED_BATCH_COLS = [ID_COL, *config.BASE_COLS, "target"]


def _read_and_validate_batch(path: Path) -> tuple[pd.DataFrame, dict]:
    batch = pd.read_csv(path)
    missing_columns = [column for column in REQUIRED_BATCH_COLS if column not in batch.columns]
    if missing_columns:
        raise ValueError(f"Incoming batch is missing required columns: {missing_columns}")

    batch = batch[REQUIRED_BATCH_COLS].copy()
    batch[ID_COL] = pd.to_datetime(batch[ID_COL], errors="coerce")
    if batch[ID_COL].isna().any():
        raise ValueError("Incoming batch contains missing or invalid dates")
    if batch[ID_COL].duplicated().any():
        duplicates = batch.loc[batch[ID_COL].duplicated(keep=False), ID_COL].dt.strftime("%Y-%m-%d").tolist()
        raise ValueError(f"Duplicate date IDs in incoming batch: {duplicates}")

    missing_values = batch.isna().sum()
    missing_values = {key: int(value) for key, value in missing_values.items() if value}
    if missing_values:
        raise ValueError(f"Incoming batch has missing values: {missing_values}")

    if batch[config.BASE_COLS].apply(pd.to_numeric, errors="coerce").isna().any().any():
        raise ValueError("Incoming batch has non-numeric or invalid weather / air-quality values")
    batch[config.BASE_COLS] = batch[config.BASE_COLS].apply(pd.to_numeric)

    if batch["target"].dtype == object:
        labels = batch["target"].astype(str).str.strip().str.title()
        unknown = sorted(set(labels) - set(LABELS))
        if unknown:
            raise ValueError(f"Unknown target labels: {unknown}; expected Low, Moderate, or High")
        batch["target"] = labels.map(LABELS)
    else:
        batch["target"] = pd.to_numeric(batch["target"], errors="coerce")
    if batch["target"].isna().any() or not batch["target"].isin([0, 1, 2]).all():
        raise ValueError("target must contain only class IDs 0, 1, 2 (Low, Moderate, High)")
    batch["target"] = batch["target"].astype(int)
    batch = batch.sort_values(ID_COL).reset_index(drop=True)

    quality = {
        "rows": int(len(batch)),
        "columns": int(len(batch.columns)),
        "duplicate_date_ids": 0,
        "missing_values": {},
        "date_start": batch[ID_COL].min().date().isoformat(),
        "date_end": batch[ID_COL].max().date().isoformat(),
        "target_distribution": _distribution(batch["target"]),
    }
    return batch, quality


def _distribution(target: pd.Series) -> dict:
    counts = target.value_counts().reindex([0, 1, 2], fill_value=0)
    return {name: int(counts[class_id]) for name, class_id in LABELS.items()}


def _display_path(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(config.ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _metrics(model, X: pd.DataFrame, y: pd.Series) -> dict:
    predictions = model.predict(X)
    report = classification_report(
        y, predictions, labels=[0, 1, 2], target_names=list(LABELS),
        output_dict=True, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision_macro": float(report["macro avg"]["precision"]),
        "recall_macro": float(report["macro avg"]["recall"]),
        "f1_macro": float(f1_score(y, predictions, labels=[0, 1, 2], average="macro", zero_division=0)),
        "per_class": {
            name: {metric: float(report[name][metric]) for metric in ("precision", "recall", "f1-score", "support")}
            for name in LABELS
        },
    }


def _select_candidate(X: pd.DataFrame, y: pd.Series) -> tuple[str, dict, object]:
    folds = min(3, max(2, len(X) // 40))
    cv = TimeSeriesSplit(n_splits=folds)
    models = candidate_models()
    scores = {
        name: float(cross_val_score(model, X, y, cv=cv, scoring="f1_macro").mean())
        for name, model in models.items()
    }
    selected = max(scores, key=scores.get)
    return selected, scores, candidate_models()[selected].fit(X, y)


def _log_to_mlflow(result: dict, candidate_path: Path, report_path: Path) -> str | None:
    try:
        import mlflow
    except ImportError:
        result["mlflow_status"] = "skipped_not_installed"
        print("[monitor] MLflow is not installed; report and candidate saved locally")
        return None

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"file:{config.ROOT / 'mlruns'}"))
    mlflow.set_experiment("respiratory-risk-monitoring")
    with mlflow.start_run(run_name=result["run_id"]) as run:
        mlflow.log_params({
            "selected_model": result["candidate_model"],
            "training_rows": result["training_rows"],
            "evaluation_rows": result["evaluation_rows"],
            "evaluation_start": result["evaluation_start"],
            "evaluation_end": result["evaluation_end"],
            "gate_metric": result["gate_metric"],
        })
        for model_name in ("champion", "candidate"):
            for metric, value in result["metrics"][model_name].items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(f"{model_name}_{metric}", value)
        mlflow.log_metric("gate_eligible", int(result["eligible_for_promotion"]))
        mlflow.set_tag("decision", result["decision"])
        mlflow.log_artifact(str(candidate_path))
        mlflow.log_artifact(str(report_path))
        result["mlflow_status"] = "logged"
        return run.info.run_id


def _write_markdown(result: dict, path: Path) -> None:
    lines = [
        "# Respiratory Risk Model Monitoring Report",
        "",
        f"- Run: `{result['run_id']}`",
        f"- Incoming batch: `{result['batch_path']}` ({result['batch_rows']} labelled rows)",
        f"- Data-quality check: passed; 0 missing values and 0 duplicate date IDs",
        f"- Target distribution: {json.dumps(result['target_distribution'])}",
        f"- Candidate training rows: {result['training_rows']}",
        f"- Shared chronological evaluation window: {result['evaluation_start']} to {result['evaluation_end']} ({result['evaluation_rows']} rows)",
        "",
        "## Model metrics",
        "",
        "| Model | Accuracy | Macro precision | Macro recall | Macro F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("champion", "candidate"):
        metrics = result["metrics"][name]
        lines.append(
            f"| {name.title()} | {metrics['accuracy']:.3f} | {metrics['precision_macro']:.3f} | "
            f"{metrics['recall_macro']:.3f} | {metrics['f1_macro']:.3f} |"
        )
    lines.extend([
        "",
        "## Quality gate",
        "",
        "Macro F1 is the gate metric because the project predicts three risk classes and a macro average gives each class equal weight. Accuracy, macro precision, macro recall, and per-class metrics are also recorded for context.",
        f"- Minimum improvement required: {result['min_improvement']:.3f} macro F1",
        f"- Decision: **{result['decision']}**",
        f"- Reason: {result['decision_reason']}",
        f"- Candidate artifact: `{result['candidate_artifact']}`",
        f"- MLflow tracking: {result.get('mlflow_status', 'pending')}",
        "",
        "This is an offline replay of labelled rows after the current champion's recorded training cutoff. It provides a reproducible monitoring demonstration; the assessment data use a rule-based respiratory-risk proxy, not clinical outcomes.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(batch_path=config.ROOT / "data" / "incoming_batch.csv", data_path=config.DATA_PATH,
        model_dir=config.MODEL_DIR, reports_dir=config.REPORTS_DIR,
        candidates_dir=config.ROOT / "models" / "candidates", eval_days=21,
        min_improvement=config.MIN_IMPROVEMENT, promote=False) -> dict:
    batch_path, data_path, model_dir = Path(batch_path), Path(data_path), Path(model_dir)
    reports_dir, candidates_dir = Path(reports_dir), Path(candidates_dir)
    if not batch_path.exists():
        raise FileNotFoundError(f"Incoming labelled batch not found: {batch_path}")
    champion_path = model_dir / "model.joblib"
    metadata_path = model_dir / "metadata.json"
    if not champion_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(f"Champion model and metadata are required in {model_dir}")

    batch, data_quality = _read_and_validate_batch(batch_path)
    history = pd.read_csv(data_path)
    required_history = [ID_COL, *config.BASE_COLS]
    missing_history = [column for column in required_history if column not in history.columns]
    if missing_history:
        raise ValueError(f"Historical dataset is missing required columns: {missing_history}")
    history[ID_COL] = pd.to_datetime(history[ID_COL], errors="coerce")
    if history[ID_COL].isna().any():
        raise ValueError("Historical dataset contains invalid dates")

    champion_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    train_end = pd.Timestamp(champion_metadata["train_end"])
    if (batch[ID_COL] <= train_end).any():
        raise ValueError(f"All batch dates must be after champion training cutoff {train_end.date()}")

    # Batch measurements replace same-date replay rows and provide context for feature creation.
    context = pd.concat([history[required_history], batch[[ID_COL, *config.BASE_COLS]]], ignore_index=True)
    context = context.drop_duplicates(ID_COL, keep="last").sort_values(ID_COL)
    features_and_targets = build_dataset(context)

    labelled = batch.set_index(ID_COL)
    missing_features = labelled.index.difference(features_and_targets.index)
    if len(missing_features):
        dates = [date.date().isoformat() for date in missing_features]
        raise ValueError(f"Batch dates lack usable features or labels: {dates}")
    derived = features_and_targets.loc[labelled.index, "target"].astype(int)
    mismatch = derived != labelled["target"]
    if mismatch.any():
        dates = [date.date().isoformat() for date in mismatch[mismatch].index]
        raise ValueError(f"Provided labels do not match the project label rule for: {dates}")

    old_training = features_and_targets.loc[features_and_targets.index <= train_end]
    batch_data = features_and_targets.loc[labelled.index].sort_index()
    if len(old_training) < config.MIN_ROWS:
        raise ValueError(f"Only {len(old_training)} historical training rows; need {config.MIN_ROWS}")
    evaluation_rows = min(int(eval_days), max(10, len(batch_data) // 3))
    if evaluation_rows < 10 or len(batch_data) <= evaluation_rows:
        raise ValueError("Incoming batch must have at least 11 labelled rows for a chronological holdout")

    evaluation = batch_data.tail(evaluation_rows)
    candidate_training = pd.concat([old_training, batch_data.iloc[:-evaluation_rows]]).sort_index()
    X_train, y_train = candidate_training[config.FEATURES], candidate_training["target"]
    X_eval, y_eval = evaluation[config.FEATURES], evaluation["target"]

    champion = _load_champion(model_dir)
    if champion is None:
        raise FileNotFoundError(f"Could not load champion model from {champion_path}")
    selected, cv_scores, candidate = _select_candidate(X_train, y_train)
    champion_metrics = _metrics(champion, X_eval, y_eval)
    candidate_metrics = _metrics(candidate, X_eval, y_eval)
    eligible = candidate_metrics["f1_macro"] > champion_metrics["f1_macro"] + float(min_improvement)

    timestamp = datetime.now(timezone.utc)
    run_id = timestamp.strftime("%Y%m%dT%H%M%SZ")
    artifact_dir = candidates_dir / run_id
    artifact_dir.mkdir(parents=True, exist_ok=False)
    candidate_path = artifact_dir / "model.joblib"
    joblib.dump(candidate, candidate_path)
    candidate_metadata = {
        "run_id": run_id,
        "run_at": timestamp.isoformat(timespec="seconds"),
        "selected_model": selected,
        "cv_f1_macro": cv_scores,
        "training_rows": int(len(candidate_training)),
        "training_end": candidate_training.index.max().date().isoformat(),
        "evaluation_start": evaluation.index.min().date().isoformat(),
        "evaluation_end": evaluation.index.max().date().isoformat(),
        "features": config.FEATURES,
        "classes": config.CLASSES,
    }
    (artifact_dir / "metadata.json").write_text(json.dumps(candidate_metadata, indent=2), encoding="utf-8")

    decision = "eligible_for_promotion" if eligible else "retain_champion"
    reason = (
        f"Candidate macro F1 ({candidate_metrics['f1_macro']:.4f}) "
        f"{'exceeds' if eligible else 'does not exceed'} champion macro F1 "
        f"({champion_metrics['f1_macro']:.4f}) plus the required margin ({float(min_improvement):.4f})."
    )
    result = {
        "run_id": run_id,
        "run_at": timestamp.isoformat(timespec="seconds"),
        "batch_path": _display_path(batch_path),
        "batch_rows": data_quality["rows"],
        "data_quality": data_quality,
        "target_distribution": data_quality["target_distribution"],
        "champion_training_cutoff": train_end.date().isoformat(),
        "candidate_training_rows": int(len(candidate_training)),
        "training_rows": int(len(candidate_training)),
        "evaluation_rows": int(len(evaluation)),
        "evaluation_start": evaluation.index.min().date().isoformat(),
        "evaluation_end": evaluation.index.max().date().isoformat(),
        "candidate_model": selected,
        "cross_validation_f1_macro": cv_scores,
        "metrics": {"champion": champion_metrics, "candidate": candidate_metrics},
        "gate_metric": "f1_macro",
        "min_improvement": float(min_improvement),
        "eligible_for_promotion": bool(eligible),
        "decision": decision,
        "decision_reason": reason,
        "promoted": False,
        "candidate_artifact": _display_path(candidate_path),
        "mlflow_run_id": None,
        "mlflow_status": "pending",
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "assessment_workflow.json"
    markdown_path = reports_dir / "assessment_workflow.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _write_markdown(result, markdown_path)

    if promote and eligible:
        backup_dir = artifact_dir / "previous_champion"
        backup_dir.mkdir()
        shutil.copy2(champion_path, backup_dir / "model.joblib")
        shutil.copy2(metadata_path, backup_dir / "metadata.json")
        reference_path = model_dir / "reference_features.csv"
        if reference_path.exists():
            shutil.copy2(reference_path, backup_dir / "reference_features.csv")
        shutil.copy2(candidate_path, champion_path)
        promoted_metadata = {
            **champion_metadata,
            "run_at": result["run_at"],
            "selected_model": selected,
            "train_end": candidate_training.index.max().date().isoformat(),
            "n_train": int(len(candidate_training)),
            "challenger": candidate_metrics,
            "monitoring_gate": {
                "decision": decision,
                "gate_metric": "f1_macro",
                "champion_f1_macro": champion_metrics["f1_macro"],
                "candidate_f1_macro": candidate_metrics["f1_macro"],
                "report": _display_path(json_path),
            },
        }
        (model_dir / "metadata.json").write_text(json.dumps(promoted_metadata, indent=2), encoding="utf-8")
        (candidate_training[config.FEATURES].tail(1500)
         .to_csv(model_dir / "reference_features.csv", index_label="date"))
        result["promoted"] = True
        result["decision"] = "promoted"
        result["decision_reason"] += " The candidate was promoted after the report and decision were recorded."

    try:
        mlflow_id = _log_to_mlflow(result, candidate_path, json_path)
    except Exception as error:  # tracking may be unavailable while local artifacts remain useful
        result["mlflow_status"] = "failed"
        result["mlflow_error"] = str(error)
        print(f"[monitor] MLflow logging failed; local artifacts are available ({error})")
        mlflow_id = None
    result["mlflow_run_id"] = mlflow_id
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _write_markdown(result, markdown_path)
    print(f"[monitor] batch rows={result['batch_rows']} distribution={result['target_distribution']}")
    print(f"[monitor] evaluation rows={result['evaluation_rows']} {result['evaluation_start']}..{result['evaluation_end']}")
    print(f"[monitor] champion macro-F1={champion_metrics['f1_macro']:.3f}; candidate macro-F1={candidate_metrics['f1_macro']:.3f}")
    print(f"[monitor] decision={result['decision']} candidate={candidate_path}")
    print(f"[monitor] report={markdown_path} mlflow_run_id={mlflow_id or 'unavailable'}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=config.ROOT / "data" / "incoming_batch.csv")
    parser.add_argument("--data", type=Path, default=config.DATA_PATH, help="historical daily context CSV")
    parser.add_argument("--eval-days", type=int, default=21, help="maximum chronological holdout rows")
    parser.add_argument("--min-improvement", type=float, default=config.MIN_IMPROVEMENT)
    parser.add_argument("--promote", action="store_true", help="promote only when the recorded gate passes")
    args = parser.parse_args()
    run(batch_path=args.batch, data_path=args.data, eval_days=args.eval_days,
        min_improvement=args.min_improvement, promote=args.promote)


if __name__ == "__main__":
    main()
