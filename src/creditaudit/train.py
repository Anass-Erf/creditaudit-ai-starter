"""Train an initial credit-risk model on a stratified holdout split."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from creditaudit.data import SCORING_FEATURES, TARGET_COLUMN, load_german_credit
from creditaudit.model import build_pipeline, evaluate


def train(data_path: str | Path, output_dir: str | Path) -> dict:
    data_path = Path(data_path)
    output_dir = Path(output_dir)
    df = load_german_credit(data_path)

    x = df[SCORING_FEATURES].copy()
    y = df[TARGET_COLUMN].copy()
    if len(df) < 30 or y.value_counts().min() < 10:
        raise ValueError("Not enough data to run the training and cross-validation protocol")

    # Reserve untouched test data before training, CV, or any learned preprocessing.
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42
    )
    model = build_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_aucs = cross_val_score(model, x_train, y_train, scoring="roc_auc", cv=cv, n_jobs=1)
    model.fit(x_train, y_train)
    metrics = evaluate(model, x_test, y_test)
    metrics.update({
        "cv_train_roc_auc_mean": float(cv_aucs.mean()),
        "cv_train_roc_auc_std": float(cv_aucs.std()),
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "train_bad_rate": float(y_train.mean()),
        "test_bad_rate": float(y_test.mean()),
    })
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "baseline_logreg.joblib")
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "dataset_rows": int(len(df)),
        "model": "LogisticRegression + leak-safe preprocessing Pipeline",
        "features_used": SCORING_FEATURES,
        "excluded_sensitive_from_scoring": ["age", "personal_status_sex"],
        "source_target": "1 good, 2 bad",
        "normalized_target": "0 good, 1 bad",
        "python_package_sklearn_version": sklearn.__version__,
        "limitations": [
            "Educational German Credit dataset; not representative of modern lending",
            "Scores are not calibrated probability of default without validation",
            "Threshold 0.5 is a baseline, not a lending decision policy",
            "Potential biases/proxies remain; formal fairness audit comes in Phase 4",
        ],
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CreditAudit AI baseline")
    parser.add_argument("--data", default="data/raw/german.data")
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args()
    metrics = train(args.data, args.out)
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved model + metrics to {args.out}/")


if __name__ == "__main__":
    main()
