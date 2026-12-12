"""Import one measured palmprint run into an optional local MLflow store."""

import argparse
import json
from pathlib import Path

from .evaluate import file_hash
from .models import MODEL_NAMES, checkpoint_path
from .logger import get_logger

TRACKING_ROOT = Path("artifacts/experiments")


def main():
    """Record parameters, epoch metrics, test results and private local artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--metrics-root", type=Path, default=Path("artifacts/metrics"))
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    try:
        import mlflow
    except ImportError:
        parser.error("Install the optional MLflow dependency documented in README.md.")

    checkpoint = args.checkpoint or checkpoint_path(args.model)
    folder = args.metrics_root / args.model
    try:
        results = json.loads((folder / "metrics.json").read_text())
        if file_hash(checkpoint) != results["checkpoint_sha256"]:
            raise ValueError("The checkpoint does not match these results.")
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    TRACKING_ROOT.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(TRACKING_ROOT / 'mlflow.db').resolve()}")
    client = mlflow.MlflowClient()
    name = "Contactless palmprint recognition"
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        experiment_id = client.create_experiment(name, (TRACKING_ROOT / "runs").resolve().as_uri())
    else:
        experiment_id = experiment.experiment_id

    with mlflow.start_run(experiment_id=experiment_id, run_name=args.model) as run:
        mlflow.log_params(results["training"])
        mlflow.log_params({"architecture": args.model, "manifest_sha256": results["manifest_sha256"],
                           "checkpoint_sha256": results["checkpoint_sha256"], **results["split"]})
        for item in results["history"]:
            mlflow.log_metrics({"train_loss": item["train"]["loss"],
                                "train_accuracy": item["train"]["accuracy"],
                                "val_loss": item["validation"]["loss"],
                                "val_accuracy": item["validation"]["accuracy"]}, step=item["epoch"])
        mlflow.log_metrics({f"test_{key}": value for key, value in results["identification"].items()})
        mlflow.log_metric("inference_ms", results["latency_ms"])
        for metric, values in results["verification"].items():
            mlflow.log_metrics({f"{metric}_{key}": values[key]
                                for key in ("far", "frr", "eer", "roc_auc", "threshold")})
        for artifact in sorted(folder.iterdir()):
            if artifact.is_file() and artifact.suffix in {".png", ".json"}:
                mlflow.log_artifact(str(artifact), artifact_path="evaluation")
        mlflow.log_artifact(str(checkpoint), artifact_path="model")
        get_logger("evaluation").info("Recorded local MLflow run %s", run.info.run_id)


if __name__ == "__main__":
    main()
