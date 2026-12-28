"""Train, compare, track in MLflow and register the champion if it passes the gate."""

import json
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from mlflow import MlflowClient
from mlflow.models import infer_signature

from selfhealing.config import Settings
from selfhealing.data.contracts import validate_bike
from selfhealing.data.split import temporal_split
from selfhealing.models.features import add_lags
from selfhealing.models.train import select_and_evaluate

data_config = yaml.safe_load(Path("configs/data.yaml").read_text(encoding="utf-8"))["bike"]
config = yaml.safe_load(Path("configs/model.yaml").read_text(encoding="utf-8"))

frame = add_lags(validate_bike(pd.read_csv(data_config["raw_path"])))
result = select_and_evaluate(temporal_split(frame, **data_config["split"]), config)

mlflow.set_tracking_uri(Settings().mlflow_tracking_uri)
mlflow.set_experiment(config["experiment"])

for row in result["comparison"]:
    with mlflow.start_run(run_name=row["name"]):
        for block in ("train", "valid"):
            for metric, value in row.get(block, {}).items():
                mlflow.log_metric(f"{block}_{metric}", value)

version = None
with mlflow.start_run(run_name=f"champion-{result['champion']}"):
    mlflow.log_params({"champion": result["champion"], "fit_on": "train+valid"})
    mlflow.log_metrics({f"test_{k}": v for k, v in result["test"]["champion"].items()})
    if result["passes_gate"]:
        example = result["example"]
        info = mlflow.sklearn.log_model(
            result["model"],
            name="model",
            signature=infer_signature(example, result["model"].predict(example)),
            input_example=example,
            registered_model_name=config["registered_model"],
            serialization_format="cloudpickle",
        )
        version = info.registered_model_version
        MlflowClient().set_registered_model_alias(
            config["registered_model"], config["alias"], version
        )

metadata = {
    "champion": result["champion"],
    "features": result["features"],
    "registered_version": version,
    "passes_gate": result["passes_gate"],
    "test": result["test"],
    "comparison": result["comparison"],
}
Path("models/model_metadata.json").write_text(
    json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
)
table = pd.json_normalize(result["comparison"])
table.to_csv("docs/model_comparison.csv", index=False, float_format="%.3f")

print(table.to_string(index=False, float_format="%.2f"))
print("\nTEST:", json.dumps(result["test"], indent=2))
print(f"champion={result['champion']} passes_gate={result['passes_gate']} version={version}")
