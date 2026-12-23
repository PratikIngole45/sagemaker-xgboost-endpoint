"""Invoke a deployed SageMaker XGBoost endpoint with a JSON payload."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.config import DeploymentConfig

DEFAULT_PAYLOAD_PATH = Path(__file__).resolve().parent.parent / "sample_payload.json"


def get_runtime_client(region_name: str) -> Any:
    """Create a boto3 SageMaker Runtime client for inference calls."""
    import boto3

    return boto3.client("sagemaker-runtime", region_name=region_name)


def invoke_xgboost_endpoint(
    endpoint_name: str,
    payload: dict[str, Any] | list[Any],
    region_name: str = "us-east-1",
    runtime_client: Any | None = None,
) -> Any:
    """Step 4: Send a JSON payload to the SageMaker endpoint and return the prediction."""
    client = runtime_client or get_runtime_client(region_name)
    body = json.dumps(payload)

    response = client.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Accept="application/json",
        Body=body,
    )

    raw_body = response["Body"].read().decode("utf-8").strip()
    try:
        return json.loads(raw_body)
    except json.JSONDecodeError:
        return raw_body


def load_payload(
    payload_json: str | None = None,
    payload_file: str | Path | None = None,
) -> dict[str, Any] | list[Any]:
    """Load a JSON payload from an inline string, file path, or default sample file."""
    if payload_json:
        return json.loads(payload_json)
    target_path = Path(payload_file) if payload_file else DEFAULT_PAYLOAD_PATH
    with target_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    """CLI entry point for invoking the SageMaker endpoint and printing predictions."""
    parser = argparse.ArgumentParser(
        description="Send a JSON payload to a SageMaker XGBoost endpoint."
    )
    parser.add_argument(
        "--endpoint-name",
        default=DeploymentConfig.from_env().endpoint_name,
        help="Target SageMaker endpoint name.",
    )
    parser.add_argument(
        "--region",
        default=DeploymentConfig.from_env().aws_region,
        help="AWS region name.",
    )
    parser.add_argument(
        "--payload",
        help="Inline JSON payload string.",
    )
    parser.add_argument(
        "--payload-file",
        help="Path to a JSON payload file (defaults to sample_payload.json).",
    )
    args = parser.parse_args()

    payload = load_payload(payload_json=args.payload, payload_file=args.payload_file)
    prediction = invoke_xgboost_endpoint(
        endpoint_name=args.endpoint_name,
        payload=payload,
        region_name=args.region,
    )
    print(f"Prediction from '{args.endpoint_name}':")
    print(json.dumps(prediction, indent=2) if isinstance(prediction, (dict, list)) else prediction)


if __name__ == "__main__":
    main()
