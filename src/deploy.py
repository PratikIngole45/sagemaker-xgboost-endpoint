"""Deploy and manage an XGBoost model on Amazon SageMaker."""

from __future__ import annotations

import argparse
import logging
import time
from typing import Any

from src.config import DeploymentConfig

logger = logging.getLogger(__name__)


def get_sagemaker_client(region_name: str) -> Any:
    """Create a boto3 SageMaker client for the target AWS region."""
    import boto3

    return boto3.client("sagemaker", region_name=region_name)


def resolve_training_artifacts(
    config: DeploymentConfig,
    sagemaker_client: Any | None = None,
) -> tuple[str, str]:
    """Resolve the S3 model artifact URI and XGBoost container image URI.

    Uses explicit values from ``config`` when provided, or queries an existing
    SageMaker training job via ``describe_training_job``.
    """
    model_data_url = config.model_data_url
    image_uri = config.xgboost_image_uri

    if model_data_url and image_uri:
        return model_data_url, image_uri

    if not config.training_job_name:
        raise ValueError(
            "Provide either both model_data_url and xgboost_image_uri, "
            "or training_job_name to look up artifacts automatically."
        )

    client = sagemaker_client or get_sagemaker_client(config.aws_region)
    job = client.describe_training_job(TrainingJobName=config.training_job_name)

    resolved_model_url = model_data_url or job["ModelArtifacts"]["S3ModelArtifacts"]
    resolved_image_uri = image_uri or job["AlgorithmSpecification"]["TrainingImage"]
    return resolved_model_url, resolved_image_uri


def create_sagemaker_model(
    config: DeploymentConfig,
    sagemaker_client: Any | None = None,
) -> str:
    """Step 1: Create a SageMaker model from the training job artifact."""
    client = sagemaker_client or get_sagemaker_client(config.aws_region)
    model_data_url, image_uri = resolve_training_artifacts(config, client)

    logger.info(
        "Creating SageMaker model '%s' from artifact '%s'",
        config.model_name,
        model_data_url,
    )
    response = client.create_model(
        ModelName=config.model_name,
        PrimaryContainer={
            "Image": image_uri,
            "ModelDataUrl": model_data_url,
        },
        ExecutionRoleArn=config.role_arn,
    )
    return response["ModelArn"]


def create_endpoint_config(
    config: DeploymentConfig,
    sagemaker_client: Any | None = None,
) -> str:
    """Step 2: Configure a SageMaker endpoint configuration with instance settings."""
    client = sagemaker_client or get_sagemaker_client(config.aws_region)

    logger.info(
        "Creating endpoint configuration '%s' (instance_type=%s, count=%d)",
        config.endpoint_config_name,
        config.instance_type,
        config.initial_instance_count,
    )
    response = client.create_endpoint_config(
        EndpointConfigName=config.endpoint_config_name,
        ProductionVariants=[
            {
                "VariantName": config.variant_name,
                "ModelName": config.model_name,
                "InitialInstanceCount": config.initial_instance_count,
                "InstanceType": config.instance_type,
                "InitialVariantWeight": 1.0,
            }
        ],
    )
    return response["EndpointConfigArn"]


def wait_for_endpoint_active(
    endpoint_name: str,
    sagemaker_client: Any,
    timeout_seconds: int = 900,
    poll_interval_seconds: int = 30,
) -> dict[str, Any]:
    """Poll SageMaker until the endpoint reaches InService or fails."""
    deadline = time.monotonic() + timeout_seconds

    while True:
        description = sagemaker_client.describe_endpoint(EndpointName=endpoint_name)
        status = description["EndpointStatus"]
        logger.info("Endpoint '%s' status: %s", endpoint_name, status)

        if status == "InService":
            return description
        if status == "Failed":
            reason = description.get("FailureReason", "Unknown failure")
            raise RuntimeError(
                f"SageMaker endpoint '{endpoint_name}' failed to deploy: {reason}"
            )
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out after {timeout_seconds}s waiting for endpoint "
                f"'{endpoint_name}' (last status: {status})"
            )

        time.sleep(poll_interval_seconds)


def deploy_endpoint(
    config: DeploymentConfig,
    sagemaker_client: Any | None = None,
) -> dict[str, Any]:
    """Step 3: Deploy the SageMaker endpoint and wait for it to become active."""
    client = sagemaker_client or get_sagemaker_client(config.aws_region)

    logger.info(
        "Deploying endpoint '%s' using configuration '%s'",
        config.endpoint_name,
        config.endpoint_config_name,
    )
    client.create_endpoint(
        EndpointName=config.endpoint_name,
        EndpointConfigName=config.endpoint_config_name,
    )
    return wait_for_endpoint_active(
        endpoint_name=config.endpoint_name,
        sagemaker_client=client,
        timeout_seconds=config.wait_timeout_seconds,
        poll_interval_seconds=config.poll_interval_seconds,
    )


def _delete_if_exists(delete_fn: Any, resource_label: str, **kwargs: Any) -> bool:
    """Invoke a SageMaker delete operation, ignoring NotFound errors."""
    try:
        delete_fn(**kwargs)
        logger.info("Deleted %s", resource_label)
        return True
    except Exception as exc:
        error_code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
        message = str(exc)
        if error_code == "ValidationException" or "Could not find" in message:
            logger.info("%s already deleted or not found", resource_label)
            return False
        raise


def cleanup_resources(
    config: DeploymentConfig,
    sagemaker_client: Any | None = None,
    delete_config: bool = True,
    delete_model: bool = True,
) -> dict[str, bool]:
    """Step 5: Clean up SageMaker resources by deleting the endpoint (and config/model)."""
    client = sagemaker_client or get_sagemaker_client(config.aws_region)

    results = {
        "endpoint_deleted": _delete_if_exists(
            client.delete_endpoint,
            f"endpoint '{config.endpoint_name}'",
            EndpointName=config.endpoint_name,
        ),
        "endpoint_config_deleted": False,
        "model_deleted": False,
    }

    if delete_config:
        results["endpoint_config_deleted"] = _delete_if_exists(
            client.delete_endpoint_config,
            f"endpoint config '{config.endpoint_config_name}'",
            EndpointConfigName=config.endpoint_config_name,
        )

    if delete_model:
        results["model_deleted"] = _delete_if_exists(
            client.delete_model,
            f"model '{config.model_name}'",
            ModelName=config.model_name,
        )

    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deploy or clean up an XGBoost SageMaker endpoint."
    )
    parser.add_argument(
        "--action",
        choices=["deploy", "cleanup"],
        default="deploy",
        help="Action to perform: deploy (Steps 1-3) or cleanup (Step 5).",
    )
    parser.add_argument("--region", help="AWS region (overrides AWS_REGION).")
    parser.add_argument("--role-arn", help="SageMaker IAM execution role ARN.")
    parser.add_argument("--training-job-name", help="Source SageMaker training job name.")
    parser.add_argument("--model-data-url", help="S3 URI to model.tar.gz artifact.")
    parser.add_argument("--image-uri", help="XGBoost container image URI.")
    parser.add_argument("--model-name", help="SageMaker model name.")
    parser.add_argument("--endpoint-config-name", help="SageMaker endpoint config name.")
    parser.add_argument("--endpoint-name", help="SageMaker endpoint name.")
    parser.add_argument("--instance-type", help="EC2 instance type (e.g. ml.m5.large).")
    parser.add_argument("--instance-count", type=int, help="Initial instance count.")
    parser.add_argument(
        "--keep-config",
        action="store_true",
        help="During cleanup, keep the endpoint configuration.",
    )
    parser.add_argument(
        "--keep-model",
        action="store_true",
        help="During cleanup, keep the SageMaker model.",
    )
    return parser


def _config_from_args(args: argparse.Namespace) -> DeploymentConfig:
    base = DeploymentConfig.from_env()
    return DeploymentConfig(
        aws_region=args.region or base.aws_region,
        role_arn=args.role_arn or base.role_arn,
        model_name=args.model_name or base.model_name,
        endpoint_config_name=args.endpoint_config_name or base.endpoint_config_name,
        endpoint_name=args.endpoint_name or base.endpoint_name,
        instance_type=args.instance_type or base.instance_type,
        initial_instance_count=args.instance_count or base.initial_instance_count,
        variant_name=base.variant_name,
        training_job_name=args.training_job_name or base.training_job_name,
        model_data_url=args.model_data_url or base.model_data_url,
        xgboost_image_uri=args.image_uri or base.xgboost_image_uri,
        wait_timeout_seconds=base.wait_timeout_seconds,
        poll_interval_seconds=base.poll_interval_seconds,
    )


def main() -> None:
    """CLI entry point for SageMaker XGBoost deployment and cleanup."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    args = _build_parser().parse_args()
    config = _config_from_args(args)

    if args.action == "deploy":
        create_sagemaker_model(config)
        create_endpoint_config(config)
        description = deploy_endpoint(config)
        print(f"Endpoint '{config.endpoint_name}' is {description['EndpointStatus']}.")
    elif args.action == "cleanup":
        results = cleanup_resources(
            config,
            delete_config=not args.keep_config,
            delete_model=not args.keep_model,
        )
        print(f"Cleanup complete: {results}")


if __name__ == "__main__":
    main()
