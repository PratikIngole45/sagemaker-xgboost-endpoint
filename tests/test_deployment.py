"""Unit tests for SageMaker XGBoost deployment, invocation, and cleanup."""

from __future__ import annotations

import io
import json
from unittest.mock import MagicMock, patch

import pytest

from src.config import DeploymentConfig
from src.deploy import (
    cleanup_resources,
    create_endpoint_config,
    create_sagemaker_model,
    deploy_endpoint,
    resolve_training_artifacts,
)
from src.invoke import invoke_xgboost_endpoint, load_payload


@pytest.fixture
def sample_config() -> DeploymentConfig:
    return DeploymentConfig(
        aws_region="us-east-1",
        role_arn="arn:aws:iam::123456789012:role/SageMakerRole",
        model_name="xgb-test-model",
        endpoint_config_name="xgb-test-config",
        endpoint_name="xgb-test-endpoint",
        instance_type="ml.m5.large",
        initial_instance_count=1,
        training_job_name="xgb-training-job-001",
        wait_timeout_seconds=10,
        poll_interval_seconds=0,
    )


def test_resolve_training_artifacts_from_job(sample_config: DeploymentConfig) -> None:
    client = MagicMock()
    client.describe_training_job.return_value = {
        "ModelArtifacts": {"S3ModelArtifacts": "s3://my-bucket/output/model.tar.gz"},
        "AlgorithmSpecification": {
            "TrainingImage": "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.7-1"
        },
    }

    model_url, image_uri = resolve_training_artifacts(sample_config, client)

    assert model_url == "s3://my-bucket/output/model.tar.gz"
    assert image_uri.endswith("sagemaker-xgboost:1.7-1")
    client.describe_training_job.assert_called_once_with(
        TrainingJobName="xgb-training-job-001"
    )


def test_resolve_training_artifacts_requires_source() -> None:
    config = DeploymentConfig(
        aws_region="us-east-1",
        role_arn="arn:aws:iam::123456789012:role/SageMakerRole",
        model_name="m",
        endpoint_config_name="c",
        endpoint_name="e",
    )
    with pytest.raises(ValueError, match="training_job_name"):
        resolve_training_artifacts(config, MagicMock())


def test_create_sagemaker_model(sample_config: DeploymentConfig) -> None:
    client = MagicMock()
    client.describe_training_job.return_value = {
        "ModelArtifacts": {"S3ModelArtifacts": "s3://bucket/model.tar.gz"},
        "AlgorithmSpecification": {"TrainingImage": "123.dkr.ecr.us-east-1.amazonaws.com/xgb:1.7-1"},
    }
    client.create_model.return_value = {
        "ModelArn": "arn:aws:sagemaker:us-east-1:123456789012:model/xgb-test-model"
    }

    arn = create_sagemaker_model(sample_config, client)

    assert arn.endswith("model/xgb-test-model")
    client.create_model.assert_called_once_with(
        ModelName="xgb-test-model",
        PrimaryContainer={
            "Image": "123.dkr.ecr.us-east-1.amazonaws.com/xgb:1.7-1",
            "ModelDataUrl": "s3://bucket/model.tar.gz",
        },
        ExecutionRoleArn="arn:aws:iam::123456789012:role/SageMakerRole",
    )


def test_create_endpoint_config(sample_config: DeploymentConfig) -> None:
    client = MagicMock()
    client.create_endpoint_config.return_value = {
        "EndpointConfigArn": "arn:aws:sagemaker:us-east-1:123456789012:endpoint-config/xgb-test-config"
    }

    arn = create_endpoint_config(sample_config, client)

    assert arn.endswith("endpoint-config/xgb-test-config")
    client.create_endpoint_config.assert_called_once_with(
        EndpointConfigName="xgb-test-config",
        ProductionVariants=[
            {
                "VariantName": "AllTraffic",
                "ModelName": "xgb-test-model",
                "InitialInstanceCount": 1,
                "InstanceType": "ml.m5.large",
                "InitialVariantWeight": 1.0,
            }
        ],
    )


def test_deploy_endpoint_waits_for_in_service(sample_config: DeploymentConfig) -> None:
    client = MagicMock()
    client.describe_endpoint.side_effect = [
        {"EndpointStatus": "Creating"},
        {"EndpointStatus": "InService", "EndpointName": "xgb-test-endpoint"},
    ]

    with patch("src.deploy.time.sleep"):
        result = deploy_endpoint(sample_config, client)

    assert result["EndpointStatus"] == "InService"
    client.create_endpoint.assert_called_once_with(
        EndpointName="xgb-test-endpoint",
        EndpointConfigName="xgb-test-config",
    )
    assert client.describe_endpoint.call_count == 2


def test_deploy_endpoint_raises_on_failure(sample_config: DeploymentConfig) -> None:
    client = MagicMock()
    client.describe_endpoint.return_value = {
        "EndpointStatus": "Failed",
        "FailureReason": "CapacityError",
    }

    with pytest.raises(RuntimeError, match="CapacityError"):
        deploy_endpoint(sample_config, client)


def test_invoke_xgboost_endpoint_sends_json_and_parses_response() -> None:
    runtime_client = MagicMock()
    runtime_client.invoke_endpoint.return_value = {
        "Body": io.BytesIO(json.dumps({"predictions": [{"score": 0.87}]}).encode("utf-8"))
    }
    payload = {"instances": [{"features": [0.5, 1.2, -0.3]}]}

    prediction = invoke_xgboost_endpoint(
        endpoint_name="xgb-test-endpoint",
        payload=payload,
        runtime_client=runtime_client,
    )

    assert prediction == {"predictions": [{"score": 0.87}]}
    runtime_client.invoke_endpoint.assert_called_once_with(
        EndpointName="xgb-test-endpoint",
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(payload),
    )


def test_load_default_sample_payload() -> None:
    payload = load_payload()
    assert "instances" in payload
    assert len(payload["instances"]) == 2


def test_cleanup_resources_deletes_all(sample_config: DeploymentConfig) -> None:
    client = MagicMock()

    results = cleanup_resources(sample_config, client)

    assert results == {
        "endpoint_deleted": True,
        "endpoint_config_deleted": True,
        "model_deleted": True,
    }
    client.delete_endpoint.assert_called_once_with(EndpointName="xgb-test-endpoint")
    client.delete_endpoint_config.assert_called_once_with(
        EndpointConfigName="xgb-test-config"
    )
    client.delete_model.assert_called_once_with(ModelName="xgb-test-model")


def test_cleanup_resources_handles_missing_endpoint(
    sample_config: DeploymentConfig,
) -> None:
    client = MagicMock()
    client.delete_endpoint.side_effect = Exception("Could not find endpoint")

    results = cleanup_resources(
        sample_config, client, delete_config=False, delete_model=False
    )

    assert results == {
        "endpoint_deleted": False,
        "endpoint_config_deleted": False,
        "model_deleted": False,
    }
