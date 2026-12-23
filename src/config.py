"""Configuration management for SageMaker XGBoost endpoint deployment."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class DeploymentConfig:
    """Configuration values for deploying and invoking a SageMaker XGBoost model."""

    aws_region: str
    role_arn: str
    model_name: str
    endpoint_config_name: str
    endpoint_name: str
    instance_type: str = "ml.m5.large"
    initial_instance_count: int = 1
    variant_name: str = "AllTraffic"
    training_job_name: str | None = None
    model_data_url: str | None = None
    xgboost_image_uri: str | None = None
    wait_timeout_seconds: int = 900
    poll_interval_seconds: int = 30

    @classmethod
    def from_env(cls) -> "DeploymentConfig":
        """Load deployment configuration from environment variables with defaults."""
        return cls(
            aws_region=os.getenv("AWS_REGION", "us-east-1"),
            role_arn=os.getenv(
                "SAGEMAKER_ROLE_ARN",
                "arn:aws:iam::123456789012:role/SageMakerExecutionRole",
            ),
            model_name=os.getenv("SAGEMAKER_MODEL_NAME", "xgboost-model"),
            endpoint_config_name=os.getenv(
                "SAGEMAKER_ENDPOINT_CONFIG_NAME", "xgboost-endpoint-config"
            ),
            endpoint_name=os.getenv("SAGEMAKER_ENDPOINT_NAME", "xgboost-endpoint"),
            instance_type=os.getenv("SAGEMAKER_INSTANCE_TYPE", "ml.m5.large"),
            initial_instance_count=int(os.getenv("SAGEMAKER_INSTANCE_COUNT", "1")),
            variant_name=os.getenv("SAGEMAKER_VARIANT_NAME", "AllTraffic"),
            training_job_name=os.getenv("SAGEMAKER_TRAINING_JOB_NAME"),
            model_data_url=os.getenv("SAGEMAKER_MODEL_DATA_URL"),
            xgboost_image_uri=os.getenv("SAGEMAKER_XGBOOST_IMAGE_URI"),
            wait_timeout_seconds=int(os.getenv("SAGEMAKER_WAIT_TIMEOUT", "900")),
            poll_interval_seconds=int(os.getenv("SAGEMAKER_POLL_INTERVAL", "30")),
        )
