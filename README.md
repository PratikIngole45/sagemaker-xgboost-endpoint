# Amazon SageMaker XGBoost Endpoint Deployment

A production-ready Python toolkit for deploying a trained **XGBoost** model artifact to an **Amazon SageMaker** real-time inference endpoint, invoking it with JSON payloads, and cleaning up AWS resources afterward.

---

## Architecture & Workflow

This project implements the complete SageMaker model deployment lifecycle:

1. **Create SageMaker Model** (`create_sagemaker_model`): Registers a SageMaker model from a training job's S3 artifact (`model.tar.gz`) and container image—either resolved automatically from a `TrainingJobName` via `describe_training_job` or provided explicitly.
2. **Configure Endpoint** (`create_endpoint_config`): Defines an endpoint configuration specifying the EC2 instance type (e.g., `ml.m5.large`), initial instance count, and production traffic variant.
3. **Deploy & Wait for Active** (`deploy_endpoint`): Launches the endpoint and polls `describe_endpoint` until its status transitions to `InService` (or raises an error on failure/timeout).
4. **Invoke Endpoint with JSON** (`invoke_xgboost_endpoint`): Sends an `application/json` payload to the `sagemaker-runtime` client and prints the parsed prediction.
5. **Clean Up Resources** (`cleanup_resources`): Idempotently deletes the endpoint, endpoint configuration, and model to prevent ongoing AWS charges.

---

## Project Structure

```text
Task11/
├── src/
│   ├── __init__.py
│   ├── config.py           # Environment-driven DeploymentConfig dataclass
│   ├── deploy.py           # Model creation, endpoint config, deployment, & cleanup CLI
│   └── invoke.py           # JSON inference client & CLI
├── tests/
│   └── test_deployment.py  # Unit tests covering all 5 lifecycle steps
├── sample_payload.json     # Example JSON inference payload
├── pyproject.toml          # Pytest configuration
├── requirements.txt        # Python dependencies
└── README.md
```

---

## Prerequisites

- **Python** 3.10+
- **AWS Credentials** configured via environment variables, `~/.aws/credentials`, or an IAM role with permissions for `sagemaker:DescribeTrainingJob`, `sagemaker:CreateModel`, `sagemaker:CreateEndpointConfig`, `sagemaker:CreateEndpoint`, `sagemaker:DescribeEndpoint`, `sagemaker:DeleteEndpoint`, `sagemaker:DeleteEndpointConfig`, `sagemaker:DeleteModel`, and `sagemaker:InvokeEndpoint`.
- An existing **SageMaker IAM Execution Role** (`SAGEMAKER_ROLE_ARN`).
- A trained XGBoost model artifact in S3 (or an existing SageMaker training job name).

### Installation

```bash
pip install -r requirements.txt
```

---

## Configuration

All settings can be configured via environment variables or overridden with CLI flags:

| Environment Variable | Default | Description |
| --- | --- | --- |
| `AWS_REGION` | `us-east-1` | Target AWS region |
| `SAGEMAKER_ROLE_ARN` | `arn:aws:iam::123456789012:role/SageMakerExecutionRole` | IAM role ARN for SageMaker |
| `SAGEMAKER_TRAINING_JOB_NAME` | `None` | Source training job name (auto-resolves artifact & image) |
| `SAGEMAKER_MODEL_DATA_URL` | `None` | Explicit S3 URI to `model.tar.gz` |
| `SAGEMAKER_XGBOOST_IMAGE_URI` | `None` | Explicit XGBoost ECR container image URI |
| `SAGEMAKER_MODEL_NAME` | `xgboost-model` | Name of the SageMaker model |
| `SAGEMAKER_ENDPOINT_CONFIG_NAME` | `xgboost-endpoint-config` | Name of the endpoint configuration |
| `SAGEMAKER_ENDPOINT_NAME` | `xgboost-endpoint` | Name of the deployed endpoint |
| `SAGEMAKER_INSTANCE_TYPE` | `ml.m5.large` | EC2 instance type for inference |
| `SAGEMAKER_INSTANCE_COUNT` | `1` | Initial number of inference instances |
| `SAGEMAKER_WAIT_TIMEOUT` | `900` | Max seconds to wait for `InService` status |
| `SAGEMAKER_POLL_INTERVAL` | `30` | Seconds between status checks |

---

## Usage

### 1. Deploy the Endpoint (Steps 1–3)

Using an existing SageMaker training job name:

```bash
python -m src.deploy --action deploy \
  --region us-east-1 \
  --role-arn arn:aws:iam::123456789012:role/SageMakerExecutionRole \
  --training-job-name my-xgboost-training-job \
  --endpoint-name xgboost-endpoint \
  --instance-type ml.m5.large
```

Or using an explicit S3 model artifact and ECR image URI:

```bash
python -m src.deploy --action deploy \
  --role-arn arn:aws:iam::123456789012:role/SageMakerExecutionRole \
  --model-data-url s3://my-bucket/models/xgboost/output/model.tar.gz \
  --image-uri 683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.7-1 \
  --endpoint-name xgboost-endpoint
```

### 2. Invoke the Endpoint (Step 4)

Using the included `sample_payload.json`:

```bash
python -m src.invoke --endpoint-name xgboost-endpoint --region us-east-1
```

Or pass an inline JSON payload:

```bash
python -m src.invoke \
  --endpoint-name xgboost-endpoint \
  --payload '{"instances": [{"features": [0.5, 1.2, -0.3, 4.1, 0.0, 2.7]}]}'
```

### 3. Clean Up Resources (Step 5)

Delete the endpoint, endpoint configuration, and model when finished:

```bash
python -m src.deploy --action cleanup --endpoint-name xgboost-endpoint
```

To delete only the endpoint while keeping the model and configuration for future re-deployment:

```bash
python -m src.deploy --action cleanup --endpoint-name xgboost-endpoint --keep-config --keep-model
```

---

## Running Tests

The test suite mocks AWS `boto3` clients so it runs locally without AWS credentials:

```bash
pytest -v
```

---

## Best Practices

- **Always clean up endpoints** after testing or batch usage—SageMaker real-time endpoints accrue hourly EC2 instance charges while `InService`.
- **Use least-privilege IAM roles** scoped to the specific S3 bucket and SageMaker resources required.
- **Pin container image versions** when deploying to production for reproducible inference behavior.
