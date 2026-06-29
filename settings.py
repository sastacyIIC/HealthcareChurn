"""
Configuration settings for the Churn Forecast Agent.
Loads from environment variables or a local .env file.
"""

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass
class AgentConfig:
    # AWS
    aws_region: str = "us-east-1"
    aws_account_id: str = ""

    # S3
    s3_bucket: str = ""
    s3_prefix: str = "healthcare-churn"

    # Glue
    glue_database: str = "healthcare_enrollment"
    glue_raw_table: str = "enrollment_raw"
    glue_features_table: str = "enrollment_features"
    glue_job_name: str = "churn-feature-engineering"

    # Athena
    athena_output_bucket: str = ""
    athena_workgroup: str = "primary"

    # SageMaker
    sagemaker_role_arn: str = ""
    sagemaker_instance_type: str = "ml.m5.xlarge"
    sagemaker_instance_count: int = 1
    sagemaker_endpoint_name: str = "churn-forecast-endpoint"
    sagemaker_container_image: str = ""   # Auto-set per region

    # SNS
    sns_topic_arn: str = ""

    # Model hyper-parameters
    xgb_hyperparameters: dict = field(default_factory=lambda: {
        "max_depth": "6",
        "eta": "0.1",
        "subsample": "0.8",
        "colsample_bytree": "0.8",
        "num_round": "200",
        "eval_metric": "auc",
        "objective": "binary:logistic",
        "scale_pos_weight": "3",   # class imbalance adjustment
    })

    # Thresholds
    churn_probability_threshold: float = 0.5
    high_risk_threshold: float = 0.75


def load_config() -> AgentConfig:
    """Load config from environment variables."""
    region = os.getenv("AWS_REGION", "us-east-1")

    # Default SageMaker XGBoost container per region
    xgb_containers = {
        "us-east-1": "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.7-1",
        "us-west-2": "246618743249.dkr.ecr.us-west-2.amazonaws.com/sagemaker-xgboost:1.7-1",
        "eu-west-1": "141502667606.dkr.ecr.eu-west-1.amazonaws.com/sagemaker-xgboost:1.7-1",
    }

    return AgentConfig(
        aws_region=region,
        aws_account_id=os.getenv("AWS_ACCOUNT_ID", ""),
        s3_bucket=os.getenv("S3_BUCKET", "healthcare-churn-data"),
        athena_output_bucket=os.getenv("ATHENA_OUTPUT_BUCKET", "healthcare-churn-athena"),
        sagemaker_role_arn=os.getenv(
            "SAGEMAKER_ROLE_ARN",
            f"arn:aws:iam::{os.getenv('AWS_ACCOUNT_ID', '')}:role/SageMakerChurnRole"
        ),
        sns_topic_arn=os.getenv("SNS_TOPIC_ARN", ""),
        sagemaker_container_image=xgb_containers.get(region, xgb_containers["us-east-1"]),
    )
