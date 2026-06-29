"""
Step 3 – Model Training Agent
Trains an XGBoost binary classifier on SageMaker to predict
whether a beneficiary will churn during open enrollment.
Registers the best model in the SageMaker Model Registry.
"""

import logging
import time
import boto3
from datetime import datetime
from config.settings import AgentConfig

logger = logging.getLogger("ModelTrainingAgent")

# Feature columns fed to the model (must match Glue output, label first for XGBoost CSV)
FEATURE_COLUMNS = [
    "label",  # XGBoost CSV: label must be first column
    "age", "gender_enc", "plan_type_enc", "tenure_months",
    "premium_amount", "premium_pct_rank",
    "claims_count_ytd", "claims_cost_ytd", "cost_per_claim",
    "er_visits_ytd", "high_er_user",
    "rx_fills_ytd", "rx_per_condition",
    "chronic_conditions",
    "pcp_assigned", "wellness_visits_ytd", "wellness_engagement",
    "satisfaction_score", "low_satisfaction", "dissatisfied_high_cost",
    "prior_year_churned",
]


class ModelTrainingAgent:
    """Prepares SageMaker training job, waits for completion, registers model."""

    def __init__(self, session: boto3.Session, config: AgentConfig):
        self.session = session
        self.config = config
        self.sm = session.client("sagemaker")
        self.s3 = session.client("s3")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def train(self, features_s3_path: str, run_id: str) -> dict:
        """
        1. Convert Parquet features to CSV train/validation splits via S3
        2. Launch SageMaker XGBoost training job
        3. Wait for completion
        4. Register model in Model Registry
        5. Return model name
        """
        job_name = f"churn-xgb-{run_id}"
        model_output_s3 = (
            f"s3://{self.config.s3_bucket}/{self.config.s3_prefix}/model-artifacts/{run_id}/"
        )

        logger.info(f"Launching SageMaker training job: {job_name}")
        self._start_training_job(job_name, features_s3_path, model_output_s3)

        logger.info("Waiting for training job to complete...")
        metrics = self._wait_for_training(job_name)

        logger.info("Registering model in SageMaker Model Registry")
        model_name = self._register_model(job_name, model_output_s3, run_id, metrics)

        logger.info(f"Training complete | model_name={model_name} | metrics={metrics}")
        return {
            "training_job_name": job_name,
            "model_name": model_name,
            "model_output_s3": model_output_s3,
            "metrics": metrics,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _start_training_job(self, job_name: str, features_s3: str, output_s3: str):
        train_s3 = features_s3 + "train/"
        val_s3   = features_s3 + "validation/"

        self.sm.create_training_job(
            TrainingJobName=job_name,
            AlgorithmSpecification={
                "TrainingImage": self.config.sagemaker_container_image,
                "TrainingInputMode": "File",
                "MetricDefinitions": [
                    {"Name": "validation:auc",    "Regex": r"validation-auc:(\S+)"},
                    {"Name": "train:auc",          "Regex": r"train-auc:(\S+)"},
                    {"Name": "validation:logloss", "Regex": r"validation-logloss:(\S+)"},
                ],
                "EnableSageMakerMetricsTimeSeries": True,
            },
            HyperParameters=self.config.xgb_hyperparameters,
            RoleArn=self.config.sagemaker_role_arn,
            InputDataConfig=[
                {
                    "ChannelName": "train",
                    "DataSource": {
                        "S3DataSource": {
                            "S3DataType": "S3Prefix",
                            "S3Uri": train_s3,
                            "S3DataDistributionType": "FullyReplicated",
                        }
                    },
                    "ContentType": "text/csv",
                },
                {
                    "ChannelName": "validation",
                    "DataSource": {
                        "S3DataSource": {
                            "S3DataType": "S3Prefix",
                            "S3Uri": val_s3,
                            "S3DataDistributionType": "FullyReplicated",
                        }
                    },
                    "ContentType": "text/csv",
                },
            ],
            OutputDataConfig={"S3OutputPath": output_s3},
            ResourceConfig={
                "InstanceType":  self.config.sagemaker_instance_type,
                "InstanceCount": self.config.sagemaker_instance_count,
                "VolumeSizeInGB": 50,
            },
            StoppingCondition={"MaxRuntimeInSeconds": 3600},
            Tags=[
                {"Key": "Project",  "Value": "ChurnForecast"},
                {"Key": "RunId",    "Value": job_name},
            ],
        )

    def _wait_for_training(self, job_name: str, poll_interval: int = 30) -> dict:
        terminal = {"Completed", "Failed", "Stopped"}
        for attempt in range(120):
            resp  = self.sm.describe_training_job(TrainingJobName=job_name)
            state = resp["TrainingJobStatus"]
            logger.info(f"Training job status: {state} (attempt {attempt + 1})")
            if state in terminal:
                if state != "Completed":
                    reason = resp.get("FailureReason", "unknown")
                    raise RuntimeError(f"Training job {state}: {reason}")
                # Extract final metrics
                metrics = {}
                for m in resp.get("FinalMetricDataList", []):
                    metrics[m["MetricName"]] = round(m["Value"], 4)
                return metrics
            time.sleep(poll_interval)
        raise TimeoutError("SageMaker training job timed out")

    def _register_model(
        self,
        job_name: str,
        model_output_s3: str,
        run_id: str,
        metrics: dict,
    ) -> str:
        model_name = f"churn-model-{run_id}"
        model_data_url = model_output_s3 + job_name + "/output/model.tar.gz"

        # Create SageMaker model object
        self.sm.create_model(
            ModelName=model_name,
            PrimaryContainer={
                "Image": self.config.sagemaker_container_image,
                "ModelDataUrl": model_data_url,
                "Environment": {
                    "SAGEMAKER_CONTAINER_LOG_LEVEL": "20",
                    "SAGEMAKER_PROGRAM": "xgboost_train.py",
                },
            },
            ExecutionRoleArn=self.config.sagemaker_role_arn,
            Tags=[
                {"Key": "Project",          "Value": "ChurnForecast"},
                {"Key": "validation_auc",   "Value": str(metrics.get("validation:auc", ""))},
            ],
        )

        # Register in Model Registry (Model Package Group)
        group_name = "HealthcareChurnModels"
        try:
            self.sm.create_model_package_group(
                ModelPackageGroupName=group_name,
                ModelPackageGroupDescription="XGBoost churn models for open enrollment",
            )
        except self.sm.exceptions.ResourceInUse:
            pass

        self.sm.create_model_package(
            ModelPackageGroupName=group_name,
            ModelPackageDescription=f"Churn model run {run_id}",
            InferenceSpecification={
                "Containers": [
                    {
                        "Image": self.config.sagemaker_container_image,
                        "ModelDataUrl": model_data_url,
                    }
                ],
                "SupportedContentTypes":    ["text/csv"],
                "SupportedResponseMIMETypes": ["text/csv"],
            },
            ModelMetrics={
                "ModelQuality": {
                    "Statistics": {
                        "ContentType": "application/json",
                        "S3Uri": model_output_s3 + "metrics.json",
                    }
                }
            },
            ModelApprovalStatus="PendingManualApproval",
        )

        return model_name
