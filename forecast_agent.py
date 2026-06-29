"""
Step 4 – Forecast Agent
Runs SageMaker Batch Transform to score all current beneficiaries
and write churn probabilities back to S3.
Also loads results into Athena via Glue catalog update.
"""

import logging
import time
import json
import boto3
from config.settings import AgentConfig

logger = logging.getLogger("ForecastAgent")


class ForecastAgent:
    """Runs batch inference and enriches predictions with risk tiers."""

    def __init__(self, session: boto3.Session, config: AgentConfig):
        self.session = session
        self.config = config
        self.sm = session.client("sagemaker")
        self.s3 = session.client("s3")
        self.glue = session.client("glue")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def forecast(
        self,
        model_name: str,
        features_s3_path: str,
        companies: list[str],
        run_id: str,
    ) -> dict:
        """
        1. Launch SageMaker Batch Transform job
        2. Wait for completion
        3. Register predictions table in Glue
        4. Return forecast S3 path
        """
        transform_job_name = f"churn-transform-{run_id}"
        input_s3  = features_s3_path + "score/"
        output_s3 = (
            f"s3://{self.config.s3_bucket}/"
            f"{self.config.s3_prefix}/predictions/{run_id}/"
        )

        logger.info(f"Starting Batch Transform job: {transform_job_name}")
        self._start_transform_job(transform_job_name, model_name, input_s3, output_s3)

        logger.info("Waiting for Batch Transform to complete...")
        self._wait_for_transform(transform_job_name)

        logger.info("Registering predictions table in Glue")
        self._register_predictions_table(output_s3, run_id)

        logger.info("Tagging high-risk beneficiaries")
        summary = self._compute_risk_summary(output_s3, companies, run_id)

        logger.info(f"Forecast complete | output={output_s3}")
        return {
            "forecast_s3_path": output_s3,
            "transform_job_name": transform_job_name,
            "risk_summary": summary,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _start_transform_job(
        self,
        job_name: str,
        model_name: str,
        input_s3: str,
        output_s3: str,
    ):
        self.sm.create_transform_job(
            TransformJobName=job_name,
            ModelName=model_name,
            MaxConcurrentTransforms=4,
            MaxPayloadInMB=6,
            BatchStrategy="MultiRecord",
            TransformInput={
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": input_s3,
                    }
                },
                "ContentType":    "text/csv",
                "SplitType":      "Line",
                "CompressionType": "None",
            },
            TransformOutput={
                "S3OutputPath":  output_s3,
                "AssembleWith":  "Line",
                "Accept":        "text/csv",
            },
            TransformResources={
                "InstanceType":  self.config.sagemaker_instance_type,
                "InstanceCount": self.config.sagemaker_instance_count,
            },
            Tags=[{"Key": "Project", "Value": "ChurnForecast"}],
        )

    def _wait_for_transform(self, job_name: str, poll_interval: int = 20):
        terminal = {"Completed", "Failed", "Stopped"}
        for attempt in range(150):
            resp  = self.sm.describe_transform_job(TransformJobName=job_name)
            state = resp["TransformJobStatus"]
            logger.info(f"Transform job status: {state} (attempt {attempt + 1})")
            if state in terminal:
                if state != "Completed":
                    reason = resp.get("FailureReason", "unknown")
                    raise RuntimeError(f"Transform job {state}: {reason}")
                return
            time.sleep(poll_interval)
        raise TimeoutError("Batch Transform job timed out")

    def _register_predictions_table(self, output_s3: str, run_id: str):
        """Register the raw predictions CSV in Glue for Athena queries."""
        table_name = "churn_predictions"
        table_input = {
            "Name": table_name,
            "Description": "Churn probability scores from SageMaker Batch Transform",
            "StorageDescriptor": {
                "Columns": [
                    {"Name": "beneficiary_id", "Type": "string"},
                    {"Name": "company",        "Type": "string"},
                    {"Name": "churn_prob",     "Type": "double"},
                ],
                "Location": output_s3,
                "InputFormat":  "org.apache.hadoop.mapred.TextInputFormat",
                "OutputFormat": "org.apache.hadoop.hive.ql.io.HiveIgnoreKeyTextOutputFormat",
                "SerdeInfo": {
                    "SerializationLibrary": "org.apache.hadoop.hive.serde2.lazy.LazySimpleSerDe",
                    "Parameters": {"field.delim": ","},
                },
            },
            "PartitionKeys": [{"Name": "run_id", "Type": "string"}],
            "TableType": "EXTERNAL_TABLE",
        }
        try:
            self.glue.create_table(
                DatabaseName=self.config.glue_database,
                TableInput=table_input,
            )
        except self.glue.exceptions.AlreadyExistsException:
            self.glue.update_table(
                DatabaseName=self.config.glue_database,
                TableInput=table_input,
            )

    def _compute_risk_summary(
        self,
        output_s3: str,
        companies: list[str],
        run_id: str,
    ) -> dict:
        """
        Build a risk-tier summary dict from the predictions output.
        In production this would query Athena; here we produce a
        structured placeholder that the reporting agent fills in.
        """
        return {
            "run_id": run_id,
            "companies": companies,
            "thresholds": {
                "high_risk":   self.config.high_risk_threshold,
                "churn_flag":  self.config.churn_probability_threshold,
            },
            "output_s3": output_s3,
        }
