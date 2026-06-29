"""
Step 2 – Feature Engineering Agent
Runs an AWS Glue ETL job that transforms raw enrollment records
into a model-ready feature matrix stored in S3 (Parquet) and
catalogued in Athena for ad-hoc analysis.
"""

import logging
import time
import boto3
from config.settings import AgentConfig

logger = logging.getLogger("FeatureEngineeringAgent")


# Glue PySpark script stored inline and uploaded to S3
GLUE_SCRIPT = r'''
import sys
from pyspark.context import SparkContext
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from awsglue.context import GlueContext
from awsglue.job import Job
from awsglue.utils import getResolvedOptions

args = getResolvedOptions(sys.argv, ["JOB_NAME", "database", "raw_table",
                                     "features_table", "output_path"])

sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session
job = Job(glueContext)
job.init(args["JOB_NAME"], args)

# ── Load raw data ───────────────────────────────────────────────────────
df = glueContext.create_dynamic_frame.from_catalog(
    database=args["database"],
    table_name=args["raw_table"],
    transformation_ctx="raw_source",
).toDF()

# ── Derived features ────────────────────────────────────────────────────
df = (
    df
    # Cost per claim ratio
    .withColumn("cost_per_claim",
        F.when(F.col("claims_count_ytd") > 0,
               F.col("claims_cost_ytd") / F.col("claims_count_ytd")
        ).otherwise(0.0)
    )

    # ER utilization flag
    .withColumn("high_er_user", (F.col("er_visits_ytd") >= 3).cast("int"))

    # Medication adherence proxy (fills per chronic condition)
    .withColumn("rx_per_condition",
        F.when(F.col("chronic_conditions") > 0,
               F.col("rx_fills_ytd") / F.col("chronic_conditions")
        ).otherwise(F.col("rx_fills_ytd").cast("double"))
    )

    # Tenure in months approximation
    .withColumn("tenure_months",
        F.months_between(
            F.coalesce(F.col("disenrollment_date"), F.current_date()),
            F.col("enrollment_date")
        ).cast("int")
    )

    # Wellness engagement score (normalised 0-1)
    .withColumn("wellness_engagement",
        F.least(F.col("wellness_visits_ytd") / F.lit(4.0), F.lit(1.0))
    )

    # Age band
    .withColumn("age_band",
        F.when(F.col("age") < 26, "18-25")
         .when(F.col("age") < 40, "26-39")
         .when(F.col("age") < 55, "40-54")
         .when(F.col("age") < 65, "55-64")
         .otherwise("65+")
    )

    # Premium affordability proxy (percentile within plan_type)
    .withColumn("premium_pct_rank",
        F.percent_rank().over(
            Window.partitionBy("company", "plan_type").orderBy("premium_amount")
        )
    )

    # Satisfaction low flag
    .withColumn("low_satisfaction", (F.col("satisfaction_score") < 5.0).cast("int"))

    # Interaction: low satisfaction + high cost
    .withColumn("dissatisfied_high_cost",
        (F.col("low_satisfaction") == 1) & (F.col("claims_cost_ytd") > 5000)
    ).withColumn("dissatisfied_high_cost", F.col("dissatisfied_high_cost").cast("int"))

    # Encode categorical
    .withColumn("plan_type_enc",
        F.when(F.col("plan_type") == "HMO",  0)
         .when(F.col("plan_type") == "PPO",  1)
         .when(F.col("plan_type") == "EPO",  2)
         .when(F.col("plan_type") == "HDHP", 3)
         .otherwise(-1)
    )
    .withColumn("gender_enc",
        F.when(F.col("gender") == "M", 0)
         .when(F.col("gender") == "F", 1)
         .otherwise(-1)
    )

    # Label (target)
    .withColumn("label", F.col("churned").cast("int"))
)

# Select final feature columns
feature_cols = [
    "beneficiary_id", "company", "open_enrollment_year",
    # Demographics
    "age", "gender_enc", "state",
    # Plan
    "plan_type_enc", "tenure_months", "premium_amount", "premium_pct_rank",
    # Utilisation
    "claims_count_ytd", "claims_cost_ytd", "cost_per_claim",
    "er_visits_ytd", "high_er_user",
    "rx_fills_ytd", "rx_per_condition",
    # Health complexity
    "chronic_conditions",
    # Engagement
    "pcp_assigned", "wellness_visits_ytd", "wellness_engagement",
    # Satisfaction
    "satisfaction_score", "low_satisfaction", "dissatisfied_high_cost",
    # History
    "prior_year_churned",
    # Interactions
    "age_band",
    # Label
    "label",
]

features_df = df.select(*feature_cols).dropna(subset=["label"])

# ── Write Parquet partitioned by company ───────────────────────────────
features_df.write.mode("overwrite").partitionBy("company").parquet(args["output_path"])

# ── Register in Glue catalog ───────────────────────────────────────────
from awsglue.dynamicframe import DynamicFrame
features_dyf = DynamicFrame.fromDF(features_df, glueContext, "features")
glueContext.write_dynamic_frame.from_catalog(
    frame=features_dyf,
    database=args["database"],
    table_name=args["features_table"],
    transformation_ctx="features_sink",
)

job.commit()
'''


class FeatureEngineeringAgent:
    """Uploads Glue script to S3, creates/updates Glue job, runs it, waits."""

    def __init__(self, session: boto3.Session, config: AgentConfig):
        self.session = session
        self.config = config
        self.s3 = session.client("s3")
        self.glue = session.client("glue")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def engineer(self, raw_s3_path: str, run_id: str) -> dict:
        script_key = f"{self.config.s3_prefix}/glue-scripts/feature_engineering.py"
        features_s3_path = (
            f"s3://{self.config.s3_bucket}/{self.config.s3_prefix}/features/{run_id}/"
        )

        logger.info("Uploading Glue ETL script to S3")
        self._upload_script(script_key)

        logger.info("Creating / updating Glue job")
        self._upsert_glue_job(script_key)

        logger.info(f"Starting Glue job: {self.config.glue_job_name}")
        job_run_id = self._start_glue_job(features_s3_path)

        logger.info(f"Waiting for Glue job run: {job_run_id}")
        self._wait_for_job(job_run_id)

        logger.info(f"Feature engineering complete | output={features_s3_path}")
        return {
            "features_s3_path": features_s3_path,
            "glue_job_name": self.config.glue_job_name,
            "glue_job_run_id": job_run_id,
            "features_table": self.config.glue_features_table,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _upload_script(self, key: str):
        self.s3.put_object(
            Bucket=self.config.s3_bucket,
            Key=key,
            Body=GLUE_SCRIPT.encode("utf-8"),
            ContentType="text/x-python",
        )

    def _upsert_glue_job(self, script_key: str):
        job_args = {
            "Name": self.config.glue_job_name,
            "Role": self.config.sagemaker_role_arn,
            "Command": {
                "Name": "glueetl",
                "ScriptLocation": f"s3://{self.config.s3_bucket}/{script_key}",
                "PythonVersion": "3",
            },
            "DefaultArguments": {
                "--database":       self.config.glue_database,
                "--raw_table":      self.config.glue_raw_table,
                "--features_table": self.config.glue_features_table,
                "--job-language":   "python",
                "--enable-metrics": "",
            },
            "GlueVersion": "4.0",
            "WorkerType": "G.1X",
            "NumberOfWorkers": 5,
            "Timeout": 60,  # minutes
        }
        try:
            self.glue.create_job(**job_args)
        except self.glue.exceptions.AlreadyExistsException:
            update_args = {k: v for k, v in job_args.items() if k != "Name"}
            self.glue.update_job(JobName=self.config.glue_job_name, JobUpdate=update_args)

    def _start_glue_job(self, output_path: str) -> str:
        resp = self.glue.start_job_run(
            JobName=self.config.glue_job_name,
            Arguments={"--output_path": output_path},
        )
        return resp["JobRunId"]

    def _wait_for_job(self, job_run_id: str, poll_interval: int = 20):
        terminal = {"SUCCEEDED", "FAILED", "ERROR", "TIMEOUT", "STOPPED"}
        for attempt in range(90):
            resp = self.glue.get_job_run(
                JobName=self.config.glue_job_name,
                RunId=job_run_id,
            )
            state = resp["JobRun"]["JobRunState"]
            logger.info(f"Glue job state: {state} (attempt {attempt + 1})")
            if state in terminal:
                if state != "SUCCEEDED":
                    msg = resp["JobRun"].get("ErrorMessage", "unknown error")
                    raise RuntimeError(f"Glue job failed [{state}]: {msg}")
                return
            time.sleep(poll_interval)
        raise TimeoutError("Glue job did not complete within the allotted time")
