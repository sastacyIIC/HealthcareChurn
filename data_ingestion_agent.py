"""
Step 1 – Data Ingestion Agent
Pulls beneficiary enrollment data from S3 source buckets and
registers it in the AWS Glue Data Catalog for downstream processing.
"""

import json
import logging
import boto3
import time
from datetime import datetime
from config.settings import AgentConfig

logger = logging.getLogger("DataIngestionAgent")


# Schema expected for raw enrollment data
ENROLLMENT_SCHEMA = {
    "beneficiary_id":       "string",
    "company":              "string",
    "plan_id":              "string",
    "plan_type":            "string",       # HMO, PPO, EPO, HDHP
    "enrollment_date":      "date",
    "disenrollment_date":   "date",         # null if still enrolled
    "open_enrollment_year": "int",
    "age":                  "int",
    "gender":               "string",
    "state":                "string",
    "zip_code":             "string",
    "premium_amount":       "double",
    "claims_count_ytd":     "int",
    "claims_cost_ytd":      "double",
    "er_visits_ytd":        "int",
    "rx_fills_ytd":         "int",
    "chronic_conditions":   "int",          # count of ICD-10 chronic flags
    "pcp_assigned":         "boolean",
    "wellness_visits_ytd":  "int",
    "satisfaction_score":   "double",       # CAHPS proxy 0-10
    "prior_year_churned":   "boolean",
    "churned":              "boolean",      # label: did they leave during open enrollment?
}


class DataIngestionAgent:
    """Ingests raw enrollment data into S3 and registers Glue catalog."""

    def __init__(self, session: boto3.Session, config: AgentConfig):
        self.session = session
        self.config = config
        self.s3 = session.client("s3")
        self.glue = session.client("glue")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def ingest(self, companies: list[str], enrollment_year: int, run_id: str) -> dict:
        """
        Orchestrate ingestion:
          1. Validate source data partitions exist in S3
          2. Register / update Glue database and table
          3. Run Glue crawler to refresh partitions
          4. Return S3 path for downstream steps
        """
        raw_s3_path = (
            f"s3://{self.config.s3_bucket}/"
            f"{self.config.s3_prefix}/raw/year={enrollment_year}/"
        )

        logger.info(f"Validating source data at {raw_s3_path}")
        self._validate_source_partitions(companies, enrollment_year)

        logger.info("Ensuring Glue database exists")
        self._ensure_glue_database()

        logger.info("Registering Glue table")
        self._register_glue_table(enrollment_year, raw_s3_path)

        logger.info("Triggering Glue crawler")
        crawler_name = self._run_glue_crawler(enrollment_year)

        self._wait_for_crawler(crawler_name)

        record_count = self._get_estimated_record_count(enrollment_year)

        logger.info(f"Ingestion complete | records≈{record_count:,} | path={raw_s3_path}")
        return {
            "raw_s3_path": raw_s3_path,
            "glue_database": self.config.glue_database,
            "glue_table": self.config.glue_raw_table,
            "enrollment_year": enrollment_year,
            "companies": companies,
            "estimated_records": record_count,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _validate_source_partitions(self, companies: list[str], year: int):
        """Check that at least one object exists per company partition."""
        missing = []
        for company in companies:
            prefix = (
                f"{self.config.s3_prefix}/raw/year={year}/"
                f"company={company.replace(' ', '_').replace('/', '-')}/"
            )
            resp = self.s3.list_objects_v2(
                Bucket=self.config.s3_bucket,
                Prefix=prefix,
                MaxKeys=1,
            )
            if resp.get("KeyCount", 0) == 0:
                missing.append(company)

        if missing:
            # In a real agent we'd trigger a data pull from source systems.
            # Here we log a warning but continue — demo mode.
            logger.warning(
                f"Source partitions missing for: {missing}. "
                "In production, trigger the upstream ETL pipeline."
            )

    def _ensure_glue_database(self):
        """Create Glue database if it doesn't exist."""
        try:
            self.glue.create_database(
                DatabaseInput={
                    "Name": self.config.glue_database,
                    "Description": "Healthcare beneficiary enrollment and churn data",
                }
            )
            logger.info(f"Created Glue database: {self.config.glue_database}")
        except self.glue.exceptions.AlreadyExistsException:
            logger.info(f"Glue database already exists: {self.config.glue_database}")

    def _register_glue_table(self, year: int, s3_location: str):
        """Create or update the raw enrollment table in Glue."""
        columns = [
            {"Name": k, "Type": v}
            for k, v in ENROLLMENT_SCHEMA.items()
            if k not in ("open_enrollment_year", "company")  # these are partition keys
        ]
        partition_keys = [
            {"Name": "open_enrollment_year", "Type": "int"},
            {"Name": "company",              "Type": "string"},
        ]

        table_input = {
            "Name": self.config.glue_raw_table,
            "Description": "Raw healthcare beneficiary enrollment records",
            "StorageDescriptor": {
                "Columns": columns,
                "Location": s3_location,
                "InputFormat":  "org.apache.hadoop.mapred.TextInputFormat",
                "OutputFormat": "org.apache.hadoop.hive.ql.io.HiveIgnoreKeyTextOutputFormat",
                "SerdeInfo": {
                    "SerializationLibrary": "org.apache.hadoop.hive.serde2.lazy.LazySimpleSerDe",
                    "Parameters": {"field.delim": ",", "skip.header.line.count": "1"},
                },
                "Compressed": False,
            },
            "PartitionKeys": partition_keys,
            "TableType": "EXTERNAL_TABLE",
            "Parameters": {"classification": "csv"},
        }

        try:
            self.glue.create_table(
                DatabaseName=self.config.glue_database,
                TableInput=table_input,
            )
            logger.info(f"Created Glue table: {self.config.glue_raw_table}")
        except self.glue.exceptions.AlreadyExistsException:
            self.glue.update_table(
                DatabaseName=self.config.glue_database,
                TableInput=table_input,
            )
            logger.info(f"Updated Glue table: {self.config.glue_raw_table}")

    def _run_glue_crawler(self, year: int) -> str:
        """Create and start a Glue crawler for the raw data partition."""
        crawler_name = f"churn-raw-crawler-{year}"
        try:
            self.glue.create_crawler(
                Name=crawler_name,
                Role=self.config.sagemaker_role_arn,   # reuse IAM role
                DatabaseName=self.config.glue_database,
                Targets={
                    "S3Targets": [
                        {
                            "Path": (
                                f"s3://{self.config.s3_bucket}/"
                                f"{self.config.s3_prefix}/raw/year={year}/"
                            )
                        }
                    ]
                },
                SchemaChangePolicy={
                    "UpdateBehavior": "UPDATE_IN_DATABASE",
                    "DeleteBehavior": "LOG",
                },
            )
        except self.glue.exceptions.AlreadyExistsException:
            pass

        self.glue.start_crawler(Name=crawler_name)
        logger.info(f"Glue crawler started: {crawler_name}")
        return crawler_name

    def _wait_for_crawler(self, crawler_name: str, poll_interval: int = 15):
        """Poll until the Glue crawler finishes."""
        terminal_states = {"READY", "FAILED", "STOPPING"}
        for attempt in range(40):
            resp = self.glue.get_crawler(Name=crawler_name)
            state = resp["Crawler"]["State"]
            logger.info(f"Crawler state: {state} (attempt {attempt + 1})")
            if state in terminal_states:
                if state != "READY":
                    raise RuntimeError(f"Glue crawler ended with state: {state}")
                return
            time.sleep(poll_interval)
        raise TimeoutError(f"Glue crawler {crawler_name} did not finish in time")

    def _get_estimated_record_count(self, year: int) -> int:
        """Return row count estimate via Glue table stats (if available)."""
        try:
            resp = self.glue.get_table(
                DatabaseName=self.config.glue_database,
                Name=self.config.glue_raw_table,
            )
            params = resp["Table"].get("Parameters", {})
            return int(params.get("recordCount", 0))
        except Exception:
            return 0
