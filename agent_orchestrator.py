"""
Healthcare Beneficiary Churn Forecast Agent
Multi-step AWS agent using Bedrock Agents, S3, Glue, SageMaker, and Athena
"""

import json
import logging
import boto3
import time
from datetime import datetime
from config.settings import AgentConfig
from agents.data_ingestion_agent import DataIngestionAgent
from agents.feature_engineering_agent import FeatureEngineeringAgent
from agents.model_training_agent import ModelTrainingAgent
from agents.forecast_agent import ForecastAgent
from agents.reporting_agent import ReportingAgent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)
logger = logging.getLogger("ChurnForecastOrchestrator")


class ChurnForecastOrchestrator:
    """
    Multi-step agent orchestrator for healthcare beneficiary churn forecasting.

    Pipeline Steps:
        1. Data Ingestion     — Pull enrollment data from S3 / RDS via Glue
        2. Feature Engineering — Run Glue ETL transforms, store in S3/Athena
        3. Model Training     — Train XGBoost churn model on SageMaker
        4. Churn Forecasting  — Batch inference via SageMaker endpoint
        5. Reporting          — Write results to S3 and notify via SNS
    """

    def __init__(self, config: AgentConfig):
        self.config = config
        self.session = boto3.Session(region_name=config.aws_region)
        self.run_id = f"churn-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}"
        self.state: dict = {"run_id": self.run_id, "steps": {}}

        logger.info(f"Orchestrator initialized | run_id={self.run_id}")

    # ------------------------------------------------------------------
    # Step runners
    # ------------------------------------------------------------------

    def _run_step(self, name: str, agent, method: str, **kwargs):
        logger.info(f"{'='*60}")
        logger.info(f"STEP: {name}")
        logger.info(f"{'='*60}")
        start = time.time()
        try:
            result = getattr(agent, method)(**kwargs)
            elapsed = round(time.time() - start, 2)
            self.state["steps"][name] = {"status": "success", "elapsed_sec": elapsed, **result}
            logger.info(f"✓ {name} completed in {elapsed}s")
            return result
        except Exception as exc:
            elapsed = round(time.time() - start, 2)
            self.state["steps"][name] = {"status": "failed", "error": str(exc), "elapsed_sec": elapsed}
            logger.error(f"✗ {name} failed after {elapsed}s: {exc}")
            raise

    def run(self, companies: list[str], enrollment_year: int = 2024):
        """Execute the full churn forecast pipeline."""
        logger.info(f"Starting churn forecast pipeline for companies={companies}, year={enrollment_year}")

        # ── Step 1: Data Ingestion ──────────────────────────────────────
        ingestion_agent = DataIngestionAgent(self.session, self.config)
        ingestion_result = self._run_step(
            "data_ingestion",
            ingestion_agent,
            "ingest",
            companies=companies,
            enrollment_year=enrollment_year,
            run_id=self.run_id,
        )

        # ── Step 2: Feature Engineering ─────────────────────────────────
        feature_agent = FeatureEngineeringAgent(self.session, self.config)
        feature_result = self._run_step(
            "feature_engineering",
            feature_agent,
            "engineer",
            raw_s3_path=ingestion_result["raw_s3_path"],
            run_id=self.run_id,
        )

        # ── Step 3: Model Training ───────────────────────────────────────
        training_agent = ModelTrainingAgent(self.session, self.config)
        training_result = self._run_step(
            "model_training",
            training_agent,
            "train",
            features_s3_path=feature_result["features_s3_path"],
            run_id=self.run_id,
        )

        # ── Step 4: Churn Forecasting ────────────────────────────────────
        forecast_agent = ForecastAgent(self.session, self.config)
        forecast_result = self._run_step(
            "churn_forecasting",
            forecast_agent,
            "forecast",
            model_name=training_result["model_name"],
            features_s3_path=feature_result["features_s3_path"],
            companies=companies,
            run_id=self.run_id,
        )

        # ── Step 5: Reporting ────────────────────────────────────────────
        reporting_agent = ReportingAgent(self.session, self.config)
        report_result = self._run_step(
            "reporting",
            reporting_agent,
            "report",
            forecast_s3_path=forecast_result["forecast_s3_path"],
            companies=companies,
            enrollment_year=enrollment_year,
            run_id=self.run_id,
        )

        self.state["status"] = "complete"
        self.state["report_uri"] = report_result["report_s3_uri"]
        logger.info(f"\n{'='*60}")
        logger.info(f"Pipeline complete. Report → {report_result['report_s3_uri']}")
        logger.info(f"{'='*60}\n")
        return self.state


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

if __name__ == "__main__":
    from config.settings import load_config

    cfg = load_config()
    orchestrator = ChurnForecastOrchestrator(cfg)

    target_companies = [
        "UnitedHealth Group",
        "Humana",
        "CVS Health / Aetna",
        "Centene Corporation",
        "Molina Healthcare",
    ]

    final_state = orchestrator.run(companies=target_companies, enrollment_year=2024)
    print(json.dumps(final_state, indent=2, default=str))
