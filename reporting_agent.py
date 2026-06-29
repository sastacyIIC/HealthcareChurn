"""
Step 5 – Reporting Agent
Queries the Athena predictions table to compute per-company churn
summaries, writes a JSON + HTML report to S3, and notifies
stakeholders via SNS.
"""

import json
import logging
import time
import boto3
from datetime import datetime
from config.settings import AgentConfig

logger = logging.getLogger("ReportingAgent")


# Athena SQL that joins features + predictions and computes summary stats
CHURN_SUMMARY_SQL = """
WITH scored AS (
    SELECT
        f.beneficiary_id,
        f.company,
        f.plan_type_enc,
        f.age,
        f.chronic_conditions,
        f.premium_amount,
        f.satisfaction_score,
        f.tenure_months,
        CAST(p.churn_prob AS DOUBLE) AS churn_prob,
        CASE
            WHEN CAST(p.churn_prob AS DOUBLE) >= {high_risk} THEN 'HIGH'
            WHEN CAST(p.churn_prob AS DOUBLE) >= {churn_flag} THEN 'MEDIUM'
            ELSE 'LOW'
        END AS risk_tier,
        CAST(p.churn_prob AS DOUBLE) >= {churn_flag} AS predicted_churn
    FROM "{database}"."{features_table}" f
    JOIN "{database}".churn_predictions p
      ON f.beneficiary_id = p.beneficiary_id
     AND p.run_id = '{run_id}'
),
summary AS (
    SELECT
        company,
        COUNT(*)                                            AS total_beneficiaries,
        SUM(CASE WHEN predicted_churn THEN 1 ELSE 0 END)   AS predicted_churn_count,
        ROUND(AVG(churn_prob) * 100, 2)                    AS avg_churn_prob_pct,
        ROUND(
            SUM(CASE WHEN predicted_churn THEN 1 ELSE 0 END) * 1.0 / COUNT(*) * 100,
            2
        )                                                   AS churn_rate_pct,
        SUM(CASE WHEN risk_tier = 'HIGH'   THEN 1 ELSE 0 END) AS high_risk_count,
        SUM(CASE WHEN risk_tier = 'MEDIUM' THEN 1 ELSE 0 END) AS medium_risk_count,
        SUM(CASE WHEN risk_tier = 'LOW'    THEN 1 ELSE 0 END) AS low_risk_count,
        ROUND(AVG(satisfaction_score), 2)                  AS avg_satisfaction,
        ROUND(AVG(premium_amount), 2)                      AS avg_premium,
        ROUND(AVG(tenure_months), 1)                       AS avg_tenure_months
    FROM scored
    GROUP BY company
)
SELECT * FROM summary ORDER BY churn_rate_pct DESC;
"""


class ReportingAgent:
    """Queries Athena, builds report, uploads to S3, notifies via SNS."""

    def __init__(self, session: boto3.Session, config: AgentConfig):
        self.session = session
        self.config = config
        self.athena = session.client("athena")
        self.s3 = session.client("s3")
        self.sns = session.client("sns") if config.sns_topic_arn else None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def report(
        self,
        forecast_s3_path: str,
        companies: list[str],
        enrollment_year: int,
        run_id: str,
    ) -> dict:
        """Generate report and notify stakeholders."""
        logger.info("Running Athena summary query")
        summary_rows = self._run_athena_summary(run_id)

        logger.info("Building report payload")
        report = self._build_report(summary_rows, companies, enrollment_year, run_id)

        logger.info("Uploading JSON report to S3")
        json_uri = self._upload_json_report(report, run_id)

        logger.info("Uploading HTML report to S3")
        html_uri = self._upload_html_report(report, run_id)

        if self.sns and self.config.sns_topic_arn:
            logger.info("Sending SNS notification")
            self._send_notification(report, json_uri, run_id)

        logger.info(f"Report available at: {html_uri}")
        return {
            "report_s3_uri": html_uri,
            "json_s3_uri": json_uri,
            "summary": report["company_summaries"],
        }

    # ------------------------------------------------------------------
    # Athena
    # ------------------------------------------------------------------

    def _run_athena_summary(self, run_id: str) -> list[dict]:
        sql = CHURN_SUMMARY_SQL.format(
            database=self.config.glue_database,
            features_table=self.config.glue_features_table,
            run_id=run_id,
            high_risk=self.config.high_risk_threshold,
            churn_flag=self.config.churn_probability_threshold,
        )
        query_id = self._start_athena_query(sql)
        self._wait_for_athena_query(query_id)
        return self._fetch_athena_results(query_id)

    def _start_athena_query(self, sql: str) -> str:
        resp = self.athena.start_query_execution(
            QueryString=sql,
            QueryExecutionContext={"Database": self.config.glue_database},
            ResultConfiguration={
                "OutputLocation": (
                    f"s3://{self.config.athena_output_bucket}/athena-results/"
                )
            },
            WorkGroup=self.config.athena_workgroup,
        )
        return resp["QueryExecutionId"]

    def _wait_for_athena_query(self, query_id: str, poll_interval: int = 5):
        terminal = {"SUCCEEDED", "FAILED", "CANCELLED"}
        for _ in range(120):
            resp  = self.athena.get_query_execution(QueryExecutionId=query_id)
            state = resp["QueryExecution"]["Status"]["State"]
            logger.info(f"Athena query state: {state}")
            if state in terminal:
                if state != "SUCCEEDED":
                    reason = (
                        resp["QueryExecution"]["Status"].get("StateChangeReason", "unknown")
                    )
                    raise RuntimeError(f"Athena query {state}: {reason}")
                return
            time.sleep(poll_interval)
        raise TimeoutError("Athena query timed out")

    def _fetch_athena_results(self, query_id: str) -> list[dict]:
        paginator = self.athena.get_paginator("get_query_results")
        rows = []
        headers = None
        for page in paginator.paginate(QueryExecutionId=query_id):
            for i, row in enumerate(page["ResultSet"]["Rows"]):
                values = [c.get("VarCharValue", "") for c in row["Data"]]
                if headers is None:
                    headers = values
                else:
                    rows.append(dict(zip(headers, values)))
        return rows

    # ------------------------------------------------------------------
    # Report building
    # ------------------------------------------------------------------

    def _build_report(
        self,
        rows: list[dict],
        companies: list[str],
        year: int,
        run_id: str,
    ) -> dict:
        return {
            "run_id": run_id,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "enrollment_year": year,
            "companies_analyzed": companies,
            "company_summaries": rows,
            "aggregate": self._aggregate(rows),
        }

    @staticmethod
    def _aggregate(rows: list[dict]) -> dict:
        if not rows:
            return {}
        total = sum(int(r.get("total_beneficiaries", 0)) for r in rows)
        churners = sum(int(r.get("predicted_churn_count", 0)) for r in rows)
        high_risk = sum(int(r.get("high_risk_count", 0)) for r in rows)
        return {
            "total_beneficiaries": total,
            "predicted_churners":  churners,
            "overall_churn_rate_pct": round(churners / total * 100, 2) if total else 0,
            "total_high_risk": high_risk,
        }

    # ------------------------------------------------------------------
    # Upload helpers
    # ------------------------------------------------------------------

    def _upload_json_report(self, report: dict, run_id: str) -> str:
        key = f"{self.config.s3_prefix}/reports/{run_id}/churn_forecast.json"
        self.s3.put_object(
            Bucket=self.config.s3_bucket,
            Key=key,
            Body=json.dumps(report, indent=2, default=str).encode(),
            ContentType="application/json",
        )
        return f"s3://{self.config.s3_bucket}/{key}"

    def _upload_html_report(self, report: dict, run_id: str) -> str:
        html = self._render_html(report)
        key = f"{self.config.s3_prefix}/reports/{run_id}/churn_forecast.html"
        self.s3.put_object(
            Bucket=self.config.s3_bucket,
            Key=key,
            Body=html.encode(),
            ContentType="text/html",
        )
        return f"s3://{self.config.s3_bucket}/{key}"

    @staticmethod
    def _render_html(report: dict) -> str:
        agg = report.get("aggregate", {})
        rows_html = ""
        for r in report.get("company_summaries", []):
            rate = float(r.get("churn_rate_pct", 0))
            color = "#c0392b" if rate >= 20 else "#e67e22" if rate >= 10 else "#27ae60"
            rows_html += f"""
            <tr>
                <td>{r.get('company','')}</td>
                <td>{int(r.get('total_beneficiaries',0)):,}</td>
                <td style="color:{color};font-weight:700">{rate:.1f}%</td>
                <td>{int(r.get('predicted_churn_count',0)):,}</td>
                <td style="color:#c0392b">{int(r.get('high_risk_count',0)):,}</td>
                <td>{int(r.get('medium_risk_count',0)):,}</td>
                <td>{r.get('avg_satisfaction','N/A')}</td>
                <td>${float(r.get('avg_premium',0)):,.0f}</td>
                <td>{r.get('avg_tenure_months','N/A')} mo</td>
            </tr>"""

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Healthcare Beneficiary Churn Forecast — {report['enrollment_year']}</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 0; background: #f4f6f9; color: #2c3e50; }}
  header {{ background: #1a252f; color: white; padding: 28px 40px; }}
  header h1 {{ margin: 0; font-size: 1.7rem; }}
  header p  {{ margin: 4px 0 0; opacity: .7; font-size: .9rem; }}
  .kpi-grid {{ display: flex; gap: 20px; padding: 28px 40px; }}
  .kpi {{ background: white; border-radius: 8px; padding: 20px 28px; flex: 1;
          box-shadow: 0 1px 4px rgba(0,0,0,.08); }}
  .kpi .label {{ font-size: .8rem; color: #7f8c8d; text-transform: uppercase; letter-spacing: .06em; }}
  .kpi .value {{ font-size: 2.2rem; font-weight: 700; margin: 6px 0 0; }}
  .kpi.danger .value {{ color: #c0392b; }}
  .kpi.warn   .value {{ color: #e67e22; }}
  section {{ padding: 0 40px 40px; }}
  h2 {{ font-size: 1.1rem; margin-bottom: 12px; color: #34495e; }}
  table {{ width: 100%; border-collapse: collapse; background: white;
           border-radius: 8px; overflow: hidden;
           box-shadow: 0 1px 4px rgba(0,0,0,.08); }}
  th {{ background: #2c3e50; color: white; text-align: left;
        padding: 12px 16px; font-size: .82rem; text-transform: uppercase;
        letter-spacing: .06em; }}
  td {{ padding: 11px 16px; border-bottom: 1px solid #ecf0f1; font-size: .9rem; }}
  tr:last-child td {{ border-bottom: none; }}
  tr:hover td {{ background: #f8f9fa; }}
  footer {{ text-align: center; padding: 20px; color: #95a5a6; font-size: .8rem; }}
</style>
</head>
<body>
<header>
  <h1>🏥 Healthcare Beneficiary Churn Forecast</h1>
  <p>Open Enrollment {report['enrollment_year']} &nbsp;|&nbsp; Run ID: {report['run_id']} &nbsp;|&nbsp; Generated: {report['generated_at']}</p>
</header>

<div class="kpi-grid">
  <div class="kpi">
    <div class="label">Total Beneficiaries</div>
    <div class="value">{agg.get('total_beneficiaries', 0):,}</div>
  </div>
  <div class="kpi danger">
    <div class="label">Predicted Churners</div>
    <div class="value">{agg.get('predicted_churners', 0):,}</div>
  </div>
  <div class="kpi warn">
    <div class="label">Overall Churn Rate</div>
    <div class="value">{agg.get('overall_churn_rate_pct', 0):.1f}%</div>
  </div>
  <div class="kpi danger">
    <div class="label">High-Risk Members</div>
    <div class="value">{agg.get('total_high_risk', 0):,}</div>
  </div>
</div>

<section>
  <h2>Per-Company Churn Summary</h2>
  <table>
    <thead>
      <tr>
        <th>Company</th><th>Total Members</th><th>Churn Rate</th>
        <th>Predicted Churners</th><th>High Risk</th><th>Medium Risk</th>
        <th>Avg Satisfaction</th><th>Avg Premium</th><th>Avg Tenure</th>
      </tr>
    </thead>
    <tbody>{rows_html}</tbody>
  </table>
</section>

<footer>Generated by AWS Churn Forecast Agent &mdash; Powered by SageMaker XGBoost &amp; AWS Glue</footer>
</body></html>"""

    # ------------------------------------------------------------------
    # SNS notification
    # ------------------------------------------------------------------

    def _send_notification(self, report: dict, report_uri: str, run_id: str):
        agg = report.get("aggregate", {})
        message = (
            f"[ChurnForecast] Open Enrollment {report['enrollment_year']} — "
            f"Run {run_id} complete.\n\n"
            f"• Total beneficiaries analyzed: {agg.get('total_beneficiaries',0):,}\n"
            f"• Predicted churners:  {agg.get('predicted_churners',0):,} "
            f"({agg.get('overall_churn_rate_pct',0):.1f}%)\n"
            f"• High-risk members:   {agg.get('total_high_risk',0):,}\n\n"
            f"Report: {report_uri}"
        )
        self.sns.publish(
            TopicArn=self.config.sns_topic_arn,
            Subject=f"Churn Forecast Report — OE {report['enrollment_year']}",
            Message=message,
        )
