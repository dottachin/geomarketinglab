"""Daily: download HCP RGPH tables, store in bronze only when the SHA-256 changed, parse to silver."""

from datetime import datetime

from _common import DEFAULT_ARGS, HCP, AirflowSkipException
from airflow.sdk import dag, task


@dag(schedule="@daily", start_date=datetime(2026, 1, 1), catchup=False, default_args=DEFAULT_ARGS,
     tags=["geomlab", "ingestion"], doc_md=__doc__)
def ingest_hcp():
    @task
    def fetch() -> dict:
        from geomlab.data.extract import hcp

        return hcp.run()

    @task(outlets=[HCP])
    def parse(status: dict) -> int:
        from geomlab.data import storage
        from geomlab.data.clean import hcp

        if "changed" not in status.values() and storage.exists("hcp_units"):
            raise AirflowSkipException("HCP files unchanged")
        return hcp.run_units()

    parse(fetch())


ingest_hcp()
