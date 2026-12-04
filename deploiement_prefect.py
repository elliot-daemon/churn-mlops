"""Step 05 - schedule the flows. Keep this script running: it is the 'worker'.

Needs a running Prefect server (terminal 1) and
    prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
"""

from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import all_flow, code, evaluate, install, train

if __name__ == "__main__":
    serve(
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedule=Cron("0 2 * * *", timezone="Africa/Tunis"),  # every day, 02:00
            tags=["full-pipeline", "mlops"],
        ),
        train.to_deployment(name="ml-pipeline-train", tags=["training", "mlops"]),
        evaluate.to_deployment(
            name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]
        ),
        code.to_deployment(name="ml-pipeline-code", tags=["code", "mlops"]),
        install.to_deployment(name="ml-pipeline-install", tags=["setup", "mlops"]),
    )
