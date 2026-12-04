"""Atelier 3 - Pipeline Prefect (data/model automation + code checks).

Usage:
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow api
"""

import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

# Only check OUR files, otherwise the tools scan venv/ and take forever
FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]

# 0.0.0.0 = reachable from other interfaces (e.g. a browser outside the VM)
API_HOST = "0.0.0.0"  # nosec B104 - local dev only
API_PORT = "8000"

TEST_EXAMPLE = """import pandas as pd

from model_pipeline import prepare_data


def test_prepare_data_split_and_no_missing_values():
    X_train, X_test, y_train, y_test = prepare_data()
    assert len(X_train) + len(X_test) == 7043
    assert len(X_test) > 0.19 * 7043
    assert X_train.isna().sum().sum() == 0
    assert set(y_train.unique()) == {0, 1}
    assert isinstance(X_train, pd.DataFrame)
"""


def run(cmd):
    """Run a command with the Python of the current venv; fail if it fails."""
    subprocess.run([sys.executable, "-m", *cmd], check=True)


# ------------------------------- TASKS -------------------------------------
@task(name="Fetch project (git pull)")
def fetch_project():
    """Step 06: get the latest version of the project from the remote repo."""
    if not Path(".git").exists():
        print("Not a git repository: skipping fetch")
        return
    remotes = subprocess.run(
        ["git", "remote"], capture_output=True, text=True, check=True
    ).stdout.split()
    if not remotes:
        print("No git remote configured: skipping fetch")
        return
    subprocess.run(["git", "pull", "--ff-only"], check=True)


@task(name="Install dependencies")
def install_dependencies():
    """pip install -r requirements.txt, using the Python of the current venv."""
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        check=True,
    )


@task(name="Format code (black)")
def format_code():
    run(["black", *FILES])


@task(name="Code quality (flake8)")
def code_quality():
    run(["flake8", "--max-line-length=100", "--extend-ignore=E203,W503", *FILES])


@task(name="Code security (bandit)")
def code_security():
    # -ll: report only medium/high severity issues
    run(["bandit", "-q", "-ll", *FILES])


@task(name="Unit tests (pytest)")
def unit_tests():
    Path("tests").mkdir(exist_ok=True)
    example = Path("tests/test_model_pipeline.py")
    if not example.exists():  # create the example unit test once
        example.write_text(TEST_EXAMPLE)
    run(["pytest", "-q", "tests"])


@task(name="Prepare data")
def prepare_data_task():
    return prepare_data()  # -> X_train, X_test, y_train, y_test


@task(name="Train model")
def train_model_task(X_train, y_train):
    return train_model(X_train, y_train)


@task(name="Save model")
def save_model_task(model):
    save_model(model)


@task(name="Load model")
def load_model_task():
    return load_model()


@task(name="Evaluate model")
def evaluate_model_task(model, X_test, y_test):
    return evaluate_model(model, X_test, y_test)


@task(name="Start API (uvicorn)")
def start_api():
    """Run the FastAPI server. Blocks until Ctrl+C."""
    try:
        run(["uvicorn", "app:app", "--host", API_HOST, "--port", API_PORT])
    except KeyboardInterrupt:
        print("API stopped")


# ------------------------------- FLOWS -------------------------------------
@flow(name="fetch")
def fetch():
    fetch_project()


@flow(name="install")
def install():
    install_dependencies()


@flow(name="code")
def code():
    """Format, quality, security, unit tests."""
    format_code()
    code_quality()
    code_security()
    unit_tests()


@flow(name="train")
def train():
    """Prepare data + train (+ save so that evaluate can load it later)."""
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train)
    save_model_task(model)


@flow(name="evaluate")
def evaluate():
    """Load the saved model and evaluate it on the test set."""
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, X_test, y_test)


@flow(name="all")
def all_flow():
    """Fetch project, code checks, then prepare, train, save, evaluate."""
    fetch_project()
    code()
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train)
    save_model_task(model)
    evaluate_model_task(model, X_test, y_test)


@flow(name="api")
def api():
    """Start the REST API (stays running until Ctrl+C)."""
    start_api()


FLOWS = {
    "install": install,
    "train": train,
    "entrainement": train,  # alias used in the PDF
    "evaluate": evaluate,
    "code": code,
    "all": all_flow,
    "fetch": fetch,
    "api": api,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
