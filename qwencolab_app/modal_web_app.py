"""Host the CloudGPUEasy Web console itself on Modal (cloud control plane).

Deploy from the repo root with one command (reads your existing Modal login,
generates the console access token, prints your personal URL):

    ./qwencolab web-cloud deploy

or manually:

    modal deploy qwencolab_app/modal_web_app.py

What runs where:
* This tiny CPU container = the console + OpenAI gateway. It scales to zero
  when idle; the deployment registry lives on a Modal Volume, so restarting
  the console reattaches to still-running GPU deployments.
* Each deployment you create = an independent Modal GPU Sandbox (A10/L40S/…)
  billed per second against your Modal credits, exactly like the CLI.
* Secrets (your Modal token + console token) are injected via Modal Secret,
  created at deploy time from your local environment — never committed.

Cloud edition scope: Modal deployments only. Kaggle/Colab need account
credentials that live on your own machine, so those stay in the local
console (`./qwencolab web`).
"""

from __future__ import annotations

import os
import subprocess
import sys

import modal

APP_NAME = "cloudgpueasy-web"
VOLUME_NAME = "cloudgpueasy-web-data"
PORT = 8765

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("modal")
    .add_local_dir("qwencolab_app", "/root/qwencolab_app")
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Built at deploy time from the deployer's environment (see cloud_deploy.py).
# MODAL_TOKEN_ID/SECRET let the console spawn GPU sandboxes in your workspace;
# CGE_WEB_TOKEN gates the console UI/API (the LLM gateway uses per-deployment keys).
secret = modal.Secret.from_dict(
    {
        "MODAL_TOKEN_ID": os.environ.get("MODAL_TOKEN_ID", ""),
        "MODAL_TOKEN_SECRET": os.environ.get("MODAL_TOKEN_SECRET", ""),
        "CGE_WEB_TOKEN": os.environ.get("CGE_WEB_TOKEN", ""),
        "HF_TOKEN": os.environ.get("HF_TOKEN", ""),
    }
)


@app.function(
    image=image,
    volumes={"/data": volume},
    secrets=[secret],
    cpu=0.5,
    memory=1024,
    timeout=86400,
    scaledown_window=1800,  # stay warm while deployments boot / stream
    max_containers=1,  # single control plane: one registry, no split-brain
)
@modal.concurrent(max_inputs=64)
@modal.web_server(PORT, startup_timeout=60)
def web() -> None:
    env = {
        **os.environ,
        "CGE_CLOUD": "1",
        "CGE_REGISTRY_PATH": "/data/deployments.json",
        "CGE_VOLUME_NAME": VOLUME_NAME,
        "PYTHONPATH": "/root",
    }
    subprocess.Popen(
        [
            sys.executable, "-m", "qwencolab_app.web_console",
            "--host", "0.0.0.0", "--port", str(PORT), "--no-browser",
            "--token", os.environ.get("CGE_WEB_TOKEN", ""),
        ],
        env=env,
        cwd="/root",
    )
