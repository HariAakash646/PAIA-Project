"""
Saves one benchmark run as a JSON file.

The file is test/results/<benchmark>/<timestamp>_<gpu>[_job<id>].json. It holds the environment, the
timing protocol if the run has one, the parameters of the run, and one record per measurement.
"""

import json
import re
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from fsae.evaluation.environment import Environment
from fsae.evaluation.timing import TimingProtocol


def save_run(
    directory: Path,
    benchmark: str,
    environment: Environment,
    protocol: TimingProtocol | None,
    parameters: dict,
    records: list[dict],
) -> Path:
    timestamp = datetime.fromisoformat(environment.timestamp).strftime("%Y%m%dT%H%M%SZ")
    # Turn the GPU name into a short file-name part, for example "rtx-2080-ti".
    gpu = environment.gpu.lower().replace("nvidia geforce", "")
    gpu = re.sub(r"[^a-z0-9]+", "-", gpu).strip("-")
    job = f"_job{environment.slurm_job_id}" if environment.slurm_job_id else ""

    path = directory / benchmark / f"{timestamp}_{gpu}{job}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "benchmark": benchmark,
        "environment": environment.as_dict(),
        "protocol": None if protocol is None else asdict(protocol),
        "parameters": parameters,
        "records": records,
    }
    path.write_text(json.dumps(document, indent=2) + "\n")
    return path
