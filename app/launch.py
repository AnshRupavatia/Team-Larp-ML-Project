"""Start the dashboard with its project-scoped Streamlit theme."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from loan_default.config import ARTIFACTS_ENV, AUDIT_RUN

APP_ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=AUDIT_RUN)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    env = dict(os.environ, **{ARTIFACTS_ENV: str(args.run.resolve())})
    env.setdefault("STREAMLIT_GLOBAL_DEVELOPMENT_MODE", "false")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(APP_ROOT.parent), env.get("PYTHONPATH"))))
    command = [sys.executable, "-m", "streamlit", "run", "app.py"]
    if args.headless:
        command += ["--server.headless", "true"]
    return subprocess.call(command, env=env, cwd=APP_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
