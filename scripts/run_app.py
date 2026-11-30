"""Launch the moved Streamlit entry point with a chosen local run."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from loan_default.config import ARTIFACTS_ENV, DEFAULT_DEMO_RUN, PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_DEMO_RUN)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_dir():
        parser.error(f"{run} is missing. See models/README.md for setup.")
    env = {**os.environ, ARTIFACTS_ENV: str(run)}
    env.setdefault("STREAMLIT_GLOBAL_DEVELOPMENT_MODE", "false")
    cmd = [sys.executable, "-m", "streamlit", "run", str(PROJECT_ROOT / "app" / "app.py")]
    if args.headless:
        cmd += ["--server.headless", "true"]
    return subprocess.call(cmd, env=env, cwd=PROJECT_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
