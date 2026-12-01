"""Exercise the real Streamlit bundle in Chromium and capture report images."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep
from urllib.request import urlopen

import joblib
import numpy as np
import pandas as pd
from playwright.sync_api import expect, sync_playwright

from archive.app_before_redesign.app import demo_row, score_input

ROOT = Path(__file__).resolve().parents[1]


def exercise(page, run, figures):
    schema = json.loads((run / "input_schema.json").read_text(encoding="utf-8"))
    sample = demo_row(schema)
    expect(page.get_by_role("heading", name="Loan Risk Benchmarks")).to_be_visible(timeout=45000)
    expect(page.get_by_text("Validation cost per 1,000 applications")).to_be_visible()
    page.screenshot(path=figures / "ui_controls.png")

    page.get_by_role("combobox").first.click()
    page.get_by_role("option", name="XGBoost", exact=True).click()
    page.get_by_text("Compare all models on the first row", exact=True).click()
    page.get_by_text("Explain the first row", exact=True).click()
    page.get_by_role("button", name="Score example", exact=True).click()
    explain = page.get_by_role("heading", name="XGBoost explanation")
    expect(explain).to_be_visible(timeout=45000)
    expect(page.get_by_role("heading", name="First-row comparison")).to_be_visible()
    explain.scroll_into_view_if_needed()
    page.screenshot(path=figures / "ui_explanation.png")

    page.get_by_label("Income", exact=True).fill("")
    page.get_by_role("button", name="Score entered features").click()
    expect(page.get_by_role("button", name="Download scores")).to_be_visible()
    page.get_by_text("Compare all models on the first row", exact=True).click()
    page.get_by_text("Explain the first row", exact=True).click()

    batch = pd.concat([sample, sample], ignore_index=True)
    batch.at[1, "AMT_INCOME_TOTAL"] = 210000
    upload = page.locator("input[type=file]")
    upload.set_input_files({"name": "demo-batch.csv", "mimeType": "text/csv",
                            "buffer": batch.to_csv(index=False).encode("utf-8")})
    page.get_by_text("demo-batch.csv", exact=True).wait_for()
    expect(page.get_by_text("Scored 2 application rows", exact=True)).to_be_visible(timeout=45000)
    button = page.get_by_role("button", name="Download scores")
    with page.expect_download() as transfer:
        button.click()
    observed = pd.read_csv(BytesIO(transfer.value.path().read_bytes()))
    expected = score_input(batch, schema, joblib.load(run / "models/xgboost.joblib"), .5)
    np.testing.assert_allclose(observed.score, expected.score, atol=1e-12)
    assert observed.flag_at_threshold.tolist() == expected.flag_at_threshold.tolist()
    button.scroll_into_view_if_needed()
    page.screenshot(path=figures / "ui_batch.png")

    page.get_by_role("slider").press("Home")
    expect(page.get_by_text("Flag threshold 0.00", exact=True)).to_be_visible()
    with page.expect_download() as transfer:
        button.click()
    shifted = pd.read_csv(BytesIO(transfer.value.path().read_bytes()))
    np.testing.assert_allclose(shifted.score, observed.score, atol=1e-12)
    assert shifted.flag_at_threshold.all()

    page.get_by_text("Test ROC and confusion matrices", exact=True).click()
    expect(page.get_by_text("Test benchmark", exact=True)).to_be_visible()
    page.get_by_text("Test ROC and confusion matrices", exact=True).scroll_into_view_if_needed()
    page.screenshot(path=figures / "ui_metrics.png")
    upload.set_input_files({"name": "bad.csv", "mimeType": "text/csv", "buffer": b"broken\n1,2\n"})
    error = page.get_by_text("Every CSV row must have the same number of columns as the header.", exact=True)
    expect(error).to_be_visible()
    error.scroll_into_view_if_needed()
    page.screenshot(path=figures / "ui_validation.png")
    expect(page.get_by_text("Test benchmark", exact=True)).to_be_visible()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("models/audited"))
    parser.add_argument("--figures", type=Path, default=Path("results/audited/figures"))
    parser.add_argument("--browser", type=Path)
    parser.add_argument("--server-python", type=Path, default=Path(sys.executable))
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, LOAN_ARTIFACTS=str(args.run.resolve()), STREAMLIT_GLOBAL_DEVELOPMENT_MODE="false",
               STREAMLIT_BROWSER_GATHER_USAGE_STATS="false")
    command = [str(args.server_python), "-m", "streamlit", "run", str(ROOT / "archive" / "app_before_redesign" / "app.py"),
               "--server.headless", "true", "--server.port", port, "--server.address", "127.0.0.1"]
    with subprocess.Popen(command, env=env) as server:
        try:
            deadline = monotonic() + 35
            while True:
                try:
                    with urlopen(f"{url}/_stcore/health", timeout=1) as health:
                        assert health.read() == b"ok"
                    break
                except OSError:
                    if monotonic() > deadline or server.poll() is not None:
                        raise
                    sleep(.3)
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(executable_path=args.browser)
                try:
                    page = browser.new_page(viewport={"width": 1260, "height": 850})
                    page.goto(url)
                    exercise(page, args.run, args.figures)
                finally:
                    browser.close()
        finally:
            server.terminate()
    print("Browser checks passed: runtime bundle, edited blank, compare, TreeSHAP, batch/download parity, threshold change, ROC and malformed CSV.")


if __name__ == "__main__":
    main()
