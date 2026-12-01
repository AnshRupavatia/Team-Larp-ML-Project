"""Browser verification and screenshots for the audited RiskLens bundle."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from time import monotonic, sleep
from urllib.request import urlopen

import numpy as np
import pandas as pd
from playwright.sync_api import expect, sync_playwright
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services import DISPLAY_NAMES, demo_row, pipeline_for, score_input


def go(page, name: str, heading: str | None = None) -> None:
    page.get_by_test_id("stSidebar").get_by_text(name, exact=True).click()
    title = page.get_by_role("heading", name=heading or name, exact=True)
    expect(title).to_be_visible(timeout=45000)
    title.scroll_into_view_if_needed()
    expect(page.get_by_test_id("stException")).to_have_count(0)
    expect(page.get_by_text("This view could not load.", exact=False)).to_have_count(0)


def select_model(page, title: str) -> None:
    page.get_by_test_id("stSidebar").get_by_role("combobox").click()
    page.get_by_role("option", name=title, exact=True).click()


def cutoff(page, value: float) -> None:
    slider = page.get_by_role("slider").first
    if value in (0, 1):
        slider.press("Home" if value == 0 else "End")
    else:
        slider.press("Home")
        for _ in range(round(100 * value)):
            slider.press("ArrowRight")
    expect(slider).to_have_attribute("aria-valuetext", f"{value:.2f}")


def capture(page, folders: Path, name: str) -> None:
    page.screenshot(path=folders / f"ui_{name}.png", animations="disabled")


def exercise(page, run: Path, folder: Path) -> None:
    schema = json.loads((run / "input_schema.json").read_text(encoding="utf-8"))
    ready = page.get_by_role("heading", name="Credit risk workspace")
    expect(ready).to_be_visible(timeout=45000)
    expect(page.get_by_text("120,000", exact=True)).to_be_visible()
    expect(page.get_by_text("0.6807", exact=True)).to_be_visible()
    capture(page, folder, "overview")

    go(page, "Risk assessment")
    select_model(page, "XGBoost")
    page.get_by_role("button", name="Score example").click()
    expect(page.get_by_text("8.11%", exact=True)).to_be_visible(timeout=45000)
    cutoff(page, 0)
    expect(page.get_by_text("Flag for review", exact=True)).to_be_visible()
    cutoff(page, 1)
    expect(page.get_by_text("Pass screen", exact=True)).to_be_visible()
    cutoff(page, .10)
    income = page.get_by_role("spinbutton", name="Annual income")
    income.fill("")
    income.press("Tab")
    page.get_by_role("button", name="Assess risk").click()
    expect(page.get_by_text("8.11%", exact=True)).to_be_visible()
    income.fill("900000000")
    income.press("Tab")
    page.get_by_role("button", name="Assess risk").click()
    expect(page.get_by_role("button", name="Download scores")).to_be_visible()
    go(page, "Overview", "Credit risk workspace")
    go(page, "Risk assessment")
    expect(income).to_have_value(re.compile(r"^900000000(?:\.00)?$"))
    page.get_by_role("button", name="Reset form").click()
    expect(page.get_by_text("Enter application details or score the example", exact=False)).to_be_visible()
    page.get_by_role("button", name="Score example").click()
    expect(page.get_by_text("Input source · Example defaults", exact=True)).to_be_visible(timeout=45000)
    expect(page.get_by_role("button", name="Download scores")).to_be_visible(timeout=45000)
    for name in DISPLAY_NAMES.values():
        select_model(page, name)
        expect(page.get_by_text(f"{name} assigned", exact=False)).to_be_visible(timeout=45000)
    select_model(page, "XGBoost")
    page.get_by_text("Why this prediction?", exact=True).click()
    page.get_by_text("Explain the submitted application", exact=True).click()
    expect(page.get_by_text("Increases the score", exact=False)).to_be_visible()
    page.get_by_text("Compare all models on this application", exact=True).click()
    expect(page.get_by_role("heading", name="Model comparison")).to_be_visible(timeout=45000)
    page.get_by_role("heading", name="Risk assessment").scroll_into_view_if_needed()
    capture(page, folder, "assessment")
    with page.expect_download() as transfer:
        page.get_by_role("button", name="Download scores", exact=True).click()
    single = pd.read_csv(transfer.value.path())
    np.testing.assert_allclose(single.score, [0.08110431], atol=1e-8, rtol=0)
    assert not single.flag_at_threshold.iat[0]
    page.get_by_text("Why this prediction?", exact=True).scroll_into_view_if_needed()
    page.get_by_role("heading", name="Model comparison").scroll_into_view_if_needed()
    capture(page, folder, "local_explanation")

    go(page, "Batch scoring")
    expect(page.get_by_text("Upload a CSV to start", exact=False)).to_be_visible()
    upload = page.locator("input[type=file]")
    upload.set_input_files({"name": "invalid.csv", "mimeType": "text/csv", "buffer": b"field\n1,2\n"})
    expect(page.get_by_text("Every CSV row must have the same number of columns as the header.", exact=False)).to_be_visible()
    upload.set_input_files({"name": "empty.csv", "mimeType": "text/csv", "buffer": b""})
    expect(page.get_by_text("The CSV is empty.", exact=False)).to_be_visible()
    example = demo_row(schema)
    batch = pd.concat([example, example.assign(DAYS_EMPLOYED=0)], ignore_index=True)
    upload.set_input_files({"name": "example-batch.csv", "mimeType": "text/csv",
                            "buffer": batch.to_csv(index=False).encode("utf-8")})
    expect(page.get_by_text("Scored 2 application rows", exact=True)).to_be_visible(timeout=45000)
    capture(page, folder, "batch")
    with page.expect_download() as transfer:
        page.get_by_role("button", name="Download results (CSV)", exact=True).click()
    observed = pd.read_csv(BytesIO(transfer.value.path().read_bytes()))
    expected = score_input(batch, schema, pipeline_for(run, "xgboost"), .10)
    np.testing.assert_allclose(observed.score, expected.score, atol=1e-12, rtol=0)
    assert observed.flag_at_threshold.tolist() == [False, True]
    page.get_by_text("Explain the first row", exact=True).click()
    expect(page.get_by_text("Increases the score", exact=False)).to_be_visible()

    go(page, "Model performance")
    page.get_by_text("Precision–recall", exact=True).click()
    expect(page.get_by_text("The dashed line shows random ranking", exact=False)).to_be_visible()
    page.get_by_text("ROC", exact=True).click()
    capture(page, folder, "performance")
    for tab, expected_label in (("Confusion", "held-out outcomes"), ("Calibration", "Probability calibration"),
                                ("Efficiency", "Runtime and stability")):
        page.get_by_role("tab", name=tab).click()
        expect(page.get_by_role("heading", name=expected_label, exact=False)).to_be_visible()
    page.get_by_text("Cross-validation stability", exact=True).click()
    expect(page.get_by_text("Validation of tuning candidates", exact=False)).to_be_visible()
    go(page, "Cost-sensitive policy")
    select_model(page, "Logistic regression")
    expect(page.get_by_text("0.0961", exact=True)).to_be_visible()
    expect(page.get_by_text("627.67", exact=True)).to_be_visible()
    capture(page, folder, "policy")
    page.get_by_role("slider").nth(1).press("End")
    expect(page.get_by_text("50:1", exact=True).last).to_be_visible()

    go(page, "Explainability")
    expect(page.get_by_text("Exact grouped Shapley values on 24", exact=False)).to_be_visible(timeout=45000)
    select_model(page, "XGBoost")
    expect(page.get_by_text("Published XGBoost TreeSHAP", exact=False)).to_be_visible()
    capture(page, folder, "explainability")
    go(page, "About & methodology")
    expect(page.get_by_role("link", name="Technical report", exact=True)).to_be_visible()
    capture(page, folder, "about")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "models" / "audited")
    parser.add_argument("--figures", type=Path, default=ROOT / "docs" / "figures_for_report")
    parser.add_argument("--browser", type=Path)
    parser.add_argument("--server-python", type=Path, default=Path(sys.executable))
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    run = args.run.resolve()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    env = dict(os.environ, STREAMLIT_SERVER_PORT=port, STREAMLIT_SERVER_ADDRESS="127.0.0.1")
    command = [str(args.server_python), "-m", "app.launch", "--run", str(run), "--headless"]
    url = f"http://127.0.0.1:{port}"
    with subprocess.Popen(command, env=env, cwd=ROOT) as process:
        try:
            deadline = monotonic() + 30
            while True:
                try:
                    with urlopen(f"{url}/_stcore/health", timeout=1) as request:
                        assert request.read() == b"ok"
                    break
                except OSError:
                    if monotonic() > deadline or process.poll() is not None:
                        raise
                    sleep(.25)
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(executable_path=args.browser)
                page = browser.new_page(viewport={"width": 1440, "height": 1030})
                load_started = monotonic()
                page.goto(url)
                expect(page.get_by_role("heading", name="Credit risk workspace")).to_be_visible(timeout=45000)
                print(f"Overview rendered in {monotonic() - load_started:.1f} seconds from browser navigation.", flush=True)
                exercise(page, run, args.figures)
                mobile = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
                mobile.goto(url)
                expect(mobile.get_by_role("heading", name="Credit risk workspace")).to_be_visible(timeout=45000)
                assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
                browser.close()
        finally:
            children = psutil.Process(process.pid).children(recursive=True) if process.poll() is None else []
            for child in reversed(children):
                child.terminate()
            psutil.wait_procs(children, timeout=3)
            if process.poll() is None:
                process.terminate()
    print("Verified seven core views, nine models, threshold boundaries, persistent inputs, CSV parity, and narrow layout.")


if __name__ == "__main__":
    main()
