"""Check the running hybrid dashboard without restarting either review server."""

import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def check(page, url: str, figures: Path | None) -> None:
    page.goto(url)
    sidebar = page.get_by_test_id("stSidebar")
    expect(page.get_by_role("heading", name="Credit risk workspace")).to_be_visible(timeout=45000)

    def navigate(name: str) -> None:
        sidebar.get_by_text(name, exact=True).click()
        expect(page.get_by_role("heading", name=name, exact=True)).to_be_visible(timeout=20000)
        expect(page.get_by_test_id("stException")).to_have_count(0)
        expect(page.get_by_text("This view could not load.", exact=False)).to_have_count(0)

    def capture(name: str) -> None:
        if figures is not None:
            expect(page.locator(".js-plotly-plot:visible").first).to_be_visible(timeout=20000)
            page.screenshot(path=figures / f"hybrid-review-{name}.png")

    navigate("Data & PCA")
    expect(page.get_by_text("8.07%", exact=True)).to_be_visible()
    expect(page.get_by_text("Median for all other cases", exact=False)).to_be_visible()
    capture("data")
    page.get_by_role("tab", name="PCA variance").click()
    expect(page.get_by_text("retains 69 components", exact=False)).to_be_visible()

    navigate("Model performance")
    expect(page.get_by_text("0.6807", exact=True)).to_be_visible()
    page.get_by_text("Precision–recall", exact=True).click()
    expect(page.get_by_text("The dashed line shows random ranking.", exact=False)).to_be_visible()
    page.get_by_role("tab", name="Confusion").click()
    expect(page.get_by_text("Fixed benchmark cutoff 0.50", exact=False)).to_be_visible()
    page.get_by_role("tab", name="Efficiency").click()
    expect(page.get_by_text("A pipeline lies on the frontier", exact=False)).to_be_visible()
    capture("efficiency")

    navigate("Error analysis")
    expect(page.get_by_text("862", exact=True)).to_be_visible()
    expect(page.get_by_text("2,942", exact=True)).to_be_visible()
    capture("errors")
    page.get_by_text("Fixed benchmark cutoff", exact=True).click()
    expect(page.get_by_text("1,453", exact=True)).to_be_visible()
    page.get_by_text("Sidebar cutoff", exact=True).click()
    expect(page.get_by_text("Exploratory view at the sidebar cutoff", exact=False)).to_be_visible()
    sidebar.get_by_role("slider").first.press("Home")
    expect(page.get_by_text("16,547", exact=True)).to_be_visible(timeout=20000)
    page.get_by_text("Published model overlap and extreme-error cohorts", exact=True).click()
    expect(page.get_by_text("Both matrices use the published validation review cutoffs.", exact=False)).to_be_visible()
    page.get_by_text("Decision disagreement", exact=True).click()

    navigate("Risk assessment")
    sidebar.get_by_role("combobox").click()
    page.get_by_role("option", name="XGBoost", exact=True).click()
    page.get_by_role("button", name="Score example").click()
    expect(page.get_by_text("8.11%", exact=True)).to_be_visible(timeout=30000)
    page.get_by_text("Compare all models on this application", exact=True).click()
    expect(page.get_by_role("heading", name="Model comparison", exact=True)).to_be_visible(timeout=30000)
    expect(page.locator(".js-plotly-plot:visible").first).to_be_visible(timeout=20000)

    navigate("Batch scoring")
    expect(page.get_by_text("Upload a CSV to start", exact=False)).to_be_visible()
    navigate("Cost-sensitive policy")
    sidebar.get_by_role("combobox").click()
    page.get_by_role("option", name="Logistic regression", exact=True).click()
    expect(page.get_by_text("627.67", exact=True)).to_be_visible()
    navigate("Explainability")
    expect(page.get_by_text("Exact grouped Shapley values on 24", exact=False)).to_be_visible(timeout=25000)
    navigate("About & methodology")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8502")
    parser.add_argument("--browser", type=Path)
    parser.add_argument("--figures", type=Path)
    args = parser.parse_args()
    if args.figures is not None:
        args.figures.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as engine:
        browser = engine.chromium.launch(executable_path=args.browser)
        desktop = browser.new_page(viewport={"width": 1440, "height": 1020})
        errors = []
        warnings = []

        def collect(message):
            if message.type == "error":
                errors.append(message.text)
            elif message.type == "warning":
                warnings.append(message.text)

        desktop.on("console", collect)
        desktop.on("pageerror", lambda error: errors.append(str(error)))
        check(desktop, args.url, args.figures)
        mobile = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
        mobile.goto(args.url)
        expect(mobile.get_by_role("heading", name="Credit risk workspace")).to_be_visible(timeout=25000)
        assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        browser.close()
    for warning in sorted(set(warnings)):
        print(f"Browser warning: {warning}")
    assert not errors, errors
    print("Nine hybrid pages render. Scoring, published benchmarks, interactive error cutoffs, and mobile overview verified.")


if __name__ == "__main__":
    main()
