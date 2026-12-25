"""Capture real screenshots of the running Streamlit app (used for the project report).

It starts the app, drives it with a real browser (Microsoft Edge via Playwright),
checks that the expected UI elements appear and saves PNGs to reports/screenshots/.
It therefore also works as an end-to-end test of the UI.

Extra requirements (not needed to run the app):  pip install -r requirements-report.txt
Usage:  python capture_screenshots.py
"""
import subprocess
import sys
import time
import urllib.request

import pandas as pd
from playwright.sync_api import sync_playwright

from utils import BASE_DIR, REPORTS_DIR, SPLITS_CSV

PORT = 8599
URL = f"http://localhost:{PORT}"
SHOTS = REPORTS_DIR / "screenshots"
# A real test-set image that the trained model classifies with confidence below 70 %
# (found by running the model over the test split) - used to show the low-confidence warning.
LOW_CONF_IMAGE = ("dataset/PlantVillage/Corn_(maize)___Northern_Leaf_Blight/"
                  "b68a6a63-8711-4f14-a5c6-ddcd8a2cae3e___RS_NLB 3847.JPG")


def wait_for_server(timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(f"{URL}/_stcore/health", timeout=2)
            return
        except Exception:
            time.sleep(1)
    raise RuntimeError("Streamlit did not start in time")


def pick_samples():
    """One healthy and one diseased image from the TEST split (unseen during training)."""
    test = pd.read_csv(SPLITS_CSV).query("split == 'test'")
    healthy = test[test["label"] == "Apple___healthy"].iloc[0]
    diseased = test[test["label"] == "Corn_(maize)___Common_rust_"].iloc[0]
    return BASE_DIR / healthy["filepath"], BASE_DIR / diseased["filepath"]


def open_detection(page):
    page.goto(URL)
    page.get_by_text("Disease Detection", exact=True).first.click()
    page.get_by_text("Upload a plant leaf image").wait_for()


def main():
    SHOTS.mkdir(parents=True, exist_ok=True)
    healthy_img, diseased_img = pick_samples()
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(PORT),
         "--server.headless", "true", "--browser.gatherUsageStats", "false"],
        cwd=BASE_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_for_server()
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge")
            page = browser.new_page(viewport={"width": 1440, "height": 1300})

            # 1. Home page
            page.goto(URL)
            page.get_by_text("Welcome to AgroVision AI").wait_for()
            page.wait_for_timeout(1500)
            page.screenshot(path=SHOTS / "01_home.png")

            # 2. Upload page (empty)
            open_detection(page)
            page.wait_for_timeout(800)
            page.screenshot(path=SHOTS / "02_upload.png")

            # 3. Healthy leaf prediction
            page.set_input_files("input[type=file]", str(healthy_img))
            page.get_by_text("Top predictions").wait_for(timeout=60000)
            page.wait_for_timeout(1500)
            page.screenshot(path=SHOTS / "03_prediction_healthy.png")
            assert page.get_by_text("Healthy").count() >= 1

            # 4. Diseased leaf prediction (new page load -> fresh uploader)
            open_detection(page)
            page.set_input_files("input[type=file]", str(diseased_img))
            page.get_by_text("Top predictions").wait_for(timeout=60000)
            page.wait_for_timeout(1500)
            page.screenshot(path=SHOTS / "04_prediction_diseased.png")
            assert page.get_by_text("Diseased").count() >= 1
            assert page.get_by_text("Treatment", exact=True).count() >= 1

            # 5. Invalid image -> friendly error
            open_detection(page)
            page.set_input_files("input[type=file]", files=[{
                "name": "not_an_image.png", "mimeType": "image/png",
                "buffer": b"this is not an image file"}])
            page.get_by_text("not a valid or readable image").wait_for(timeout=30000)
            page.wait_for_timeout(800)
            page.screenshot(path=SHOTS / "05_invalid_image_error.png")

            # 6. Low-confidence image -> warning
            open_detection(page)
            page.set_input_files("input[type=file]", str(BASE_DIR / LOW_CONF_IMAGE))
            page.get_by_text("Top predictions").wait_for(timeout=60000)
            page.get_by_text("Low confidence").wait_for(timeout=5000)
            page.wait_for_timeout(1500)
            page.screenshot(path=SHOTS / "06_low_confidence_warning.png")

            browser.close()
        print(f"All UI checks passed. Screenshots saved to {SHOTS}")
    finally:
        server.terminate()


if __name__ == "__main__":
    main()
