"""Capture dashboard and API screenshots for the report (requires the two local servers running).

Usage:  python scripts/screenshots.py [dashboard URL] [API URL]
Needs Playwright (pip install playwright; playwright install chromium), which is not part of the pipeline.
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "reports" / "figures"
DASH = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8502"
API = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8765"
W = 1240


def shot(page, name: str, top: int, height: int) -> None:
    page.screenshot(path=str(OUT / f"{name}.png"), clip={"x": 0, "y": top, "width": W, "height": height})


with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": W, "height": 1500}, device_scale_factor=2)
    pg.goto(DASH); pg.wait_for_selector("text=Segment size", timeout=90000); pg.wait_for_timeout(3500)
    shot(pg, "app_dashboard_overview", 60, 785)
    for tab, name, wait, height in [("Segment profiles", "app_dashboard_profiles", "Behavioural fingerprint", 1100),
                                    ("Learner lookup", "app_dashboard_lookup", "Recommended support", 1130),
                                    ("Monitoring", "app_dashboard_monitoring", "Population Stability Index", 765)]:
        pg.get_by_role("tab", name=tab).click(); pg.wait_for_selector(f"text={wait}", timeout=30000); pg.wait_for_timeout(2500)
        shot(pg, name, 60, height)
    pg.get_by_role("tab", name="Assign a new learner").click(); pg.wait_for_timeout(1500)
    pg.get_by_role("button", name="Assign segment").click(); pg.wait_for_selector("text=Main drivers", timeout=20000); pg.wait_for_timeout(1500)
    shot(pg, "app_dashboard_assign", 60, 1250)
    pg.goto(API + "/docs"); pg.wait_for_selector(".opblock", timeout=20000); pg.wait_for_timeout(1500)
    shot(pg, "app_api_docs", 20, 1025)
    b.close()
print("screenshots saved")
