"""Capture the README screenshots from the running app.

pip install playwright && playwright install chromium
streamlit run app.py --server.headless true     (in another terminal)
python scripts/capture_screenshots.py [http://localhost:8501]
"""
import asyncio
import sys
from pathlib import Path

from playwright.async_api import async_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
OUT = Path(__file__).resolve().parents[1] / "assets" / "screenshots"


async def settle(pg, ms=1200):
    await pg.wait_for_timeout(ms)
    for _ in range(80):
        if await pg.locator('[data-testid="stStatusWidget"]').count() == 0:
            break
        await pg.wait_for_timeout(250)
    if await pg.locator('[data-testid="stException"]').count():
        raise RuntimeError(await pg.locator('[data-testid="stException"]').first.inner_text())


async def section(pg, label, name, then=None):
    head = pg.locator("summary", has_text=label).first
    await head.click()
    await settle(pg)
    box = pg.locator('[data-testid="stExpander"]', has=head).first
    if then:
        await then()
        await settle(pg, 2500)
    await pg.mouse.move(2, 2)
    await box.screenshot(path=OUT / f"{name}.png")
    await head.click()
    await settle(pg, 600)


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(viewport={"width": 1536, "height": 1024})
        await pg.goto(URL)
        await pg.wait_for_selector("text=Check Credit Risk", timeout=60000)
        await settle(pg, 2500)
        await pg.screenshot(path=OUT / "01_initial_interface.png")
        await pg.set_viewport_size({"width": 1536, "height": 1860})
        await pg.get_by_role("button", name="Predict Credit Risk").click()
        await settle(pg)
        await pg.mouse.move(2, 2)
        await pg.screenshot(path=OUT / "02_individual_result.png")

        async def scenario():
            box = pg.get_by_label("Scenario loan ($)")
            await box.fill("12000")
            await box.press("Enter")
        await section(pg, "What-If Analysis", "05_what_if_analysis", scenario)
        await section(pg, "ML Model Training and Comparison", "08_model_comparison")
        await pg.set_viewport_size({"width": 1536, "height": 1200})
        await pg.get_by_text("Multiple Customer Assessment (CSV)").click()
        await settle(pg)
        await pg.get_by_role("button", name="Use demo data").click()
        await settle(pg)
        await pg.mouse.move(2, 2)
        await pg.screenshot(path=OUT / "03_batch_csv_upload.png")
        await pg.get_by_role("button", name="Analyze Customers").click()
        await settle(pg, 3000)
        await pg.locator(".st-key-card_batch").screenshot(path=OUT / "04_batch_results.png")
        await section(pg, "Portfolio Intelligence", "06_portfolio_intelligence")
        await section(pg, "Portfolio Optimization", "07_portfolio_optimization", lambda: pg.get_by_role("button", name="Optimize Portfolio").click())

        m = await b.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True)
        await m.goto(URL)
        await m.wait_for_selector("text=Check Credit Risk", timeout=60000)
        await settle(m, 2500)
        await m.get_by_role("button", name="Predict Credit Risk").click()
        await settle(m)
        wide = await m.evaluate("document.documentElement.scrollWidth > window.innerWidth + 1")
        if wide:
            raise RuntimeError("The mobile layout scrolls sideways")
        await m.screenshot(path=OUT / "09_mobile_form.png")
        await m.locator(".st-key-card_result").screenshot(path=OUT / "10_mobile_result.png")
        await b.close()
    print("Saved to", OUT)


asyncio.run(main())
