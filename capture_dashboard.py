import asyncio
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parent
SCREENSHOTS = ROOT / "screenshots"
CHROME = "C:/Program Files/Google/Chrome/Application/chrome.exe"


async def main():
    SCREENSHOTS.mkdir(exist_ok=True)
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(executable_path=CHROME, headless=True)
        page = await browser.new_page(viewport={"width": 1440, "height": 1100}, device_scale_factor=1)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        await page.goto("http://localhost:8501", wait_until="networkidle")
        await page.screenshot(path=str(SCREENSHOTS / "project5_initial.png"), full_page=True)
        await page.get_by_role("button", name="Initialize model").click()
        await page.get_by_role("button", name="Train 5 epoch(s)").click()
        await page.get_by_text("Model-estimated malignant probability").wait_for(timeout=30000)
        await page.get_by_text("5", exact=True).first.wait_for(timeout=30000)
        await page.wait_for_timeout(1500)
        await page.screenshot(path=str(SCREENSHOTS / "project5_live_dashboard.png"), full_page=True)
        await page.set_viewport_size({"width": 1440, "height": 1000})
        await page.screenshot(path=str(SCREENSHOTS / "project5_results.png"), full_page=True)
        if errors:
            raise RuntimeError(f"Browser errors: {errors}")
        print("Captured initial, trained dashboard and results screenshots.")
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
