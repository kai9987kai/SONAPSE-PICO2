from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser=p.chromium.launch(channel="chrome")
    page=browser.new_page()
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto((Path(__file__).resolve().parents[1]/'web/index.html').as_uri())
    page.locator('#stepButton').click()
    assert '1/60 steps' in page.locator('#status').inner_text()
    page.locator('#policy').select_option(index=1)
    page.locator('#run').click()
    page.wait_for_function("document.querySelector('#status').textContent.includes('3/60 steps')")
    page.locator('#restart').click()
    assert '0/60 steps' in page.locator('#status').inner_text()
    assert not errors,errors
    print(page.locator('#status').inner_text())
    browser.close()
