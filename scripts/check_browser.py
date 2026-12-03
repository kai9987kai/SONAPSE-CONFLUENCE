from pathlib import Path
import argparse
from playwright.sync_api import sync_playwright

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--chrome")
    args=parser.parse_args()
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path=args.chrome,headless=True)
        page=browser.new_page()
        errors=[]
        page.on("pageerror",lambda exc:errors.append(str(exc)))
        page.goto(Path("web/index.html").resolve().as_uri())
        assert page.get_by_text("PICO-1 under sensor noise").is_visible()
        for label in ("Compression","Alignment","Evidence","Grounded cognition","Model explorer","Language lab","Sensor lab"):
            page.get_by_role("button",name=label,exact=True).click()
            if label=="Model explorer":
                page.get_by_role("button",name="Advance one step").click()
                assert page.get_by_text("Step 1",exact=True).is_visible()
            if label=="Language lab":
                page.get_by_role("button",name="Generate answer").click()
                assert "<end>" in page.locator("#view p").last.inner_text()
            if label=="Sensor lab":
                page.get_by_role("checkbox").first.check()
                assert page.locator("#view table").is_visible()
        browser.close()
        assert not errors,errors
        print("Eight offline views and three inference controls passed.")
if __name__=="__main__":main()
