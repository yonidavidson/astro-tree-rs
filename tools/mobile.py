"""Local responsive UI test. Requires Playwright and Chromium."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import which
from threading import Thread
from playwright.sync_api import sync_playwright


class Handler(SimpleHTTPRequestHandler):
    def copyfile(self, source, outputfile):
        try:
            super().copyfile(source, outputfile)
        except (ConnectionResetError, BrokenPipeError):
            pass

    def log_message(self, *args):
        pass


with ThreadingHTTPServer(('127.0.0.1', 0), partial(Handler, directory=str(Path(__file__).resolve().parents[1]/'docs'))) as server, sync_playwright() as pw:
    Thread(target=server.serve_forever, daemon=True).start()
    browser = pw.chromium.launch(executable_path=which('chromium'))
    for width in [320, 360, 390, 430, 768, 820, 1024, 1440]:
        page = browser.new_page(viewport={'width': width, 'height': 800}, is_mobile=True,
                                has_touch=True, reduced_motion='reduce')
        page.goto(f'http://127.0.0.1:{server.server_port}/')
        if width in (360,1440):
            page.screenshot(path=f'/tmp/m{width}.png')
        print(width, page.evaluate('[document.body.scrollWidth,...Array.from(document.querySelectorAll("pre"),e=>e.scrollWidth)]'))
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        assert page.evaluate('[...document.querySelectorAll("pre")].every(x=>x.scrollWidth <= x.clientWidth+1)')
        page.wait_for_function("document.getElementById('peak-count').textContent==='73'")
        assert "649 m/s" in page.inner_text("#measures")
        page.locator("#group").click()
        assert "65 peaks in this connected tree" in page.inner_text("#measures")
        page.locator("#sky-map").click(position={"x":35,"y":55})
        assert page.input_value("#region") != "260968"
        page.locator("#cutoff").fill("1.6")
        assert page.inner_text("#peak-count")=="47"
        page.locator("#extent").fill("40")
        assert page.inner_text("#peak-count")!="47"
        page.locator("#reset-cloud").click()
        assert "649 m/s" in page.inner_text("#measures")
        if width in (360,1440):
            page.locator("#explore").screenshot(path=f"/tmp/sky9-{width}.png")
        page.locator("#watch").click()
        page.wait_for_function("document.querySelector('video').currentTime > 0.1")
        assert page.evaluate("!document.querySelector('video').muted && document.querySelector('video').controls")
        page.evaluate("document.querySelector('video').textTracks[0].mode='showing'")
        page.wait_for_function("document.querySelector('video').textTracks[0].cues?.length > 10")
        for w,h in [(width,800),(800, width)]:
            page.set_viewport_size({"width":w,"height":h})
            box=page.locator("video").bounding_box()
            assert abs(2*box["x"]+box["width"]-w)<2
            assert abs(2*box["y"]+box["height"]-h)<2
            assert min(box["x"],box["y"])>=0
        page.set_viewport_size({"width":width,"height":800})
        if width==360: page.screenshot(path='/tmp/cinema.png')
        page.locator("#close").click()
        page.wait_for_function("document.querySelector('video').paused")
        page.locator("#watch").click()
        page.keyboard.press('Escape')
        page.wait_for_function("!document.querySelector('dialog').open")
        assert page.evaluate("document.querySelector('video').duration===72")
        page.select_option("#case-picker", label="Hubble GOODS-N")
        assert "v0.8" in page.inner_text("#candidate")
        page.select_option("#case-picker", label="Separate regions")
        assert page.inner_text("#candidate") == "v0.6 · 4 workers"
        page.select_option("#case-picker", label="HI4PI")
        assert "450" in page.inner_text("#params")
        page.get_by_role("button", name="Windows PowerShell").click()
        assert "Activate.ps1" in page.inner_text("#install")
        page.locator(".copy").first.click()
        page.wait_for_function("""["Copied", "Selected"].includes(document.querySelector(".copy").textContent)""", timeout=4000)
        page.close()
    browser.close()
    server.shutdown()
