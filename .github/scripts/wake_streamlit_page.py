"""Visit the hosted annotation page so that Streamlit Community Cloud does not put it to sleep.

Streamlit Community Cloud puts an app to sleep after 12 hours without a visit, and an
annotator then meets a sleep page instead of the annotation page (2026-12-04). This script
opens the page in a headless browser, clicks the wake button if the page is asleep, waits
until the app itself has drawn, and stays a little so the visit counts.

It visits WITHOUT an access code (token). The page then shows its refusal ("Tautan yang
Anda gunakan tidak lengkap") before it calls the collector, so this visit can never read or
save an annotation. It exits with 1 when the app did not come up, so a failed run shows in
the Actions tab (and GitHub e-mails the owner about a failed scheduled run).

    python .github/scripts/wake_streamlit_page.py https://anotasi-rpl.streamlit.app

Set BROWSER_CHANNEL=msedge to use an installed Edge instead of Playwright's Chromium.
"""
from __future__ import annotations

import os
import re
import sys
import time

from playwright.sync_api import sync_playwright

WAKE_BUTTON = re.compile(r"get this app back up", re.I)
# Text the annotation page itself draws for a visit without a token: proof that the app's
# own code ran. If that wording is changed in gold_standard/app.py, change it here too.
APP_SIGN = "Tautan yang Anda gunakan tidak lengkap"
TIMEOUT_S = int(os.environ.get("WAKE_TIMEOUT_S", "300"))
STAY_S = 20


def app_is_up(page) -> bool:
    for frame in page.frames:
        try:
            if frame.get_by_text(APP_SIGN).count():
                return True
        except Exception:  # a frame can go away while it is read
            pass
    return False


def wake_button(page):
    for frame in page.frames:
        try:
            button = frame.get_by_role("button", name=WAKE_BUTTON)
            if button.count():
                return button.first
        except Exception:
            pass
    return None


def visible_text(page) -> str:
    try:
        return re.sub(r"\s+", " ", page.inner_text("body", timeout=5000))[:300]
    except Exception as exc:
        return f"(no text: {exc.__class__.__name__})"


def main(url: str) -> int:
    channel = os.environ.get("BROWSER_CHANNEL") or None
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=channel)
        page = browser.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=120_000)
        t0, clicked = time.time(), False
        while time.time() - t0 < TIMEOUT_S:
            if app_is_up(page):
                print(f"The page is up after {time.time() - t0:.0f} s "
                      f"({'it was asleep and was woken' if clicked else 'it was awake'}).")
                page.wait_for_timeout(STAY_S * 1000)
                browser.close()
                return 0
            if not clicked:
                button = wake_button(page)
                if button is not None:
                    button.click()
                    clicked = True
                    print("The page was asleep: clicked the wake button.")
            page.wait_for_timeout(5000)
        print(f"The page did not come up within {TIMEOUT_S} s. Wake button clicked: {clicked}. "
              f"What the browser shows: {visible_text(page)}")
        browser.close()
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "https://anotasi-rpl.streamlit.app"))
