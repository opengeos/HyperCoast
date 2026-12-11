#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2024-2026 Qiusheng Wu <giswqs@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Run the notebooks of a built HyperCoast JupyterLite site in headless Chromium.

Usage: test_jupyterlite.py SITE_DIRECTORY [NOTEBOOK ...]

Exits with an error when any code cell shows a Python/browser error, fails to
run, or raises a MapLibre / cog-tiler-wasm console error. Requires Playwright
with Chromium.
"""

import functools
import http.server
import json
import re
import sys
import threading
import time
from pathlib import Path

TIMEOUT_MS = 480_000

STDERR = ".jp-OutputArea-output[data-mime-type='application/vnd.jupyter.stderr']"
# Error output contains this, case-insensitively, in Python and in the browser.
ERROR = "traceback|error"

# True once every code cell has an execution count, or a cell has failed, which stops the run.
FINISHED = """([cells, stderr, error]) => {
    const failed = [...document.querySelectorAll(stderr)]
        .some((e) => new RegExp(error, "i").test(e.innerText));
    const prompts = [...document.querySelectorAll(".jp-CodeCell .jp-InputArea-prompt")];
    const ran = prompts.every((p) => /^\\[\\d+\\]:$/.test(p.innerText.trim()));
    return failed || (prompts.length === cells && ran);
}"""


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    """Serve the built JupyterLite site without logging every request."""

    def log_message(self, format, *args):
        """Discard HTTP request log messages.

        Args:
            format: Message format string.
            *args: Format arguments.
        """


def code_cells(path: Path) -> int:
    """Count the code cells in a notebook.

    Args:
        path: Path to the ``.ipynb`` file.

    Returns:
        int: Number of code cells.
    """
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return sum(cell["cell_type"] == "code" for cell in cells)


def run_notebook(browser, base_url: str, name: str, cells: int) -> list[str]:
    """Run all cells of a JupyterLite notebook and collect errors.

    Args:
        browser: Playwright Chromium browser instance.
        base_url: Local HTTP server base URL.
        name: Notebook filename under ``files/``.
        cells: Number of code cells expected to execute.

    Returns:
        list[str]: Error messages from cell outputs or WASM/MapLibre console errors.
    """
    page = browser.new_page(viewport={"width": 1400, "height": 1000})
    console_errors: list[str] = []
    page.on(
        "console",
        lambda msg: (
            console_errors.append(msg.text)
            if msg.type == "error"
            and any(
                key in msg.text
                for key in (
                    "Failed to add WASM COG layer",
                    "cog-wasm tile error",
                    "missing required property",
                )
            )
            else None
        ),
    )

    page.goto(f"{base_url}/notebooks/index.html?path={name}")
    page.wait_for_selector(".jp-Notebook .jp-CodeCell", timeout=TIMEOUT_MS)
    page.get_by_role("menuitem", name="Run", exact=True).click()
    page.get_by_role("menuitem", name="Run All Cells", exact=True).click()
    page.wait_for_function(FINISHED, arg=[cells, STDERR, ERROR], timeout=TIMEOUT_MS)
    # Give async cog-tiler-wasm tile loads time to settle and surface any errors.
    time.sleep(5)

    errors = page.locator(STDERR)
    texts = [errors.nth(i).inner_text() for i in range(errors.count())]
    cell_errors = [text for text in texts if re.search(ERROR, text, re.IGNORECASE)]
    page.close()
    return cell_errors + console_errors


def main() -> int:
    """Serve the built JupyterLite site, run its notebooks, and report errors.

    Returns:
        int: Process exit code (0 on success, 1 on failure).
    """
    if len(sys.argv) < 2:
        print("usage: test_jupyterlite.py SITE_DIRECTORY [NOTEBOOK ...]")
        return 2
    site = Path(sys.argv[1])
    names = sys.argv[2:] or sorted(p.name for p in (site / "files").glob("*.ipynb"))
    if not names:
        print(f"no notebooks in {site / 'files'}")
        return 1
    handler = functools.partial(QuietHandler, directory=str(site))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    status = 0
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        for name in names:
            errors = run_notebook(
                browser, base_url, name, code_cells(site / "files" / name)
            )
            print(f"{name}: {'ok' if not errors else 'FAILED'}")
            for error in errors:
                print(error)
                status = 1
        browser.close()
    return status


if __name__ == "__main__":
    sys.exit(main())
