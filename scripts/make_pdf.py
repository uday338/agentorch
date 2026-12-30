"""Build docs/agentorch-book.pdf from docs/LEARN.md (Part 1) and docs/GUIDE.md (Part 2).

    uv run --with markdown python scripts/make_pdf.py

Markdown -> one HTML page -> printed to PDF by Microsoft Edge or Chrome in headless mode
(no extra PDF library needed). Links between the two files become links inside the PDF.
"""

import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
PARTS = [ROOT / "docs" / "LEARN.md", ROOT / "docs" / "GUIDE.md"]
OUT = ROOT / "docs" / "agentorch-book.pdf"

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
]
BROWSER_NAMES = ["msedge", "microsoft-edge", "google-chrome", "chromium", "chrome"]

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font: 10.5pt/1.55 "Segoe UI", system-ui, sans-serif; color: #1d2330; }
.cover { height: 250mm; display: flex; flex-direction: column; justify-content: center; }
.cover .title { font-size: 34pt; font-weight: 700; line-height: 1.15; margin: 0 0 14px; }
.cover .subtitle { font-size: 15pt; color: #4a5568; margin: 0 0 40px; }
.cover .parts { font-size: 12pt; line-height: 1.9; }
.cover .date { margin-top: 60px; color: #718096; }
h1 { font-size: 24pt; border-bottom: 2px solid #2f6feb; padding-bottom: 4px;
     page-break-before: always; }
h2 { font-size: 16pt; margin-top: 26px; border-bottom: 1px solid #e3e6eb; padding-bottom: 3px;
     page-break-before: always; }
h3 { font-size: 12.5pt; margin-top: 20px; page-break-after: avoid; }
h4 { page-break-after: avoid; }
code { font-family: Consolas, "Cascadia Mono", Menlo, monospace; font-size: 9pt;
       background: #f2f4f7; padding: 1px 4px; border-radius: 3px; }
pre { background: #f6f8fa; border: 1px solid #e3e6eb; border-radius: 6px; padding: 8px 10px;
      white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: none; padding: 0; font-size: 8.5pt; line-height: 1.35; }
blockquote { margin: 10px 0; padding: 6px 12px; border-left: 4px solid #2f6feb;
             background: #f0f5ff; }
blockquote p { margin: 4px 0; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 9.5pt;
        page-break-inside: avoid; }
th, td { border: 1px solid #d0d7de; padding: 4px 7px; text-align: left; vertical-align: top; }
th { background: #f2f4f7; }
a { color: #2f6feb; text-decoration: none; }
hr { display: none; }
"""

COVER = """
<section class="cover">
  <p class="title">Agentic AI from zero</p>
  <p class="subtitle">Learn how AI agents work by building one: agentorch,
  a coding agent with guardrails, code search, MCP, a judge and evals</p>
  <div class="parts">
    <b>Part 1. The ideas</b>: 21 lessons, no AI experience needed<br>
    <b>Part 2. The code</b>: every file of agentorch, how it works and why
  </div>
  <p class="date">{today}</p>
</section>
"""


def find_browser() -> str:
    for name in BROWSER_NAMES:
        found = shutil.which(name)
        if found:
            return found
    for path in BROWSERS:
        if Path(path).exists():
            return path
    sys.exit("Couldn't find Microsoft Edge or Google Chrome to print the PDF.")


NESTED_ITEM = re.compile(r"^( {2,7})([-*+] |\d+\. )")


def widen_nested_lists(source: str) -> str:
    """GitHub nests a list item indented by 2 spaces; Python-Markdown needs 4, or the item
    comes out flat. Double the indent of nested items, outside code blocks."""
    out, in_code = [], False
    for line in source.split("\n"):
        if line.lstrip().startswith("```"):
            in_code = not in_code
        elif not in_code and (m := NESTED_ITEM.match(line)):
            line = " " * (2 * len(m.group(1))) + line[len(m.group(1)) :]
        out.append(line)
    return "\n".join(out)


def build_html() -> str:
    source = "\n\n".join(p.read_text(encoding="utf-8") for p in PARTS)
    source = widen_nested_lists(source)
    body = markdown.markdown(source, extensions=["tables", "fenced_code", "toc", "sane_lists"])
    # links between the two files become links inside the one page
    body = body.replace('href="LEARN.md#', 'href="#').replace('href="GUIDE.md#', 'href="#')
    body = body.replace('href="LEARN.md"', 'href="#agentic-ai-from-zero"')
    body = body.replace('href="GUIDE.md"', 'href="#the-agentorch-guide"')

    ids = set(re.findall(r'id="([^"]+)"', body))
    broken = sorted(set(re.findall(r'href="#([^"]+)"', body)) - ids)
    if broken:
        print("warning: links to missing headings:", ", ".join(broken))

    cover = COVER.format(today=date.today().strftime("%B %Y"))
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>Agentic AI from zero</title><style>{CSS}</style></head>"
        f"<body>{cover}{body}</body></html>"
    )


def main() -> None:
    browser = find_browser()
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "book.html"
        page.write_text(build_html(), encoding="utf-8")
        subprocess.run(
            [
                browser,
                "--headless",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--user-data-dir={Path(tmp) / 'profile'}",
                f"--print-to-pdf={OUT}",
                page.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=180,
        )
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
