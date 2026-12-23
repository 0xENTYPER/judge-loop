"""Draws media/timeline.png from a real run of the scripted demo: which worker ran when, what the judge
said, and what was retried.  python tools/make_figures.py   (needs playwright)"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FONTS = Path(__file__).resolve().parent / "fonts"
PAPER, DOT, INK, SOFT, PURPLE, WASH = "#f3f1f4", "#dccfe5", "#2c2132", "#5d5166", "#7748b8", "#eaddef"


def page(body: str, number: int, name: str, tagline: str, height: int = 750) -> str:
    """A 1200px-wide figure: dotted paper, a framed plate with an offset shadow, and a caption line."""
    face = "".join(
        f"@font-face{{font-family:OS;font-weight:{w};font-style:{s};src:url('{(FONTS / f).as_uri()}')}}"
        for w, s, f in ((400, "normal", "old-standard-tt-latin-400-normal.woff2"),
                        (400, "italic", "old-standard-tt-latin-400-italic.woff2"),
                        (700, "normal", "old-standard-tt-latin-700-normal.woff2")))
    return f"""<!doctype html><meta charset="utf-8"><style>{face}
*{{box-sizing:border-box}}html,body{{margin:0}}
body{{width:1200px;height:{height}px;background:{PAPER};background-image:radial-gradient({DOT} 1.2px,transparent 1.3px);
background-size:24px 24px;font-family:OS,Georgia,serif;color:{INK};position:relative;overflow:hidden}}
.plate{{position:absolute;left:64px;top:54px;width:1072px;height:{height - 198}px;background:{PAPER};border:2px solid {INK}}}
.shadow{{position:absolute;left:80px;top:70px;width:1072px;height:{height - 198}px;border:1.5px solid {PURPLE};
background:{WASH};background-image:radial-gradient({DOT} 1px,transparent 1.1px);background-size:6px 6px}}
.cap{{position:absolute;left:64px;bottom:34px;font-size:34px;letter-spacing:.5px}}.cap b{{font-weight:700}}
.cap i{{color:{PURPLE};margin-left:10px}}
</style><div class="shadow"></div><div class="plate">{body}</div>
<div class="cap"><b>Figure {number}. {name}.</b><i>{tagline}</i></div>"""


def render(html: str, out: Path, height: int = 750) -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        tab = browser.new_page(viewport={"width": 1200, "height": height})
        tab.set_content(html)
        tab.evaluate("document.fonts.ready")
        tab.screenshot(path=str(out))
        browser.close()


def figure(number: int = 1) -> str:
    from judge_loop.graph import run
    from judge_loop.scripted import demo_models

    state = run("Explain the three parts of an agent stack", demo_models(delay=0.3))
    work = [e for e in state["events"] if e["node"] == "worker"]
    judged = [e for e in state["events"] if e["node"] == "judge"]
    t0 = min(e["started"] for e in work)
    total = max(e["started"] + e["seconds"] for e in work) - t0
    titles = {s["id"]: s["title"] for s in state["plan"]}
    x0, width, top, lane = 250, 690, 170, 92
    sx = lambda t: x0 + width * (t - t0) / total
    parts = ['<defs><pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
             f'<rect width="8" height="8" fill="#e4dfe8"/><rect width="3" height="8" fill="#b9b1c1"/></pattern></defs>',
             '<text x="40" y="62" font-size="33" font-weight="700">One run: three workers, two failures, both recovered</text>',
             f'<text x="40" y="96" font-size="21" fill="{SOFT}">scripted demo; each round runs its workers at the same time, '
             f'only failed subtasks go again</text>']
    for tick in range(0, int(total * 10) + 1, 2):                      # axis: every 0.2 s
        x = sx(t0 + tick / 10)
        parts.append(f'<line x1="{x:.1f}" y1="{top - 22}" x2="{x:.1f}" y2="{top + lane * 3 - 26}" stroke="{INK}" stroke-opacity=".13"/>'
                     f'<text x="{x:.1f}" y="{top + lane * 3 - 2}" font-size="17" fill="{SOFT}" text-anchor="middle">{tick / 10:.1f} s</text>')
    for i, sub in enumerate(state["plan"]):
        y = top + i * lane
        parts.append(f'<text x="{x0 - 20}" y="{y + 12}" font-size="22" text-anchor="end">worker {i + 1}</text>'
                     f'<text x="{x0 - 20}" y="{y + 34}" font-size="17" fill="{SOFT}" text-anchor="end">{titles[sub["id"]]}</text>')
        for e in (e for e in work if e["subtask"] == sub["id"]):
            a, b = sx(e["started"]), sx(e["started"] + e["seconds"])
            crashed = e["outcome"] == "error"
            verdict = next(j for j in judged if j["subtask"] == sub["id"] and j["attempt"] == e["attempt"])
            parts.append(f'<rect x="{a + 1:.1f}" y="{y - 8}" width="{b - a - 28:.1f}" height="24" rx="4" '
                         f'fill="{"url(#hatch)" if crashed else PURPLE}"/>')
            note = "timed out" if crashed else ("passed" if verdict["outcome"] == "pass" else f"rejected, score {verdict['score']}")
            mark = "✓" if verdict["outcome"] == "pass" else "✗"
            parts.append(f'<text x="{a + 1:.1f}" y="{y + 38}" font-size="17" fill="{SOFT}">attempt {e["attempt"]}: {note}</text>'
                         f'<circle cx="{b - 13:.1f}" cy="{y + 4}" r="11" fill="{PAPER}" stroke="{INK}" stroke-width="1.5"/>'
                         f'<text x="{b - 13:.1f}" y="{y + 10}" font-size="16" text-anchor="middle" font-family="sans-serif">{mark}</text>')
    ly = top + lane * 3 + 44
    parts.append(f'<rect x="{x0}" y="{ly - 13}" width="30" height="16" rx="3" fill="{PURPLE}"/>'
                 f'<text x="{x0 + 40}" y="{ly}" font-size="18" fill="{SOFT}">worker returned a draft</text>'
                 f'<rect x="{x0 + 250}" y="{ly - 13}" width="30" height="16" rx="3" fill="url(#hatch)"/>'
                 f'<text x="{x0 + 290}" y="{ly}" font-size="18" fill="{SOFT}">worker crashed</text>'
                 f'<circle cx="{x0 + 450}" cy="{ly - 5}" r="9" fill="{PAPER}" stroke="{INK}" stroke-width="1.5"/>'
                 f'<text x="{x0 + 468}" y="{ly}" font-size="18" fill="{SOFT}">judge verdict (✓ pass, ✗ fail)</text>')
    svg = f'<svg width="1068" height="548" viewBox="0 0 1068 548" font-family="OS,Georgia,serif" fill="{INK}">{"".join(parts)}</svg>'
    return page(svg, number, "judge-loop", "plan, work in parallel, judge, retry")


if __name__ == "__main__":
    number = int(sys.argv[1]) if len(sys.argv) > 1 else 1          # optional: figure number, output path
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "media" / "timeline.png"
    render(figure(number), out)
    print(out)
