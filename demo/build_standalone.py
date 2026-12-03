"""Write a single-file replay page that carries the report's title, authors and course and links to the code.

The replay data, and the logo when one is given, are embedded, so the page opens from disk or as an
email attachment with no server. It uses the dark slide style of the presentation. Usage, from the
folder holding index.html:
  python build_standalone.py [--data REPLAY_JSON] [--logo LOGO_PNG] [--out OUT_HTML]
"""

import argparse
import base64
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "https://github.com/NYU-Txt2SQL/interactive-text2sql-paper"
TITLE = (
    "From Better SQL to Better Questions: Fine-Tuning and Reinforcement Learning "
    "for a 9B Interactive Text-to-SQL Agent"
)
AUTHORS = "Adam Wardak · Shanu Abrol · Sijie Feng"
EMAILS = "{aww6747, sa9944, sf4416}@nyu.edu"
COURSE = "Final project report, Generative AI, New York University, Fall 2026."

# One gutter and an 8-pixel spacing scale shared by the header, the two columns and the footer, so every
# edge lines up, plus the dark slide palette applied over the light page styles
STYLE = """
:root { --gutter: 32px; --s1: 8px; --s2: 16px; --s3: 24px; --s4: 32px; }
html, body { height: 100%; }
body { margin: 0; background: #172033; color: #DCE3EF; display: grid; grid-template-rows: auto minmax(0, 1fr) auto; }
.paper { display: flex; align-items: center; gap: var(--s4); padding: var(--s3) var(--gutter); border-bottom: 1px solid #2A3650; }
.paper .mark { flex: 0 0 300px; display: flex; }
.paper .mark img { height: 48px; width: auto; max-width: 300px; object-fit: contain; }
.paper .mark .name { font: 700 18px var(--display); letter-spacing: 2px; color: #F6F5F1; text-transform: uppercase; }
.paper .who { min-width: 0; padding-left: var(--s4); border-left: 1px solid #3A4660; display: flex; flex-direction: column; gap: 6px; }
.paper .kicker { font: 600 12px var(--text); letter-spacing: 2px; text-transform: uppercase; color: #E9A15F; margin: 0; }
.paper h1 { font: 700 24px/1.25 var(--display); color: #F6F5F1; margin: 0; }
.paper .meta { margin: 0; font-size: 15px; color: #BFC9DA; }
.paper .meta span + span::before { content: " · "; color: #5A6782; }
.app { height: auto; min-height: 0; padding: var(--s3) var(--gutter); gap: var(--s4); grid-template-columns: 300px minmax(0, 1fr); }
.rail { gap: var(--s1); }
.rail h1 { font: 600 12px var(--text); letter-spacing: 2px; text-transform: uppercase; color: #E9A15F; margin: 0 0 var(--s1); }
.main { gap: var(--s2); }
.task { gap: var(--s2); }
.card { padding: var(--s2) var(--s3); }
.summary { gap: var(--s2); padding-top: var(--s1); }
.summary h2 { font-size: 28px; }
.steps { flex: 1; gap: var(--s1); }
.site { display: flex; align-items: center; gap: var(--s3); padding: var(--s2) var(--gutter); border-top: 1px solid #2A3650; }
.site .footnote { flex: 1; margin: 0; font-size: 13px; color: #93A0B8; }
.site .code { margin: 0; font-size: 13px; color: #93A0B8; white-space: nowrap; }
.site a { color: #9DB7E8; font-weight: 600; text-decoration: none; border-bottom: 1px solid #5A6782; }
.site a:hover, .site a:focus-visible { color: #F6F5F1; border-bottom-color: #F6F5F1; }
.stage { border-color: #5A6782; background: #202B42; color: #DCE3EF; }
.stage.on { border-color: #F6F5F1; background: #F6F5F1; color: #172033; }
.stage:focus-visible, .controls button:focus-visible { outline-color: #9DB7E8; }
.chip.pass { background: #1E4D33; color: #A8E0BE; }
.chip.fail { background: #5A2424; color: #F2B8B8; }
.card { background: #202B42; border-color: #5A6782; }
.label { color: #93A0B8; }
.question { color: #F6F5F1; }
.hidden-fact { border-color: #E9A15F; background: #33291F; }
.hidden-fact p.fact { color: #F6F5F1; }
.summary h2 { color: #F6F5F1; }
.summary .meta { color: #DCE3EF; }
.controls button { border-color: #DCE3EF; background: #202B42; color: #F6F5F1; }
.controls button.primary { border-color: #E9A15F; background: #E9A15F; color: #172033; }
.tag.lookup { background: #2A3650; color: #DCE3EF; }
.tag.execute { background: #23406E; color: #CFE0FA; }
.tag.ask { background: #E9A15F; color: #172033; }
.tag.submit { background: #F6F5F1; color: #172033; }
.bubble { background: #202B42; border-color: #3A4660; }
.step.ask .bubble { border-color: #E9A15F; }
.action { color: #F6F5F1; }
.reply { color: #BFC9DA; }
.step.ask .reply { color: #E9A15F; }
.reply.pass { color: #8FD6A8; }
.reply.fail { color: #F2A3A3; }
@media (max-width: 800px) {
  body { display: block; }
  .paper, .site { flex-direction: column; align-items: flex-start; }
  .paper .mark { flex-basis: auto; }
  .paper .who { padding-left: 0; border-left: none; }
  .site .code { white-space: normal; }
}
"""


def build(data_path: Path, logo_path: Path | None, out: Path) -> None:
    """Write the standalone page to out from index.html, the replay JSON and an optional logo."""
    page = (HERE / "index.html").read_text()
    data = json.loads(data_path.read_text())
    if logo_path:
        logo = base64.b64encode(logo_path.read_bytes()).decode()
        mark = f'<img src="data:image/png;base64,{logo}" alt="New York University">'
    else:
        mark = '<span class="name">New York University</span>'
    header = f"""<header class="paper">
  <div class="mark">{mark}</div>
  <div class="who">
    <p class="kicker">Supplement · Decision replay for one task</p>
    <h1>{TITLE}</h1>
    <p class="meta"><span>{AUTHORS}</span><span>{EMAILS}</span></p>
    <p class="meta"><span>{COURSE}</span></p>
  </div>
</header>
"""
    footer = f"""<footer class="site">
  <p class="footnote" id="foot"></p>
  <p class="code">Code, data builds and analyses: <a href="{REPO}">github.com/NYU-Txt2SQL/interactive-text2sql-paper</a></p>
</footer>
"""
    page = re.sub(r"<title>.*?</title>", "<title>Hometown Decision Replay</title>", page, count=1)
    page = page.replace('<meta name="claude:viewport-fit-sides" content="cover">\n', "")
    page = (
        '<!doctype html>\n<html lang="en">\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f'<meta name="description" content="Replay of logged runs on one task, a supplement to {TITLE}.">\n'
        + page
    )
    edits = [
        ("color-scheme: light;", "color-scheme: dark;"),
        ("</style>", STYLE + "</style>"),
        ('<div class="app">', header + '<div class="app">'),
        ('    <p class="footnote" id="foot"></p>\n', ""),
        ("  </main>\n</div>\n", "  </main>\n</div>\n" + footer),
        ('run.system + ", " + run.about.toLowerCase()', 'run.system + " · " + run.about'),
    ]
    for old, new in edits:
        assert page.count(old) == 1, old
        page = page.replace(old, new)

    # The page normally fetches its JSON, which a browser blocks for a file opened from disk
    fetch = re.compile(r"const res = await fetch\([^)]*\);.*?data = await res\.json\(\);", re.S)
    assert len(fetch.findall(page)) == 1
    page = fetch.sub('data = JSON.parse(document.getElementById("replay-data").textContent);', page)
    embedded = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    assert page.count("<script>") == 1
    page = page.replace(
        "<script>",
        f'<script type="application/json" id="replay-data">{embedded}</script>\n<script>',
    )
    # The replay must never carry the benchmark's reference answer
    assert '"sol_sql"' not in page and '"test_cases"' not in page
    out.write_text(page)
    print("wrote", out, len(page), "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=HERE / "bird_dev_1364.json")
    parser.add_argument(
        "--logo", type=Path, help="white logo PNG for the header, embedded in the page"
    )
    parser.add_argument("--out", type=Path, default=HERE / "hometown_decision_replay.html")
    args = parser.parse_args()
    build(args.data, args.logo, args.out)
