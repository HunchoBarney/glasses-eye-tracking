"""Render synthetic 'hard' desktop content with headless Chrome.

(Edge's launcher exits before the headless screenshot is written, so Chrome is used.)

Writes, into OUT/content/:
  doc_chrome.png  2560x1440 light word-processor window around a blank page
  doc_body.png    1100 px wide, tall white page of text (scrolls inside the chrome)
  ide_chrome.png  2560x1440 dark code-editor window around a blank editor
  ide_body.png    tall dark code listing (scrolls inside the chrome)
  ide2_chrome.png / ide2_body.png  the same editor at 1920x1080 for the second monitor
Content rects are stored in layout.json. No real screen content is used, so
renders made from these are safe to publish.
"""
import html
import json
import re
import subprocess
import sys
from pathlib import Path

EDGE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
REPO = Path(__file__).resolve().parents[2]


def shoot(page, out, width, height):
    page_path = out.with_suffix(".html")
    page_path.write_text(page, encoding="utf-8")
    profile = out.parent / "edge-profile"
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    "--force-device-scale-factor=1", f"--user-data-dir={profile}",
                    f"--window-size={width},{height}", f"--screenshot={out}",
                    page_path.as_uri()], check=True, capture_output=True, timeout=120)
    page_path.unlink()


def doc_pages(out):
    text = (REPO / "DESIGN.md").read_text(encoding="utf-8")
    blocks = []
    for line in text.splitlines():
        line = line.strip().lstrip("-* ").replace("`", "")
        if not line:
            continue
        if line.startswith("#"):
            blocks.append(f"<h2>{html.escape(line.strip('# '))}</h2>")
        else:
            blocks.append(f"<p>{html.escape(line)}</p>")
    body = f"""<html><body style="margin:0;background:#fff;font-family:Calibri,'Segoe UI';color:#222">
<div style="padding:120px 130px;font-size:17px;line-height:1.55">
<h1 style="font-weight:400;font-size:34px">Eye tracking notes</h1>{''.join(blocks)}</div></body></html>"""
    shoot(body, out / "doc_body.png", 1100, 9000)
    ribbon = "".join(
        f"<div style='display:inline-block;margin:10px 18px;text-align:center;font-size:13px'>"
        f"<div style='width:30px;height:30px;margin:0 auto 6px;border-radius:5px;background:{c}'></div>{n}</div>"
        for n, c in [("Paste", "#c8a24a"), ("Cut", "#777"), ("Copy", "#888"), ("Bold", "#333"),
                     ("Italic", "#444"), ("Underline", "#555"), ("Font colour", "#c0392b"),
                     ("Highlight", "#f1c40f"), ("Bullets", "#666"), ("Numbering", "#666"),
                     ("Align left", "#777"), ("Centre", "#777"), ("Styles", "#2b579a"),
                     ("Find", "#555"), ("Replace", "#555"), ("Dictate", "#2b579a"),
                     ("Editor", "#2b579a"), ("Comments", "#888")])
    tabs = "".join(f"<span style='margin-right:28px'>{t}</span>" for t in
                   ["File", "Home", "Insert", "Draw", "Design", "Layout", "References", "Review", "View", "Help"])
    icons = "".join(f"<div style='display:inline-block;width:30px;height:30px;margin:9px 8px;border-radius:6px;background:{c}'></div>"
                    for c in ["#0078d4", "#e8a33d", "#2b579a", "#d24726", "#107c41", "#7719aa", "#0f6cbd", "#444"])
    chrome = f"""<html><body style="margin:0;width:2560px;height:1440px;background:#e6e6e6;font-family:'Segoe UI';overflow:hidden;position:relative">
<div style="height:40px;background:#2b579a;color:#fff;font-size:14px;line-height:40px;padding-left:20px">Eye tracking notes.docx - Writer<span style="float:right;margin-right:30px">&#8212;&nbsp;&nbsp;&nbsp;&#9744;&nbsp;&nbsp;&nbsp;&#10005;</span></div>
<div style="height:36px;background:#2b579a;color:#fff;font-size:14px;line-height:36px;padding-left:20px">{tabs}</div>
<div style="height:96px;background:#f5f5f5;border-bottom:1px solid #d0d0d0;white-space:nowrap">{ribbon}</div>
<div style="position:absolute;left:730px;top:190px;width:1100px;height:1180px;background:#fff;box-shadow:0 0 6px #aaa"></div>
<div style="position:absolute;right:0;top:172px;width:18px;height:1198px;background:#f0f0f0"><div style="margin:40px 3px;height:120px;background:#c2c2c2;border-radius:6px"></div></div>
<div style="position:absolute;left:0;bottom:48px;width:2560px;height:24px;background:#f3f3f3;font-size:12px;line-height:24px;color:#444;padding-left:20px">Page 3 of 14&nbsp;&nbsp;&nbsp;&nbsp;5,212 words&nbsp;&nbsp;&nbsp;&nbsp;English (United Kingdom)<span style="position:absolute;right:60px">Focus&nbsp;&nbsp;&nbsp;&nbsp;100%</span></div>
<div style="position:absolute;left:0;bottom:0;width:2560px;height:48px;background:#f0f0f0;border-top:1px solid #ddd;text-align:center">{icons}<span style="position:absolute;right:24px;top:6px;font-size:12px;text-align:right">8:17 PM<br>11/19/2026</span></div>
</body></html>"""
    shoot(chrome, out / "doc_chrome.png", 2560, 1440)
    return {"doc": {"rect": [730, 190, 1100, 1180]}}


KEYWORDS = r"\b(def|class|return|if|elif|else|for|while|in|not|and|or|import|from|as|with|try|except|raise|None|True|False|self|lambda|yield|is|pass|break|continue)\b"


def colour(line):
    escaped = html.escape(line)
    if line.strip().startswith("#"):
        return f"<span style='color:#6a9955'>{escaped}</span>"
    escaped = re.sub(r"(&quot;.*?&quot;|&#x27;.*?&#x27;)", r"<span style='color:#ce9178'>\1</span>", escaped)
    escaped = re.sub(KEYWORDS, r"<span style='color:#569cd6'>\1</span>", escaped)
    escaped = re.sub(r"\b(\d+(?:\.\d+)?)\b", r"<span style='color:#b5cea8'>\1</span>", escaped)
    escaped = re.sub(r"\b([a-z_][a-z0-9_]*)(?=\()", r"<span style='color:#dcdcaa'>\1</span>", escaped)
    return escaped


def ide_pages(out, name, width, height, source):
    lines = (REPO / source).read_text(encoding="utf-8").splitlines()[:330]
    code = "".join(f"<div><span style='display:inline-block;width:56px;color:#858585;text-align:right;margin-right:28px'>{i + 1}</span>{colour(l)}</div>"
                   for i, l in enumerate(lines))
    shoot(f"""<html><body style="margin:0;background:#1e1e1e;color:#d4d4d4;font-family:Consolas;font-size:{17 if width > 2000 else 14}px;line-height:{24 if width > 2000 else 19}px;white-space:pre">{code}</body></html>""",
          out / f"{name}_body.png", width - 400 if width > 2000 else width - 320, len(lines) * (24 if width > 2000 else 19) + 40)
    files = ["bindings", "  python", "    eyetrack_sdk", "      __init__.py", "      app_controller.py",
             "      capture.py", "      desktop.py", "      pupil_tracking.py", "      runtime.py",
             "      scene_geometry.py", "      tracking.py", "      world_gaze.py", "cmake", "include",
             "src", "  pupil.cpp", "  sdk.cpp", "tests", "tools", "AGENTS.md", "CMakeLists.txt", "DESIGN.md"]
    tree = "".join(f"<div style='white-space:pre'>{html.escape(f)}</div>" for f in files)
    side = 340 if width > 2000 else 260
    term = 300 if width > 2000 else 220
    top = 76
    term_lines = "".join(f"<div>{html.escape(t)}</div>" for t in [
        "PS C:\\code\\glasses-eye-tracking> python -m pytest tests/python -q",
        "........................................................................ [ 29%]",
        "........................................................................ [ 59%]",
        "........................................................................ [ 89%]",
        "...........................                                              [100%]",
        "243 passed in 41.22s", "PS C:\\code\\glasses-eye-tracking> "])
    icons = "".join(f"<div style='width:28px;height:28px;margin:18px auto;border:2px solid #858585;border-radius:5px'></div>" for _ in range(6))
    chrome = f"""<html><body style="margin:0;width:{width}px;height:{height}px;background:#1e1e1e;font-family:'Segoe UI';color:#ccc;font-size:13px;overflow:hidden;position:relative">
<div style="height:36px;background:#3c3c3c;line-height:36px;text-align:center">{source.split('/')[-1]} - glasses-eye-tracking - Code</div>
<div style="position:absolute;left:0;top:36px;width:56px;bottom:76px;background:#333333">{icons}</div>
<div style="position:absolute;left:56px;top:36px;width:{side - 56}px;bottom:76px;background:#252526;padding:10px 14px;line-height:24px">EXPLORER{tree}</div>
<div style="position:absolute;left:{side}px;top:36px;right:0;height:40px;background:#2d2d2d"><div style="display:inline-block;padding:0 26px;line-height:40px;background:#1e1e1e;color:#fff">{source.split('/')[-1]}</div><div style="display:inline-block;padding:0 26px;line-height:40px">runtime.py</div><div style="display:inline-block;padding:0 26px;line-height:40px">DESIGN.md</div></div>
<div style="position:absolute;left:{side}px;right:0;bottom:76px;height:{term}px;background:#1e1e1e;border-top:1px solid #444;font-family:Consolas;padding:10px 20px;line-height:22px">TERMINAL{term_lines}</div>
<div style="position:absolute;left:0;right:0;bottom:48px;height:28px;background:#007acc;color:#fff;line-height:28px;padding-left:16px">main&nbsp;&nbsp;&nbsp;&#10003; 0 &#9888; 0&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Ln 112, Col 9&nbsp;&nbsp;&nbsp;Spaces: 4&nbsp;&nbsp;&nbsp;UTF-8&nbsp;&nbsp;&nbsp;Python 3.13.7</div>
<div style="position:absolute;left:0;right:0;bottom:0;height:48px;background:#202020;text-align:center">{''.join(f"<div style='display:inline-block;width:28px;height:28px;margin:10px 8px;border-radius:6px;background:{c}'></div>" for c in ['#0078d4','#e8a33d','#3c8ee0','#d24726','#23a559','#7a5af8','#555'])}<span style="position:absolute;right:24px;top:6px;font-size:12px;text-align:right;color:#fff">8:17 PM<br>11/19/2026</span></div>
</body></html>"""
    shoot(chrome, out / f"{name}_chrome.png", width, height)
    editor_width = width - side - (60 if width > 2000 else 40)
    return {name: {"rect": [side, top, editor_width, height - top - 76 - term]}}


if __name__ == "__main__":
    out = Path(sys.argv[1]) / "content"
    out.mkdir(parents=True, exist_ok=True)
    layout = {}
    layout.update(doc_pages(out))
    layout.update(ide_pages(out, "ide", 2560, 1440, "bindings/python/eyetrack_sdk/pupil_tracking.py"))
    layout.update(ide_pages(out, "ide2", 1920, 1080, "bindings/python/eyetrack_sdk/world_gaze.py"))
    (out / "layout.json").write_text(json.dumps(layout, indent=1))
    print(layout)
