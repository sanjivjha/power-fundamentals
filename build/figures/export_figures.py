"""Build and check every figure listed in images/manifest.yaml. See docs/figure-style-guide.md.

    python build/figures/export_figures.py            # all chapters
    python build/figures/export_figures.py --chapter 5
    python build/figures/export_figures.py --check     # check only, no rebuild

Exporters: .py (runs the script), .svg (CairoSVG), .drawio (draw.io desktop CLI),
.mmd (Mermaid CLI, mmdc). Missing tools are reported, not silently skipped.
"""
import argparse, shutil, subprocess, sys
from pathlib import Path
import yaml
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
MIN_WIDTH = {"full": 1800, "half": 870}
DPI = 300


def export(entry):
    src = REPO / entry["source"]
    out = REPO / "images" / f"ch{entry['chapter']:02d}"
    out.mkdir(parents=True, exist_ok=True)
    png, svg = out / f"{entry['id']}.png", out / f"{entry['id']}.svg"
    ext = src.suffix.lower()
    if ext == ".py":
        subprocess.run([sys.executable, str(src)], check=True, cwd=src.parent,
                       env={**__import__("os").environ, "PYTHONPATH": str(REPO / "build" / "figures")})
    elif ext == ".svg":
        import cairosvg
        shutil.copy(src, svg)
        width_px = MIN_WIDTH[entry.get("placement", "full")]
        cairosvg.svg2png(url=str(src), write_to=str(png), output_width=width_px, dpi=DPI)
    elif ext == ".drawio":
        tool = shutil.which("drawio") or shutil.which("draw.io")
        if not tool:
            return "draw.io CLI not found; install draw.io desktop"
        subprocess.run([tool, "-x", "-f", "png", "--scale", "2", "-o", str(png), str(src)], check=True)
        subprocess.run([tool, "-x", "-f", "svg", "-o", str(svg), str(src)], check=True)
    elif ext == ".mmd":
        tool = shutil.which("mmdc")
        if not tool:
            return "Mermaid CLI (mmdc) not found; npm install -g @mermaid-js/mermaid-cli"
        subprocess.run([tool, "-i", str(src), "-o", str(png), "-w", "1800", "-s", "2", "-b", "white"], check=True)
        subprocess.run([tool, "-i", str(src), "-o", str(svg)], check=True)
    elif entry.get("type") == "screenshot":
        shutil.copy(src, png)
    else:
        return f"unknown source type {ext}"
    return None


def check(entry):
    problems = []
    png = REPO / "images" / f"ch{entry['chapter']:02d}" / f"{entry['id']}.png"
    if not png.exists():
        return ["PNG missing"]
    w = Image.open(png).size[0]
    need = MIN_WIDTH[entry.get("placement", "full")]
    if w < need:
        problems.append(f"width {w}px below {need}px")
    num = entry["id"].split("_")
    expected = f"Figure {int(num[1])}.{int(num[2])}:"
    if not entry.get("caption", "").startswith(expected):
        problems.append(f"caption should start with '{expected}'")
    for key in ("alt_text", "license"):
        if not entry.get(key):
            problems.append(f"{key} missing")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chapter", type=int)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    manifest = yaml.safe_load(open(REPO / "images" / "manifest.yaml")) or []
    entries = [e for e in manifest if a.chapter is None or e["chapter"] == a.chapter]
    failed = 0
    for e in entries:
        err = None if a.check else export(e)
        issues = ([err] if err else []) + check(e)
        print(f"{'OK  ' if not issues else 'FAIL'} {e['id']}  {'; '.join(issues)}")
        failed += bool(issues)
    print(f"{len(entries) - failed}/{len(entries)} figures pass")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
