"""Static, escaped HTML research summaries and deterministic mask overlays."""
import html
import json
from pathlib import Path
import numpy as np
from PIL import Image


def overlay(rgb, mask, alpha=.4, unknown=255):
    rgb, mask = np.asarray(rgb), np.asarray(mask)
    if rgb.shape[:2] != mask.shape or rgb.shape[-1] != 3 or not 0 <= alpha <= 1:
        raise ValueError("Overlay requires aligned RGB/mask arrays and alpha in [0,1]")
    # Arithmetic palette avoids global RNG state and remains consistent across runs.
    ids = np.arange(256, dtype=np.uint32)
    palette = np.stack([(ids*67+31)%256, (ids*137+89)%256, (ids*197+47)%256], axis=1)
    colored = palette[np.clip(mask, 0, 255).astype(int)]
    result = rgb.astype(float).copy()
    valid = (mask != unknown) & (mask != 0)
    result[valid] = (1-alpha)*result[valid] + alpha*colored[valid]
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))


def write_report(evaluations, output):
    sections = []
    for path in evaluations:
        with open(path, encoding="utf-8") as stream:
            source = json.load(stream)
        title = html.escape(str(source.get("task", Path(path).stem)))
        metrics = source.get("metrics", source.get("audit"))
        if metrics is None:
            metrics = {key: value for key, value in source.items()
                       if isinstance(value, (int, float)) or key.endswith("_f1") or key.endswith("_pq")}
        cells = []
        for name, value in metrics.items():
            formatted = f"{value:.5g}" if isinstance(value, float) else json.dumps(value, ensure_ascii=False)
            cells.append(f"<tr><th>{html.escape(name)}</th><td>{html.escape(formatted)}</td></tr>")
        facts = {key: source.get(key) for key in ("split", "unit", "checkpoint_sha256", "manifest_sha256")}
        sections.append(f"<section><h2>{title}</h2><p>{html.escape(str(path))}</p><table>{''.join(cells)}</table>"
                        f"<details><summary>Provenance</summary><pre>{html.escape(json.dumps(facts, indent=2))}</pre></details></section>")
    document = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HistoScale-BRCA experiment report</title>
<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1050px;margin:48px auto;padding:0 24px;color:#18313b;background:#f5f7f8}
h1{font-size:2rem}section{background:white;padding:24px;margin:24px 0;border:1px solid #d6dfe3;border-radius:10px}
table{border-collapse:collapse;width:100%;table-layout:fixed}th,td{padding:10px;border-bottom:1px solid #ddd;text-align:left;overflow-wrap:anywhere}th{width:35%}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>
<h1>HistoScale-BRCA</h1><p>Research experiment evidence. Values below come from supplied evaluation artifacts.
The report does not establish clinical validity.</p>""" + "".join(sections) + "</html>"
    target = Path(output)
    if target.exists():
        raise FileExistsError("Choose a new report path")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(document, encoding="utf-8")
