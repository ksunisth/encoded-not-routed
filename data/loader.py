"""Dataset loader for SciTabAlign+."""
import json
import os
import re

SCITAB_CHART_TYPES = ["basic_chart", "chart_symbol", "line_chart", "swapped_chart"]


def _resolve_root() -> str:
    env = os.environ.get("SCITABALIGN_ROOT")
    if env:
        return env
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "..", "format-matters", "tables-vs-charts")


def _abs_img(rel_path: str, root: str) -> str:
    suffix = rel_path[len("data/"):]   # strip leading 'data/'
    return os.path.join(root, "data", "scitab_align_plus", suffix)


def _format_table_text(column_names, content_values, caption: str) -> str:
    content_values = [[str(e) for e in row] for row in content_values]
    lines = ["col : " + " | ".join(str(c) for c in column_names)]
    for idx, row in enumerate(content_values, 1):
        lines.append(f"row {idx} : " + " | ".join(row))
    return f"Caption: {caption}\n\nTable Data:\n" + "\n".join(lines) + "\n"


def _fix_claim_caption(text: str) -> str:
    return re.sub(r"\bTable (?=\d)", "Figure ", text)


def load_scitab_table():
    root = _resolve_root()
    path = os.path.join(root, "data", "scitab_align_plus", "data.json")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    samples = []
    for item in raw:
        samples.append({
            "claim_id":            item["id"],
            "claim":               item["claim"],
            "label":               item["label"],
            "table_text":          _format_table_text(
                item["table_column_names"],
                item["table_content_values"],
                item["table_caption"],
            ),
            "table_caption":       item["table_caption"],
            "table_column_names":  item["table_column_names"],
            "table_content_values": item["table_content_values"],
            "explanation_cells":   item.get("explanation_cells", []),
            "paper_id":            item.get("paper_id", ""),
            "dataset":             "scitab",
            "format":              "table",
            "image_path":          None,
        })
    return samples


def load_scitab_charts(chart_type: str):
    assert chart_type in SCITAB_CHART_TYPES, \
        f"Unknown chart type: {chart_type}. Choose from {SCITAB_CHART_TYPES}"

    root = _resolve_root()
    path = os.path.join(root, "data", "scitab_align_plus", "data_img.json")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    chart_key = {
        "basic_chart":   "basic_chart",
        "chart_symbol":  "chart_symbol",
        "line_chart":    "line_chart",
        "swapped_chart": "swapped_chart",
    }[chart_type]

    samples = []
    for item in raw:
        img_rel = item["image_paths"].get(chart_key)
        if not img_rel:
            continue
        img_abs = _abs_img(img_rel, root)
        samples.append({
            "claim_id":            item["id"],
            "claim":               _fix_claim_caption(item["claim"]),
            "label":               item["label"],
            "table_text":          _format_table_text(
                item["table_column_names"],
                item["table_content_values"],
                item["table_caption"],
            ),
            "table_caption":       item["table_caption"],
            "table_column_names":  item["table_column_names"],
            "table_content_values": item["table_content_values"],
            "explanation_cells":   item.get("explanation_cells", []),
            "paper_id":            item.get("paper_id", ""),
            "dataset":             "scitab",
            "format":              chart_type,
            "image_path":          img_abs,
        })
    return samples


if __name__ == "__main__":
    table  = load_scitab_table()
    charts = load_scitab_charts("basic_chart")
    print(f"Table items:  {len(table)}")
    print(f"Chart items (basic_chart): {len(charts)}")
    print(f"Example claim: {charts[0]['claim'][:80]}...")
    print(f"Image path exists: {os.path.exists(charts[0]['image_path'])}")
