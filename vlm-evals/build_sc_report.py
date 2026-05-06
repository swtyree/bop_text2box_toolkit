"""Build a PDF debug report for a single SC (simple_cube) style 3D run.

The SC prompt parameterizes each object with just three intuitive scalars:

    center_2d    — projected 3D center on a 0..1000 (xy) image grid
    size_mm      — cube side length in millimeters
    distance_mm  — Euclidean range from camera to object center

After ``parse_3d_response`` these are stored in canonical (R=I, t, size=[s,s,s])
form, from which we recover the three SC quantities for visualisation:

    projected center  →  project(K, t)
    distance_mm       →  ‖t‖₂
    size_mm           →  size[0]

Report structure:
  Page 1   — run summary: config + headline stats table + two scatter plots
             (pred vs GT distance, pred vs GT size), one point per matched pair
  Pages 2+ — per-query pages: cropped SC debug image + per-pair detail table

Usage::

    python build_sc_report.py \\
        --run-dir outputs/gemini_SC_run \\
        --out     outputs/gemini_SC_run/sc_report.pdf
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from reportlab.lib.colors import HexColor, black, grey, white, lightgrey
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

logger = logging.getLogger("build_sc_report")

# ---------------------------------------------------------------------------
# Page geometry
# ---------------------------------------------------------------------------

PAGE_W, PAGE_H = A4          # 595 x 842 pt (portrait A4)
MARGIN = 28
COL_GAP = 6

# ---------------------------------------------------------------------------
# ReportLab paragraph styles
# ---------------------------------------------------------------------------

STYLE_TITLE = ParagraphStyle(
    "title", fontName="Helvetica-Bold", fontSize=16, leading=20,
    textColor=HexColor("#0a2e66"), spaceAfter=6,
)
STYLE_H1 = ParagraphStyle(
    "h1", fontName="Helvetica-Bold", fontSize=12, leading=15,
    textColor=HexColor("#0a4595"), spaceAfter=4,
)
STYLE_H2 = ParagraphStyle(
    "h2", fontName="Helvetica-Bold", fontSize=10, leading=12,
    textColor=HexColor("#222222"), spaceAfter=2,
)
STYLE_BODY = ParagraphStyle(
    "body", fontName="Helvetica", fontSize=9, leading=12,
    textColor=HexColor("#111111"),
)
STYLE_BODY_SM = ParagraphStyle(
    "bodysm", fontName="Helvetica", fontSize=8, leading=10,
    textColor=HexColor("#333333"),
)
STYLE_MONO = ParagraphStyle(
    "mono", fontName="Courier", fontSize=8, leading=10,
    textColor=HexColor("#222222"),
)
STYLE_METRIC = ParagraphStyle(
    "metric", fontName="Helvetica-Bold", fontSize=8, leading=10,
    textColor=HexColor("#0b3d12"), alignment=TA_CENTER,
)
STYLE_METRIC_BAD = ParagraphStyle(
    "metric_bad", fontName="Helvetica-Bold", fontSize=8, leading=10,
    textColor=HexColor("#7a0e0e"), alignment=TA_CENTER,
)
STYLE_COL_HDR = ParagraphStyle(
    "col", fontName="Helvetica-Bold", fontSize=9, leading=11,
    textColor=white, alignment=TA_CENTER,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _escape_xml(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _fmt(v, digits: int = 1, suffix: str = "") -> str:
    if v is None:
        return "—"
    try:
        if np.isnan(v):
            return "nan"
        if not np.isfinite(v):
            return "inf"
        return f"{v:.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return str(v)


def _load_font_pil(size: int) -> ImageFont.FreeTypeFont:
    for f in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]:
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _load_records(run_dir: Path) -> list[dict]:
    """Load all per-query records from the run directory."""
    for name in ("per_query_records.jsonl",):
        p = run_dir / name
        if p.exists():
            records = []
            with open(p) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
            return records
    logger.warning("No per_query_records.jsonl in %s", run_dir)
    return []


def _geomean_size(size) -> float:
    s = np.asarray(size, dtype=np.float64)
    return float(np.cbrt(np.prod(np.maximum(np.abs(s), 1e-9))))


# ---------------------------------------------------------------------------
# SC pair extraction
# ---------------------------------------------------------------------------


def _extract_sc_pairs(records: list[dict]) -> list[dict]:
    """For every (pred, nearest-GT) pairing across all queries, extract the
    SC-interpretable scalars.

    Returns a list of dicts with keys:
      qid, pred_idx, gt_idx,
      pred_dist_mm, gt_dist_mm,        # ‖t‖ for pred and GT
      pred_size_mm, gt_size_mm,        # size[0] for pred, geomean for GT
      dist_err_mm,                     # pred_dist - gt_dist (signed)
      size_ratio,                      # pred_size / gt_size
      pred_center_px, gt_center_px,    # (u, v) pixels (or None if behind camera)
      intrinsics, image_width, image_height,
    """
    pairs = []
    for rec in records:
        qid = int(rec.get("query_id", -1))
        preds = rec.get("pred_3d") or []
        gts   = rec.get("gt_boxes_3d") or []
        K_list = rec.get("intrinsics") or [1, 1, 0, 0]
        W = int(rec.get("image_width",  0))
        H = int(rec.get("image_height", 0))
        fx, fy, cx, cy = [float(v) for v in K_list[:4]]

        def _project_t(t):
            t_arr = np.asarray(t, dtype=np.float64).reshape(3)
            if t_arr[2] <= 0:
                return None
            u = fx * t_arr[0] / t_arr[2] + cx
            v = fy * t_arr[1] / t_arr[2] + cy
            return float(u), float(v)

        gt_ts = [np.asarray(g["t"], dtype=np.float64).reshape(3) for g in gts]

        for pi, p in enumerate(preds):
            t_p = np.asarray(p["t"], dtype=np.float64).reshape(3)
            dist_p = float(np.linalg.norm(t_p))
            sz_p   = float(np.asarray(p["size"], dtype=np.float64)[0])

            # Nearest GT by 3D centre distance
            best_gi, best_d3 = 0, float("inf")
            for gi, t_g in enumerate(gt_ts):
                d3 = float(np.linalg.norm(t_p - t_g))
                if d3 < best_d3:
                    best_d3, best_gi = d3, gi

            if not gts:
                continue
            g_best = gts[best_gi]
            t_g = gt_ts[best_gi]
            dist_g = float(np.linalg.norm(t_g))
            sz_g   = _geomean_size(g_best["size"])

            pairs.append({
                "qid":         qid,
                "pred_idx":    pi,
                "gt_idx":      best_gi,
                "pred_dist_mm": dist_p,
                "gt_dist_mm":   dist_g,
                "pred_size_mm": sz_p,
                "gt_size_mm":   sz_g,
                "dist_err_mm":  dist_p - dist_g,
                "size_ratio":   sz_p / sz_g if sz_g > 1e-6 else float("nan"),
                "pred_center_px": _project_t(t_p),
                "gt_center_px":   _project_t(t_g),
                "intrinsics": K_list,
                "image_width": W,
                "image_height": H,
            })
    return pairs


# ---------------------------------------------------------------------------
# PIL scatter plot
# ---------------------------------------------------------------------------


def _draw_scatter(
    x_vals: list[float],
    y_vals: list[float],
    title: str,
    xlabel: str,
    ylabel: str,
    img_size: int = 380,
) -> Image.Image:
    """Scatter plot of (x_vals, y_vals) rendered as a PIL image.

    A y=x diagonal is drawn as a light grey reference line.
    Points are red filled circles.
    """
    PAD_L = 58   # left (y-axis labels)
    PAD_B = 42   # bottom (x-axis labels)
    PAD_T = 28   # top (title)
    PAD_R = 14   # right

    plot_w = img_size - PAD_L - PAD_R
    plot_h = img_size - PAD_T - PAD_B

    im = Image.new("RGB", (img_size, img_size), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    fnt_sm = _load_font_pil(10)
    fnt_md = _load_font_pil(11)

    valid = [(x, y) for x, y in zip(x_vals, y_vals)
             if x is not None and y is not None
             and np.isfinite(x) and np.isfinite(y)]

    if not valid:
        draw.text((PAD_L, img_size // 2), "no data", fill=(150, 150, 150), font=fnt_md)
        return im

    all_v = [v for pt in valid for v in pt]
    vmin, vmax = min(all_v), max(all_v)
    if vmin == vmax:
        vmin -= 1.0
        vmax += 1.0
    pad_v = (vmax - vmin) * 0.08
    vmin -= pad_v
    vmax += pad_v

    def to_px(x, y):
        px = PAD_L + (x - vmin) / (vmax - vmin) * plot_w
        py = PAD_T + plot_h - (y - vmin) / (vmax - vmin) * plot_h
        return int(px), int(py)

    # Axes
    ax_orig = to_px(vmin, vmin)
    draw.line([to_px(vmin, vmin), to_px(vmax, vmin)], fill=(0, 0, 0), width=1)  # x-axis
    draw.line([to_px(vmin, vmin), to_px(vmin, vmax)], fill=(0, 0, 0), width=1)  # y-axis

    # y=x diagonal (ideal prediction line)
    draw.line([to_px(vmin, vmin), to_px(vmax, vmax)],
              fill=(180, 180, 180), width=1)

    # Tick marks and labels (3 ticks each axis)
    tick_vals = [vmin + (vmax - vmin) * f for f in [0.25, 0.5, 0.75]]
    for v in tick_vals:
        # x-axis tick
        tx, ty = to_px(v, vmin)
        draw.line([(tx, ty), (tx, ty + 4)], fill=(0, 0, 0), width=1)
        draw.text((tx - 16, ty + 6), f"{v:.0f}", fill=(80, 80, 80), font=fnt_sm)
        # y-axis tick
        tx2, ty2 = to_px(vmin, v)
        draw.line([(tx2 - 4, ty2), (tx2, ty2)], fill=(0, 0, 0), width=1)
        draw.text((2, ty2 - 5), f"{v:.0f}", fill=(80, 80, 80), font=fnt_sm)

    # Data points
    DOT_R = 4
    for x, y in valid:
        px, py = to_px(x, y)
        draw.ellipse([px - DOT_R, py - DOT_R, px + DOT_R, py + DOT_R],
                     fill=(210, 50, 50), outline=(140, 0, 0))

    # Axis labels + title
    draw.text((PAD_L + plot_w // 2 - 30, img_size - PAD_B + 14),
              xlabel, fill=(40, 40, 40), font=fnt_sm)
    draw.text((2, PAD_T + plot_h // 2 - 20),
              ylabel, fill=(40, 40, 40), font=fnt_sm)
    draw.text((PAD_L, 6), title, fill=(0, 0, 0), font=fnt_md)

    # y=x legend
    draw.text((to_px(vmax, vmax)[0] - 28, to_px(vmax, vmax)[1] - 14),
              "y=x", fill=(160, 160, 160), font=fnt_sm)

    return im


def _pil_to_rl_image(pil_img: Image.Image, max_w: float, max_h: float) -> RLImage:
    """Convert a PIL image to a ReportLab Image object (via BytesIO)."""
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=88)
    buf.seek(0)
    iw, ih = pil_img.size
    scale = min(max_w / iw, max_h / ih)
    return RLImage(buf, width=iw * scale, height=ih * scale)


# ---------------------------------------------------------------------------
# Debug image loading helpers
# ---------------------------------------------------------------------------


def _detect_image_region(pil: Image.Image) -> tuple[int, int]:
    """Return (top, bot) of the photo strip inside a save_debug_* canvas."""
    arr = np.array(pil.convert("RGB"))
    H = arr.shape[0]
    near_white = (arr > 240).all(axis=-1)
    frac_non_white = 1.0 - near_white.mean(axis=1)
    kernel = np.ones(9) / 9
    frac_smooth = np.convolve(frac_non_white, kernel, mode="same")
    in_img = frac_smooth > 0.35
    best = (0, H, 0)
    i = 0
    while i < H:
        if in_img[i]:
            j = i
            while j < H and in_img[j]:
                j += 1
            if j - i > best[2]:
                best = (i, j, j - i)
            i = j
        else:
            i += 1
    pad = 5
    return max(0, best[0] - pad), min(H, best[1] + pad)


def _load_debug_image(path: Path, max_w: float, max_h: float,
                      crop_strips: bool = True) -> RLImage | Paragraph:
    if not path.exists():
        return Paragraph("(no debug image)", STYLE_BODY_SM)
    try:
        im = Image.open(path)
        if crop_strips:
            top, bot = _detect_image_region(im)
            im = im.crop((0, top, im.size[0], bot)).convert("RGB")
        iw, ih = im.size
        scale = min(max_w / iw, max_h / ih)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=82)
        buf.seek(0)
        return RLImage(buf, width=iw * scale, height=ih * scale)
    except Exception as e:
        logger.warning("Failed to load debug image %s: %s", path, e)
        return Paragraph(f"(image error: {e})", STYLE_BODY_SM)


# ---------------------------------------------------------------------------
# Summary stats
# ---------------------------------------------------------------------------


def _summary_stats(pairs: list[dict]) -> dict:
    if not pairs:
        return {}

    def _safe_arr(key):
        vals = [p[key] for p in pairs
                if p.get(key) is not None and np.isfinite(p[key])]
        return np.array(vals) if vals else np.array([])

    dist_err  = _safe_arr("dist_err_mm")
    size_ratio = _safe_arr("size_ratio")

    stats: dict = {"n_pairs": len(pairs)}
    if dist_err.size:
        stats["dist_err_mean_mm"]   = float(np.mean(dist_err))
        stats["dist_err_median_mm"] = float(np.median(dist_err))
        stats["dist_err_mae_mm"]    = float(np.mean(np.abs(dist_err)))
        stats["dist_err_rmse_mm"]   = float(np.sqrt(np.mean(dist_err ** 2)))
    if size_ratio.size:
        stats["size_ratio_mean"]   = float(np.mean(size_ratio))
        stats["size_ratio_median"] = float(np.median(size_ratio))
        log_ratio = np.log(np.maximum(size_ratio, 1e-9))
        stats["size_log_err_mean"] = float(np.mean(np.abs(log_ratio)))

    return stats


# ---------------------------------------------------------------------------
# Page 1 — overview
# ---------------------------------------------------------------------------


def _page1_overview(
    run_dir: Path,
    records: list[dict],
    pairs: list[dict],
    plot_dir: Path,
) -> list:
    """Build the overview page story elements."""
    story: list = []

    # Title
    story.append(Paragraph("SC (Simple Cube) 3D Debug Report", STYLE_TITLE))

    # Run config from first record
    cfg_lines: list[str] = []
    if records:
        r0 = records[0]
        cfg_lines = [
            f"Run directory: {run_dir}",
            f"Model:         {r0.get('model', '?')}",
            f"Style 3D:      {r0.get('style_3d', '?')}",
            f"Conv 3D:       {r0.get('conv_3d', '?')}",
            f"N queries:     {len(records)}",
            f"N pred-GT pairs: {len(pairs)}",
        ]
    for line in cfg_lines:
        story.append(Paragraph(_escape_xml(line), STYLE_BODY_SM))
    story.append(Spacer(1, 8))

    # Headline metrics from summary.json if available
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text())
            fe = summary.get("full_eval") or {}
            psa = summary.get("per_sample_avg") or {}
            story.append(Paragraph("Official evaluation metrics", STYLE_H1))
            metric_rows = [["Metric", "Value"]]
            for k in ("AP3D@25", "AP3D@50", "AR3D", "ACD3D_mm"):
                v = fe.get(k) or fe.get(k.lower())
                if v is not None:
                    metric_rows.append([k, _fmt(v, digits=3)])
            for k in ("ACD3D_mm", "AP3D@25", "AP3D@50", "AR3D"):
                v = psa.get(k) or psa.get(k.lower())
                if v is not None and not any(row[0] == k for row in metric_rows[1:]):
                    metric_rows.append([k + " (per-sample avg)", _fmt(v, digits=3)])
            if len(metric_rows) > 1:
                tbl = Table(metric_rows, colWidths=[220, 120])
                tbl.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), HexColor("#0a4595")),
                    ("TEXTCOLOR",  (0, 0), (-1, 0), white),
                    ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE",   (0, 0), (-1, -1), 9),
                    ("GRID",       (0, 0), (-1, -1), 0.25, grey),
                    ("LEFTPADDING",  (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING",   (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING",(0, 0), (-1, -1), 3),
                ]))
                story.append(tbl)
                story.append(Spacer(1, 8))
        except Exception as e:
            logger.warning("Could not read summary.json: %s", e)

    # SC-specific stats
    stats = _summary_stats(pairs)
    if stats:
        story.append(Paragraph("SC-specific error statistics", STYLE_H1))
        story.append(Paragraph(
            "Distance error = pred ‖t‖ − GT ‖t‖ (signed, mm). "
            "Size ratio = pred size_mm / GT geometric-mean size (ideal = 1.0). "
            "Each pair matches a prediction to its nearest GT by 3D centre distance.",
            STYLE_BODY_SM,
        ))
        story.append(Spacer(1, 4))
        stat_rows = [["Statistic", "Value"]]
        stat_rows += [
            ["N pred-GT pairs",         str(stats.get("n_pairs", 0))],
            ["Distance MAE (mm)",       _fmt(stats.get("dist_err_mae_mm"), 1)],
            ["Distance RMSE (mm)",      _fmt(stats.get("dist_err_rmse_mm"), 1)],
            ["Distance mean err (mm)",  _fmt(stats.get("dist_err_mean_mm"), 1)],
            ["Distance median err (mm)",_fmt(stats.get("dist_err_median_mm"), 1)],
            ["Size ratio mean",         _fmt(stats.get("size_ratio_mean"), 2)],
            ["Size ratio median",       _fmt(stats.get("size_ratio_median"), 2)],
            ["Size |log-ratio| mean",   _fmt(stats.get("size_log_err_mean"), 3)],
        ]
        tbl = Table(stat_rows, colWidths=[220, 120])
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), HexColor("#0a4595")),
            ("TEXTCOLOR",  (0, 0), (-1, 0), white),
            ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",   (0, 0), (-1, -1), 9),
            ("GRID",       (0, 0), (-1, -1), 0.25, grey),
            ("LEFTPADDING",  (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING",   (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING",(0, 0), (-1, -1), 3),
        ]))
        story.append(tbl)
        story.append(Spacer(1, 10))

    # Scatter plots
    story.append(Paragraph("Scatter plots: predicted vs ground-truth", STYLE_H1))
    story.append(Paragraph(
        "Each point is one pred-GT pair. Grey diagonal = perfect prediction. "
        "Green dot = GT centre; orange dot = pred centre (colours match the "
        "per-query debug images).",
        STYLE_BODY_SM,
    ))
    story.append(Spacer(1, 6))

    if pairs:
        pred_dists = [p["pred_dist_mm"] for p in pairs]
        gt_dists   = [p["gt_dist_mm"]   for p in pairs]
        pred_sizes = [p["pred_size_mm"] for p in pairs]
        gt_sizes   = [p["gt_size_mm"]   for p in pairs]

        scatter_dist = _draw_scatter(
            pred_dists, gt_dists,
            title="Distance: pred vs GT",
            xlabel="GT ‖t‖ (mm)",
            ylabel="pred ‖t‖ (mm)",
        )
        scatter_size = _draw_scatter(
            pred_sizes, gt_sizes,
            title="Size: pred vs GT",
            xlabel="GT geomean size (mm)",
            ylabel="pred size_mm",
        )

        # Embed side by side
        avail_w = PAGE_W - 2 * MARGIN
        cell_w  = (avail_w - COL_GAP) / 2
        cell_h  = 220.0
        tbl = Table(
            [[_pil_to_rl_image(scatter_dist, cell_w - 4, cell_h),
              _pil_to_rl_image(scatter_size, cell_w - 4, cell_h)]],
            colWidths=[cell_w, cell_w],
        )
        tbl.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ALIGN",  (0, 0), (-1, -1), "CENTER"),
            ("LEFTPADDING",  (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ]))
        story.append(tbl)

    story.append(PageBreak())
    return story


# ---------------------------------------------------------------------------
# Per-query pages
# ---------------------------------------------------------------------------


def _mk_query_pages(
    records: list[dict],
    pairs: list[dict],
    run_dir: Path,
    queries_per_page: int = 2,
) -> list:
    """One page per N queries, each showing the SC debug image + a detail table."""
    story: list = []
    debug_dir = run_dir / "debug_samples"

    # Index pairs by qid
    pairs_by_qid: dict[int, list[dict]] = {}
    for p in pairs:
        pairs_by_qid.setdefault(p["qid"], []).append(p)

    story.append(Paragraph("Per-query detail", STYLE_H1))
    story.append(Paragraph(
        "Each row: query image with SC overlay (green circle = GT centre, "
        "orange circle = pred centre, yellow line = nearest-GT match) "
        "and a detail table of distance / size predictions per matched pair. "
        "All distances and sizes in millimetres.",
        STYLE_BODY_SM,
    ))
    story.append(Spacer(1, 6))

    avail_w = PAGE_W - 2 * MARGIN
    # Two-column layout: image on left, detail table on right
    img_col_w   = avail_w * 0.55
    table_col_w = avail_w * 0.42
    img_max_h   = (PAGE_H - 2 * MARGIN - 60) / queries_per_page - 20

    sorted_records = sorted(records, key=lambda r: int(r.get("query_id", 0)))

    for page_start in range(0, len(sorted_records), queries_per_page):
        page_recs = sorted_records[page_start: page_start + queries_per_page]

        page_rows: list[list] = []
        for rec in page_recs:
            qid        = int(rec.get("query_id", -1))
            query_text = rec.get("query", "") or ""
            bop_ds     = rec.get("bop_dataset", "") or ""
            gts        = rec.get("gt_boxes_3d") or []
            preds      = rec.get("pred_3d") or []
            m3         = rec.get("metrics_3d") or {}
            q_pairs    = pairs_by_qid.get(qid, [])

            # --- Left cell: debug image ---
            debug_img_path = debug_dir / f"q{qid:05d}_3d.jpg"
            img_elem = _load_debug_image(debug_img_path, img_col_w - 4, img_max_h)

            # --- Right cell: query info + per-pair detail table ---
            acd    = m3.get("ACD3D_mm") or m3.get("ACD3D") or float("inf")
            ap25   = m3.get("AP3D@25", 0.0) or 0.0
            ar     = m3.get("AR3D", 0.0)    or 0.0
            acd_s  = f"{acd:.0f}mm" if np.isfinite(acd) else "inf"
            cap_style = STYLE_METRIC if (m3.get("n_tp_at_25") or 0) > 0 else STYLE_METRIC_BAD

            info_para = Paragraph(
                f"<b>qid={qid}</b>  "
                f"<font color='#555555' size='7'>{_escape_xml(bop_ds)}</font><br/>"
                f"{_escape_xml(query_text)}<br/>"
                f"<font size='7'>n_gt={len(gts)}  n_pred={len(preds)}</font>",
                STYLE_BODY_SM,
            )
            metrics_para = Paragraph(
                f"AP@25={_fmt(ap25,2)}  AR={_fmt(ar,2)}  ACD={acd_s}",
                cap_style,
            )

            # Per-pair SC detail table
            detail_hdr = ["pair", "pred d\n(mm)", "GT d\n(mm)", "Δd\n(mm)",
                          "pred sz\n(mm)", "GT sz\n(mm)", "sz ratio"]
            detail_data: list[list] = [detail_hdr]
            for pr in q_pairs:
                ratio_s = pr.get("size_ratio", float("nan"))
                ratio_s_s = _fmt(ratio_s, 2) if np.isfinite(ratio_s) else "nan"
                # Colour the ratio cell: green if close to 1, red otherwise
                detail_data.append([
                    f"p{pr['pred_idx']}→g{pr['gt_idx']}",
                    _fmt(pr["pred_dist_mm"], 0),
                    _fmt(pr["gt_dist_mm"],   0),
                    _fmt(pr["dist_err_mm"],  0, ""),
                    _fmt(pr["pred_size_mm"], 0),
                    _fmt(pr["gt_size_mm"],   0),
                    ratio_s_s,
                ])
            if not q_pairs:
                detail_data.append(["—"] * len(detail_hdr))

            col_w_small = table_col_w / len(detail_hdr)
            detail_tbl = Table(detail_data, colWidths=[col_w_small] * len(detail_hdr))
            tbl_style_cmds = [
                ("BACKGROUND", (0, 0), (-1, 0), HexColor("#334d6e")),
                ("TEXTCOLOR",  (0, 0), (-1, 0), white),
                ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE",   (0, 0), (-1, -1), 7),
                ("ALIGN",      (1, 1), (-1, -1), "CENTER"),
                ("VALIGN",     (0, 0), (-1, -1), "MIDDLE"),
                ("GRID",       (0, 0), (-1, -1), 0.25, lightgrey),
                ("LEFTPADDING",  (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING",   (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING",(0, 0), (-1, -1), 2),
            ]
            # Colour-code the Δd column: green if |Δd|<200, red otherwise
            for ri in range(1, len(detail_data)):
                try:
                    dv = float(detail_data[ri][3])
                    bg = HexColor("#d6f0dd") if abs(dv) < 200 else HexColor("#f5d5d5")
                    tbl_style_cmds.append(("BACKGROUND", (3, ri), (3, ri), bg))
                except (ValueError, TypeError):
                    pass
                # Colour the size-ratio column: green if 0.5..2.0, red outside
                try:
                    rv = float(detail_data[ri][6])
                    bg = HexColor("#d6f0dd") if 0.5 <= rv <= 2.0 else HexColor("#f5d5d5")
                    tbl_style_cmds.append(("BACKGROUND", (6, ri), (6, ri), bg))
                except (ValueError, TypeError):
                    pass
            detail_tbl.setStyle(TableStyle(tbl_style_cmds))

            right_cell = [info_para, Spacer(1, 3), metrics_para,
                          Spacer(1, 6), detail_tbl]

            page_rows.append([img_elem, right_cell])

        if not page_rows:
            continue

        outer_tbl = Table(
            page_rows,
            colWidths=[img_col_w, table_col_w],
        )
        outer_tbl.setStyle(TableStyle([
            ("VALIGN",       (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING",  (0, 0), (-1, -1), 2),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2),
            ("TOPPADDING",   (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING",(0, 0), (-1, -1), 6),
            ("LINEBELOW",    (0, 0), (-1, -2), 0.5, HexColor("#cccccc")),
        ]))
        story.append(outer_tbl)
        story.append(PageBreak())

    return story


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def build_report(run_dir: Path, out_pdf: Path, queries_per_page: int = 2) -> None:
    logger.info("Loading records from %s", run_dir)
    records = _load_records(run_dir)
    if not records:
        logger.error("No records found — aborting.")
        return

    logger.info("Loaded %d records", len(records))
    pairs = _extract_sc_pairs(records)
    logger.info("Extracted %d pred-GT pairs", len(pairs))

    plot_dir = out_pdf.parent / (out_pdf.stem + "_sc_plots")
    plot_dir.mkdir(parents=True, exist_ok=True)

    story: list = []
    story.extend(_page1_overview(run_dir, records, pairs, plot_dir))
    story.extend(_mk_query_pages(records, pairs, run_dir,
                                 queries_per_page=queries_per_page))

    logger.info("Rendering PDF → %s", out_pdf)
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=(PAGE_W, PAGE_H),
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=MARGIN,  bottomMargin=MARGIN,
        title="SC 3D Debug Report",
    )
    doc.build(story)
    logger.info("Done.")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--run-dir", type=Path, required=True,
                    help="Output directory of a completed SC run "
                         "(contains per_query_records.jsonl and debug_samples/).")
    ap.add_argument("--out", type=Path, default=None,
                    help="Output PDF path (default: <run-dir>/sc_report.pdf).")
    ap.add_argument("--queries-per-page", type=int, default=2,
                    help="Queries per detail page (default 2).")
    args = ap.parse_args()

    if args.out is None:
        args.out = args.run_dir / "sc_report.pdf"

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build_report(args.run_dir, args.out, queries_per_page=args.queries_per_page)


if __name__ == "__main__":
    main()
