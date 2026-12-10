#!/usr/bin/env python3
"""Render native PPTX slides (shapes, tables, embedded images, CJK text) to PNG previews via PIL."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE


HERE = Path(__file__).resolve().parent
PPTX_PATH = HERE / "导师汇报-多Agent并发调度系统与公开基准实测-20261209.pptx"
PREV_DIR = HERE / "preview"

FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
SCALE = 1.5  # 1 pt -> 1.5 px => 960pt x 540pt -> 1440x810 px


def pt(emu: int) -> float:
    return emu / 12700.0


def px(emu: int) -> int:
    return int(round(pt(emu) * SCALE))


def load_font(size_pt: float, bold: bool) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if bold else FONT_REG
    return ImageFont.truetype(path, max(8, int(round(size_pt * SCALE))))


def rgb_tuple(color_obj: Any, default: tuple[int, int, int] = (30, 36, 43)) -> tuple[int, int, int]:
    try:
        hx = str(color_obj.rgb)
        return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
    except Exception:
        return default


def wrap_line(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    if not text:
        return [""]
    lines: list[str] = []
    cur = ""
    for ch in text:
        cand = cur + ch
        if cur and draw.textlength(cand, font=font) > max_w:
            lines.append(cur)
            cur = ch
        else:
            cur = cand
    lines.append(cur)
    return lines


def draw_text_frame(
    draw: ImageDraw.ImageDraw,
    tf: Any,
    x: int,
    y: int,
    w: int,
    h: int,
    issues: list[dict[str, Any]],
    page_num: int,
) -> None:
    ml = px(tf.margin_left or 0)
    mr = px(tf.margin_right or 0)
    mt = px(tf.margin_top or 0)
    mb = px(tf.margin_bottom or 0)
    xx = x + ml
    yy = y + mt
    ww = max(10, w - ml - mr)
    hh = max(10, h - mt - mb)

    rendered_blocks: list[tuple[list[str], ImageFont.FreeTypeFont, float, int, tuple[int, int, int], float]] = []
    total_h = 0.0
    for pi, para in enumerate(tf.paragraphs):
        txt = para.text
        if not para.runs:
            font = load_font(14, False)
            col = (30, 36, 43)
            ls = 1.2
            sa = 0.0
            fsize = 14.0
        else:
            r0 = para.runs[0]
            fsize = r0.font.size.pt if r0.font.size else 14.0
            font = load_font(fsize, bool(r0.font.bold))
            col = rgb_tuple(r0.font.color)
            ls = float(para.line_spacing) if isinstance(para.line_spacing, (int, float)) else 1.2
            sa = (para.space_after.pt * SCALE) if para.space_after else 0.0
        align = int(para.alignment) if para.alignment else 1  # 1=LEFT, 2=CENTER, 3=RIGHT
        lines = wrap_line(draw, txt, font, ww)
        line_h = fsize * SCALE * ls
        bh = len(lines) * line_h + (sa if pi < len(tf.paragraphs) - 1 else 0.0)
        rendered_blocks.append((lines, font, line_h, align, col, sa if pi < len(tf.paragraphs) - 1 else 0.0))
        total_h += bh

    if total_h > hh + 8:
        issues.append({"page": page_num, "type": "text_overflow", "text": tf.text[:60], "need_px": round(total_h), "avail_px": hh})

    # Vertical anchor: 3 = MIDDLE, 4 = BOTTOM
    va = int(tf.vertical_anchor) if tf.vertical_anchor else 1
    if va == 3:
        yy += max(0, int((hh - total_h) / 2))
    elif va == 4:
        yy += max(0, int(hh - total_h))

    cur_y = float(yy)
    for lines, font, line_h, align, col, sa in rendered_blocks:
        for line in lines:
            tw = draw.textlength(line, font=font)
            if align == 2:
                dx = max(0, (ww - tw) / 2)
            elif align == 3:
                dx = max(0, ww - tw)
            else:
                dx = 0
            draw.text((xx + dx, cur_y), line, font=font, fill=col)
            cur_y += line_h
        cur_y += sa


def render_all() -> None:
    PREV_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation(str(PPTX_PATH))
    W = px(prs.slide_width)
    H = px(prs.slide_height)
    issues: list[dict[str, Any]] = []
    thumbs: list[Image.Image] = []

    for idx, slide in enumerate(prs.slides, 1):
        img = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(img)

        for sh in slide.shapes:
            x, y, w, h = px(sh.left), px(sh.top), px(sh.width), px(sh.height)
            if x < -4 or y < -4 or x + w > W + 4 or y + h > H + 4:
                issues.append({"page": idx, "type": "outside_bounds", "shape": sh.name})

            if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
                pic = Image.open(io.BytesIO(sh.image.blob)).convert("RGBA")
                pic = pic.resize((max(1, w), max(1, h)), Image.Resampling.LANCZOS)
                img.paste(pic, (x, y), pic)
                continue

            if sh.has_table:
                tbl = sh.table
                cy = y
                for row in tbl.rows:
                    rh = px(row.height)
                    cx = x
                    for ci, cell in enumerate(row.cells):
                        cw = px(tbl.columns[ci].width)
                        fill_c = rgb_tuple(cell.fill.fore_color, (255, 255, 255))
                        draw.rectangle([cx, cy, cx + cw, cy + rh], fill=fill_c, outline=(210, 218, 226), width=1)
                        draw_text_frame(draw, cell.text_frame, cx, cy, cw, rh, issues, idx)
                        cx += cw
                    cy += rh
                continue

            if sh.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE:
                fill_c = None
                try:
                    if sh.fill.type is not None:
                        fill_c = rgb_tuple(sh.fill.fore_color, (245, 247, 250))
                except Exception:
                    fill_c = None
                out_c = None
                try:
                    if sh.line.fill.type is not None:
                        out_c = rgb_tuple(sh.line.color, (210, 218, 226))
                except Exception:
                    out_c = None
                if sh.auto_shape_type == 36:  # DOWN_ARROW
                    pts = [(x + w * 0.25, y), (x + w * 0.75, y), (x + w * 0.75, y + h * 0.55), (x + w, y + h * 0.55), (x + w * 0.5, y + h), (x, y + h * 0.55), (x + w * 0.25, y + h * 0.55)]
                    draw.polygon(pts, fill=fill_c)
                elif sh.auto_shape_type == 33:  # RIGHT_ARROW
                    pts = [(x, y + h * 0.25), (x + w * 0.55, y + h * 0.25), (x + w * 0.55, y), (x + w, y + h * 0.5), (x + w * 0.55, y + h), (x + w * 0.55, y + h * 0.75), (x, y + h * 0.75)]
                    draw.polygon(pts, fill=fill_c)
                else:
                    draw.rectangle([x, y, x + w, y + h], fill=fill_c, outline=out_c, width=1 if out_c else 0)

            if sh.has_text_frame and sh.text_frame.text.strip():
                draw_text_frame(draw, sh.text_frame, x, y, w, h, issues, idx)

        out_png = PREV_DIR / f"slide_{idx:02d}.png"
        img.save(out_png)
        th = img.copy()
        th.thumbnail((720, 405))
        thumbs.append(th)

    # Save overview contact sheet
    cols = 2
    rows = (len(thumbs) + 1) // 2
    sheet = Image.new("RGB", (cols * 740, rows * 430), (235, 238, 242))
    for i, th in enumerate(thumbs):
        sheet.paste(th, ((i % cols) * 740 + 10, (i // cols) * 430 + 12))
    sheet.save(PREV_DIR / "overview.png")

    report = {
        "pptx": str(PPTX_PATH),
        "slides": len(prs.slides),
        "all_notes_present": all(s.has_notes_slide and bool(s.notes_slide.notes_text_frame.text.strip()) for s in prs.slides),
        "issues": issues,
    }
    (HERE / "layout_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    render_all()
