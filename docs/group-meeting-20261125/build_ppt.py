#!/usr/bin/env python3
"""Build a crisp, low-density, project-oriented 7-slide group meeting PPTX with rich speaker notes.

Structured around systematic motivation experiments (Why / How / Result / Motivation)
plus updated project progress (including the verified 16-core runtime prototype) and next execution plan.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


HERE = Path(__file__).resolve().parent
CHARTS = HERE / "charts"
OUT_PPTX = HERE / "组会汇报-动机实验进展与后续执行计划-20261125.pptx"
OUT_NOTES = HERE / "演讲备注讲稿.md"

FONT = "Noto Sans CJK SC"

# Restrained clean palette
C_INK = RGBColor(0x1E, 0x24, 0x2B)
C_MUTED = RGBColor(0x5A, 0x65, 0x77)
C_LIGHT = RGBColor(0x8C, 0x95, 0x9F)
C_NAVY = RGBColor(0x1F, 0x4E, 0x79)
C_BLUE = RGBColor(0x2B, 0x5B, 0x84)
C_TEAL = RGBColor(0x1B, 0x7A, 0x5E)
C_AMBER = RGBColor(0xB8, 0x62, 0x10)
C_RED = RGBColor(0xB8, 0x32, 0x27)
C_BORDER = RGBColor(0xD2, 0xDA, 0xE2)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BG_BLUE = RGBColor(0xEE, 0xF4, 0xFA)
C_BG_GREEN = RGBColor(0xEE, 0xF7, 0xF3)
C_BG_AMBER = RGBColor(0xFD, 0xF4, 0xEA)
C_BG_GRAY = RGBColor(0xF5, 0xF7, 0xFA)
C_HDR_BG = RGBColor(0xEA, 0xF0, 0xF6)

SLIDE_SCRIPTS: list[dict[str, str]] = []


def add_textbox(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    size: float = 14,
    bold: bool = False,
    color: RGBColor = C_INK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.25,
) -> Any:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    lines = text.split("\n")
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_after = Pt(4 if idx < len(lines) - 1 else 0)
        r = p.add_run()
        r.text = line
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return tb


def add_kv_lines(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    items: list[tuple[str, str, RGBColor]],
    size: float = 12.6,
    line_spacing: float = 1.26,
    space_after_pt: float = 5.0,
) -> Any:
    """Render bold-tag + concise body lines cleanly inside a card (Why / How / Result / Motivation)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, (tag, body, tag_color) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after_pt if idx < len(items) - 1 else 0)
        r1 = p.add_run()
        r1.text = tag
        r1.font.name = FONT
        r1.font.size = Pt(size)
        r1.font.bold = True
        r1.font.color.rgb = tag_color
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT
        r2.font.size = Pt(size)
        r2.font.bold = False
        r2.font.color.rgb = C_INK
    return tb


def add_card(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: RGBColor = C_BG_GRAY,
    border: RGBColor = C_BORDER,
    accent_left: RGBColor | None = None,
    rounded: bool = True,
) -> Any:
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        try:
            sh.adjustments[0] = 0.06
        except Exception:
            pass
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = border
    sh.line.width = Pt(0.8)
    if accent_left is not None:
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(0.08), Inches(h))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_left
        bar.line.fill.background()
    return sh


def add_arrow(slide: Any, x: float, y: float, w: float, h: float, direction: str = "down", color: RGBColor = C_BLUE) -> Any:
    stype = {"down": MSO_SHAPE.DOWN_ARROW, "right": MSO_SHAPE.RIGHT_ARROW}[direction]
    sh = slide.shapes.add_shape(stype, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    return sh


def add_header(
    slide: Any,
    title: str,
    subtitle: str,
    page_num: int,
    total_pages: int = 7,
    chain_step: int | None = None,
) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_NAVY
    bar.line.fill.background()

    title_w = 8.2 if chain_step is not None else 12.1
    add_textbox(slide, 0.55, 0.24, title_w, 0.54, title, size=22.5 if chain_step is not None else 23.5, bold=True, color=C_INK, line_spacing=1.08)
    add_textbox(slide, 0.55, 0.80, 12.1, 0.34, subtitle, size=12.8, bold=False, color=C_MUTED, line_spacing=1.1)

    # Compact 4-step interlocking logic breadcrumb on Slides 3..6
    if chain_step is not None:
        steps = ["①宏观分核", "②微观并发", "③预测闭环", "④架构收口"]
        sx = 8.85
        for idx, st in enumerate(steps, start=1):
            is_cur = (idx == chain_step)
            is_done = (idx < chain_step)
            pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(sx), Inches(0.29), Inches(0.86), Inches(0.36))
            try:
                pill.adjustments[0] = 0.25
            except Exception:
                pass
            pill.fill.solid()
            if is_cur:
                pill.fill.fore_color.rgb = C_NAVY
                pill.line.color.rgb = C_NAVY
                tc = C_WHITE
            elif is_done:
                pill.fill.fore_color.rgb = C_BG_GREEN
                pill.line.color.rgb = C_TEAL
                tc = C_TEAL
            else:
                pill.fill.fore_color.rgb = C_BG_GRAY
                pill.line.color.rgb = C_BORDER
                tc = C_LIGHT
            pill.line.width = Pt(0.8)
            add_textbox(slide, sx, 0.29, 0.86, 0.36, st, size=9.0, bold=is_cur or is_done, color=tc, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
            if idx < len(steps):
                add_textbox(slide, sx + 0.84, 0.29, 0.19, 0.36, "→", size=9.5, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
            sx += 1.01

    div = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.22), Inches(12.23), Inches(0.015))
    div.fill.solid()
    div.fill.fore_color.rgb = C_BORDER
    div.line.fill.background()

    add_textbox(slide, 0.55, 7.12, 8.0, 0.28, "多智能体运行时资源调度项目｜组会汇报（2026.11）", size=9.5, color=C_LIGHT)
    add_textbox(slide, 11.8, 7.12, 0.98, 0.28, f"{page_num} / {total_pages}", size=9.5, color=C_LIGHT, align=PP_ALIGN.RIGHT)


def add_handoff_takeaway(slide: Any, conclusion: str, next_q: str, y: float = 6.32) -> None:
    """Two-part interlocking bottom strip: Left = current slide conclusion; Right = question driving next slide."""
    add_card(slide, 0.55, y, 7.15, 0.62, fill=C_BG_BLUE, border=C_BORDER, accent_left=C_NAVY, rounded=False)
    add_textbox(slide, 0.76, y + 0.06, 6.84, 0.50, conclusion, size=12.4, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.15)

    add_arrow(slide, 7.77, y + 0.18, 0.26, 0.26, direction="right", color=C_AMBER)

    add_card(slide, 8.10, y, 4.68, 0.62, fill=C_BG_AMBER, border=C_AMBER, accent_left=None, rounded=False)
    add_textbox(slide, 8.24, y + 0.06, 4.44, 0.50, next_q, size=11.8, bold=True, color=C_AMBER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.15)


def add_takeaway(slide: Any, text: str, y: float = 6.32, size: float = 14.2) -> None:
    add_card(slide, 0.55, y, 12.23, 0.62, fill=C_BG_BLUE, border=C_BORDER, accent_left=C_NAVY, rounded=False)
    fs = 13.5 if len(text) > 52 else size
    add_textbox(slide, 0.78, y + 0.07, 11.85, 0.48, text, size=fs, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.15)


def add_styled_table(
    slide: Any,
    x: float,
    y: float,
    col_widths: list[float],
    row_heights: list[float],
    rows: list[list[str]],
    font_size: float = 13.0,
    bold_cols: set[int] | None = None,
    status_col: int | None = None,
) -> Any:
    tbl_shape = slide.shapes.add_table(len(rows), len(col_widths), Inches(x), Inches(y), Inches(sum(col_widths)), Inches(sum(row_heights)))
    tbl = tbl_shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)
    for ri, rh in enumerate(row_heights):
        tbl.rows[ri].height = Inches(rh)

    for ri, rvals in enumerate(rows):
        is_hdr = (ri == 0)
        for ci, val in enumerate(rvals):
            cell = tbl.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.12)
            cell.margin_right = Inches(0.12)
            cell.margin_top = Inches(0.06)
            cell.margin_bottom = Inches(0.06)
            cell.fill.solid()
            if is_hdr:
                cell.fill.fore_color.rgb = C_HDR_BG
            elif ri % 2 == 0:
                cell.fill.fore_color.rgb = C_BG_GRAY
            else:
                cell.fill.fore_color.rgb = C_WHITE

            tf = cell.text_frame
            tf.word_wrap = True
            lines = val.split("\n")
            for li, line in enumerate(lines):
                p = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
                p.line_spacing = 1.2
                p.space_after = Pt(2 if li < len(lines) - 1 else 0)
                p.alignment = PP_ALIGN.CENTER if (status_col == ci and not is_hdr) else PP_ALIGN.LEFT
                run = p.add_run()
                run.text = line
                run.font.name = FONT
                run.font.size = Pt(font_size + (0.5 if is_hdr else 0))
                run.font.bold = is_hdr or (bold_cols is not None and ci in bold_cols)
                if is_hdr:
                    run.font.color.rgb = C_NAVY
                elif status_col == ci:
                    if "已完成" in line:
                        run.font.color.rgb = C_TEAL
                        run.font.bold = True
                    elif "进行中" in line or "已跑通" in line:
                        run.font.color.rgb = C_AMBER
                        run.font.bold = True
                    else:
                        run.font.color.rgb = C_MUTED
                else:
                    run.font.color.rgb = C_INK
    return tbl_shape


def add_notes(slide: Any, title: str, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text
    SLIDE_SCRIPTS.append({"slide": len(SLIDE_SCRIPTS) + 1, "title": title, "notes": text})


def build_deck() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.3333333333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: 封面（项目导向）
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    top_band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.14))
    top_band.fill.solid(); top_band.fill.fore_color.rgb = C_NAVY; top_band.line.fill.background()

    add_textbox(s1, 0.85, 0.92, 11.6, 0.40, "项目组会汇报｜2026 年 11 月", size=14.5, bold=True, color=C_BLUE)
    add_textbox(s1, 0.85, 1.42, 11.6, 1.30, "面向多智能体并发的运行时资源调度\n系统动机实验总结与项目执行计划", size=32, bold=True, color=C_INK, line_spacing=1.18)
    add_textbox(s1, 0.85, 2.92, 11.6, 0.45, "项目目标：固定机器上并发运行大量 AI Agent 时，动态管好核分配与工具并发，降低尾时延并减少资源浪费。", size=15.5, color=C_MUTED)

    cards = [
        ("01｜项目进度与现状", "6 组动机实验收官 + 真实 Agent 跑通\n先看现状，再逐层展开动机推导", C_BG_GREEN, C_TEAL),
        ("02｜四步动机逻辑链", "①宏观分核→②微观并发→③预测闭环\n层层证伪直觉，倒逼出④两级架构", C_BG_BLUE, C_NAVY),
        ("03｜后续项目推进", "承接已接入真实 Agent 的 16 核原型\n明确调优、系统评估与交付节点", C_BG_AMBER, C_AMBER),
    ]
    for i, (ct, cb, bg, ac) in enumerate(cards):
        cx = 0.85 + i * 3.95
        add_card(s1, cx, 3.95, 3.72, 2.05, fill=bg, border=C_BORDER, accent_left=ac)
        add_textbox(s1, cx + 0.24, 4.20, 3.30, 0.42, ct, size=17, bold=True, color=ac)
        add_textbox(s1, cx + 0.24, 4.78, 3.34, 1.05, cb, size=13.5, color=C_INK, line_spacing=1.42)

    add_notes(
        s1,
        "封面：系统动机实验总结与项目执行计划",
        "老师好，上次 11 月 11 日组会我们只做了单个工具的初步 CPU 响应摸底，您要求我把当前项目进度、系统动机依据以及接下来的执行计划讲清楚。\n\n"
        "这段时间我系统性地把 6 组真机动机实验全部做完了（并扩到了 16 物理核、覆盖 6 大工具生态与 5 维资源监控），同时已经把两级调度核心原型搭好并在 16 核上初步跑通了。\n"
        "今天汇报重点围绕我做的这批系统动机实验展开——每组都按“为什么做、怎么做、结果怎样、说明什么动机”来讲，最后汇报定型方案与后续项目计划。"
    )

    # =========================================================================
    # SLIDE 2: 项目总体进度一览（纯项目口径，已更新真实 Claude Code 接入进展）
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "项目总体进度：动机实验收官，已接入真实 Claude Code 跑通", "从底座建设、系统动机实验到真实 Agent 端到端原型联调，按计划推进", 2)

    add_styled_table(
        s2, 0.55, 1.44,
        col_widths=[2.45, 1.85, 5.15, 2.78],
        row_heights=[0.52, 0.98, 1.06, 1.04, 0.90],
        rows=[
            ["项目阶段", "当前状态", "核心工作与实际产出", "阶段验收状态"],
            ["0. 基础平台与语料\n（前期完成）", "● 已完成", "无侵入 Agent 运行时底座（网关 / 拦截 / cgroup 隔离）；\n537 个三类真实任务语料（检索 / 代码生成 / 代码修复）", "可稳定复现真实多任务并发"],
            ["1. 系统动机实验闭环\n（本次汇报重点）", "● 已完成", "完成 6 组硬件隔离实验：画像(1)、静态漂移(2)、队头阻塞(3b)\n16 核跨 6 生态超订(3c/6)、预测(5a)与 16 核 5 维审计(4/5b)", "全部核心假设获真机验证，\n锁定两级调度方案"],
            ["2. 两级调度原型实现\n（最新进展）", "▶ 进行中\n（真实 Agent 跑通）", "已实现 runtime/ 并接入真实 Claude Code HTTP 钩子网关\n16 核实跑 24 路语料 + 20 路跨生态并发（176 会话零失败）", "真实闭环已跑通，下一步\n扩规模调优与公平性打磨"],
            ["3. 系统级评估与交付", "○ 下一步", "16 核动态流量切换、6 类基线对比、公平性与开销调优", "完成稳定可部署系统交付"],
        ],
        font_size=12.6,
        bold_cols={0},
        status_col=1,
    )

    add_takeaway(s2, "汇报主线：按“① 宏观分核 → ② 微观并发 → ③ 预测闭环 → ④ 架构收口”四步，展示 6 组动机实验如何导出真实原型。", y=6.28, size=13.2)
    add_notes(
        s2,
        "项目总体进度一览",
        "先汇报整体项目进度，一共四个工程阶段：\n"
        "- 第 0 阶段是前期完成的基础底座和 537 个三类真实 Agent 任务语料（HotpotQA 检索问答 115 个、BigCodeBench 代码生成 371 个、SWE-rebench 跨 21 仓库代码修复 51 个）。\n"
        "- 第 1 阶段是本次汇报的重点：全部 6 组系统级动机实验已经收官，覆盖 6 核到 16 核真实 cgroup v2 隔离、6 大主流工具生态以及 5 维内核资源监控。需要说明口径：动机扫描为了保证 10 种策略执行完全一致的工具序列、排除云端 LLM 随机性，采用真实 Claude Code 录制轨迹驱动 + 宿主机真工具实跑。\n"
        "- 第 2 阶段已经把核心两级调度框架写成独立 `runtime/` 模块，并且刚刚正式接进了真实 `/home/wxt/.local/bin/claude` (v2.1.310) CLI 的原生 HTTP `PreToolUse`/`PostToolUse` 钩子与本地确定性 SSE 回放网关：在 16 物理核上完成了 24 路录制语料并发 + 20 路跨生态并发共 176 个真实 Claude Code 会话实测（0 失败、0 检索报错、0 逃逸、0 OOM、0 残留，真实 HTTP 钩子 P95 仅 0.50–0.62 ms）。\n"
        "- 接下来继续做公平性调优、更大规模动态流量切换与系统交付。"
    )

    # =========================================================================
    # SLIDE 3: 逻辑①（宏观起点）— 组间能不能静态切核？（实验 1 & 2）
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "① 宏观起点：组间能不能写死静态核配比？", "实验 1（537 真实任务画像）+ 实验 2（6 核 40 任务/轮静态配比漂移实测）", 3, chain_step=1)

    # Card 1: Exp 1
    add_card(s3, 0.55, 1.48, 5.55, 2.15, fill=C_BG_GRAY, border=C_BORDER, accent_left=C_NAVY)
    add_textbox(s3, 0.78, 1.60, 5.15, 0.34, "实验 1：多 Agent 双层负载画像", size=15.0, bold=True, color=C_NAVY)
    add_kv_lines(
        s3, 0.78, 2.02, 5.18, 1.50,
        [
            ("为什么做：", "摸清多 Agent CPU 波动，判断静态预留行不行", C_NAVY),
            ("怎么做：", "全量统计 537 真实任务、6,069 次调用轨迹", C_MUTED),
            ("结果：", "84% 等 LLM；均值 36 核、峰值 127.5 核（3.55×）", C_RED),
            ("动机：", "均值配卡死、峰值配巨浪费 → 需动态核回收", C_TEAL),
        ],
        size=12.4, line_spacing=1.24, space_after_pt=4.5,
    )

    # Card 2: Exp 2
    add_card(s3, 0.55, 3.88, 5.55, 2.18, fill=C_BG_AMBER, border=C_BORDER, accent_left=C_AMBER)
    add_textbox(s3, 0.78, 4.00, 5.15, 0.34, "实验 2：异构比例漂移下静态配比实测", size=15.0, bold=True, color=C_AMBER)
    add_kv_lines(
        s3, 0.78, 4.42, 5.18, 1.52,
        [
            ("为什么做：", "检验固定核配比在流量比例变化后能否撑住", C_AMBER),
            ("怎么做：", "6 核原速跑 40 任务/轮（3 比例×5 策略×3 轮=45 轮）", C_MUTED),
            ("结果：", "最优从 4:1:1 翻成 1:3:2；旧配比慢 2.5–6.5×", C_RED),
            ("动机：", "最优配比剧烈漂移 → 宏观必须在线动态调核", C_TEAL),
        ],
        size=12.0, line_spacing=1.24, space_after_pt=4.5,
    )

    s3.shapes.add_picture(str(CHARTS / "chart_s3_static_drift.png"), Inches(6.32), Inches(1.56), width=Inches(6.46))

    add_handoff_takeaway(
        s3,
        "结论①：宏观必须在线动态调核 + 空闲期工作守恒回收",
        "引出下页：分好核后，组内工具怎么防互殴？",
    )
    add_notes(
        s3,
        "动机实验 1 & 2（宏观）：负载突发与静态配比失效",
        "接下来用 3 页系统汇报 6 组动机实验，每组我都按“为什么做、怎么做、结果怎样、导出什么动机”展开。\n\n"
        "先看宏观层面的实验 1 和实验 2：\n"
        "1. 实验 1（为什么做）：如果不了解真实多 Agent 的 CPU 波动，就不知道静态预留靠不靠谱。（怎么做）：对 537 个真实任务、6,069 次工具调用做双层时间线与资源画像。（结果）：84.4% 时间在等云端大模型，本地跑工具仅占 12.7%；但多 Agent 撞车时 1 秒峰值从均值 35.9 核冲到 127.5 核（峰均比 3.55×）。（动机）：说明空闲期极长但突发极猛，静态按峰值留核浪费 70%+，必须动态回收空闲核。\n\n"
        "2. 实验 2（为什么做）：验证“能不能提前按任务类型划死一组最优静态核配比”。（怎么做）：在 Socket 1 绑定 6 个独立物理核（CPUs 40-45，NUMA 1，无 swap），每轮按真实 LLM 等待间隔（delay_scale=1.0 原速、到达窗口 8s）并发回放 40 个不重复真实任务，构造三类流量比例——检索主导（28 QA + 6 BCB + 6 SWE）、均衡（14+14+12）、代码主导（2 QA + 24 BCB + 14 SWE），每比例测 5 种策略（OS 共享 / 共享+限并发 K=4 / 均分 2:2:2 / 偏检索 4:1:1 / 偏代码 1:3:2）× 3 轮 = 45 轮正式试验（总计 1,800 次真实任务执行，45/45 有效、零逃逸）。（结果看右图）：检索主导最优是 4:1:1（10.57s），套用 1:3:2 直接暴涨到 68.95s（+552.5%）；代码主导最优翻转成 1:3:2（2.67s），套用 4:1:1 恶化 +146.7%。（动机）：彻底否定静态配额，证明宏观层必须在线按需调核。"
    )

    # =========================================================================
    # SLIDE 4: 逻辑②（微观深化）— 分好核后，组内怎么防超订互殴？（实验 3 & 6）
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "② 微观深化：分好核后，组内怎么防超订互殴？", "承接结论①：16 核跨 6 大生态实测并行收益分化与 8 并发核预算对齐（实验 3 & 6）", 4, chain_step=2)

    # Left: Exp 6a (16-core 1->16c scaling divergence across 6 ecosystems)
    s4.shapes.add_picture(str(CHARTS / "chart_s4_scaling.png"), Inches(0.82), Inches(1.34), width=Inches(5.38))
    add_card(s4, 0.55, 4.86, 5.95, 1.32, fill=C_BG_AMBER, border=C_BORDER, accent_left=C_RED)
    add_kv_lines(
        s4, 0.76, 4.94, 5.62, 1.18,
        [
            ("为什么/怎么做：", "验证加核是否总提速 → 16 核测 6 大生态 1→16 核扩展", C_AMBER),
            ("结果：", "Python 0.93× 烧 4.7×CPU；其余 5 生态扩 5.9–9.6×", C_RED),
            ("动机：", "放任超订白烧算力、一刀切 p=1 让真并行暴慢 4–16× → 必须分类", C_TEAL),
        ],
        size=11.2, line_spacing=1.22, space_after_pt=3.5,
    )

    # Right: Exp 6b (16-core x 8-concurrent: Peak Memory -67~87%, Speedup 12~37%, PIDs -85~95%)
    s4.shapes.add_picture(str(CHARTS / "chart_s4_hol.png"), Inches(7.10), Inches(1.34), width=Inches(5.38))
    add_card(s4, 6.82, 4.86, 5.95, 1.32, fill=C_BG_GREEN, border=C_BORDER, accent_left=C_TEAL)
    add_kv_lines(
        s4, 7.03, 4.94, 5.62, 1.18,
        [
            ("为什么/怎么做：", "验证多 Agent 并发超订代价 → 16 核 8 并发 5 生态互殴对照", C_NAVY),
            ("结果：", "对齐后全生态快 12–37%、峰值内存降 67–87%、PIDs 降 85–95%", C_RED),
            ("动机：", "单动作同时降时延/CPU/内存/进程；且需事前轻重分流防阻塞轻调用", C_TEAL),
        ],
        size=11.2, line_spacing=1.22, space_after_pt=3.5,
    )

    add_handoff_takeaway(
        s4,
        "结论②：微观须“按收益对齐并发度 + 轻重分流”（提速 12–37%、内存 -67–87%）",
        "引出下页：启动前认得准吗？只靠事后行不行？",
    )
    add_notes(
        s4,
        "动机实验 3 & 6（微观）：16 核跨生态并行超订、内存/PIDs 连带收益与轻重分流",
        "管完宏观分核，再看单组内部的微观控制——这一页用 16 个物理核（NUMA 1 单节点，零跨路噪声）横跨 6 大真实工具生态，把微观层“为什么必须按并行收益对齐并发度 + 必须轻重分流”讲透：\n\n"
        "1. 左图（实验 6a，16 核单任务 1→16 核扩展测试，3 轮轮换）：\n"
        "- 为什么做：验证“高 CPU 就多给核”和“怕超订就一刀切限单线程”是不是都错，并确保结论不局限于 Python。\n"
        "- 怎么做：在 16 核 cgroup v2 下测 6 大真实生态（Python 537 语料重调用、Node.js `node --test`、Go `go test`、C++ `ninja+g++`、Rust `cargo`、通用工具 `zstd -T0`）从 1 核到 16 核的墙钟加速比与 CPU 消耗。\n"
        "- 实测结果：首先，OS 核数盲视是跨生态共性（锁在 16 核 cpuset 内，Python `os.cpu_count()` 与 Node `os.cpus().length` 仍返回 128 核，`zstd -T0` 在 1 核也起 67 线程）；其次，加速比剧烈分化——Python 实测重调用仅 0.93×–0.96× 却反烧 4.7×–5.2× CPU，而 Node(8.35×)/Go(6.91×)/C++(9.58×)/Rust(9.30×)/zstd(5.90×) 全都大幅加速，如果一刀切限 p=1 反而暴慢 4.4×–16.2×！\n\n"
        "2. 右图（实验 6b，16 核 × 8 并发 Agent 跨生态互殴对照，3 轮轮换）：\n"
        "- 为什么做：真实多 Agent 场景是多个工具同时跑，验证盲目共享到底有多大代价、把并发度对齐到核预算能赚多少。\n"
        "- 实测结果（图上直接展示峰值内存与提速，PIDs 与 PSI 如下）：\n"
        "  • C++ `ninja+g++`：盲目共享峰值内存炸到 11.82 GiB、PIDs 392、CPU PSI 98.2%；对齐后（4槽×4核 `-j4`）单 Agent 快 32%（7.08s→4.83s）、峰值内存暴降 87% 至 1.57 GiB、PIDs 降 87% 至 52、PSI 归零（0.1%）；\n"
        "  • 通用 `zstd -T0`：盲目共享峰值内存 5.00 GiB、PIDs 536；对齐后快 29%（1.03s→0.73s）、内存暴降 84% 至 0.80 GiB、PIDs 降 95% 至 28、省 CPU 22%；\n"
        "  • Go `go test`：对齐后快 17%（2.26s→1.87s）、内存降 67%（3.00→0.98 GiB）、PIDs 降 87%（1,149→148）、省 CPU 21%；\n"
        "  • Node.js `node --test`：对齐后快 12%（1.86s→1.63s）、内存降 81%（1.33→0.25 GiB）、PIDs 降 85%（1,315→192）；\n"
        "  • Python 实测重调用：对齐后快 37%（3.22s→2.04s）、CPU 狂省 81%（75.3→14.6s）、PIDs 降 92%（222→18）、PSI 归零。\n\n"
        "3. 为什么还需要“执行前轻重分流”？（实验 3b + 16 核实验 4 的非稻草人证据）：\n"
        "- 真实 Agent 调用里 78% 是 <0.5 秒轻操作（读文件/git/grep）。既然重调用需要按核预算做并发度/槽位控制，如果直接用全局并发上限把轻重混在一起排队——哪怕在 16 核上开到很宽松的 K=10 并发（实验 4 实测）或 6 核上开 K=4，轻调用 P95 依然会被重任务堵到 5.9 秒（比快车道慢 15–30 倍）；而只要执行前分流、让轻调用直通快车道免排队，就能把轻调用稳稳压在百毫秒级。"
    )

    # =========================================================================
    # SLIDE 5: 逻辑③（闭环验证）— 启动前认得准吗？只靠事后行不行？（实验 5a & 4/5b）
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "③ 闭环验证：启动前能认准吗？纯事后行不行？", "承接结论②：537 轨迹防泄漏可预测性（5a）+ 16 核 110 任务对照、容错与 5 维审计（4/5b）", 5, chain_step=3)

    # Card 1: Exp 5a
    add_card(s5, 0.55, 1.48, 5.55, 2.15, fill=C_BG_BLUE, border=C_BORDER, accent_left=C_NAVY)
    add_textbox(s5, 0.78, 1.60, 5.15, 0.34, "实验 5a：执行前轻重可预测性边界", size=15.0, bold=True, color=C_NAVY)
    add_kv_lines(
        s5, 0.78, 2.00, 5.18, 1.52,
        [
            ("为什么做：", "验证启动前能否低误报识别重调用、需多重模型", C_NAVY),
            ("怎么做：", "537 轨迹 5 折留出 + 跨 21 未见仓库防泄漏评测", C_MUTED),
            ("结果：", "结构+历史 0.6% 误报抓 88% CPU（新仓 78%）；文本过拟合", C_RED),
            ("动机：", "不用重模型 → 亚毫秒轻量结构+历史分类即够用", C_TEAL),
        ],
        size=11.6, line_spacing=1.24, space_after_pt=4.0,
    )

    # Card 2: Exp 4 + 5b (16-core)
    add_card(s5, 0.55, 3.86, 5.55, 2.22, fill=C_BG_GREEN, border=C_BORDER, accent_left=C_TEAL)
    add_textbox(s5, 0.78, 3.98, 5.15, 0.34, "实验 4 & 5b：16 核端到端对照、容错与 5 维审计", size=15.0, bold=True, color=C_TEAL)
    add_kv_lines(
        s5, 0.78, 4.38, 5.18, 1.60,
        [
            ("为什么做：", "对比纯事后反馈、测错判容忍度、排序 5 维瓶颈", C_TEAL),
            ("怎么做：", "16 核 110 真实任务×10 策略，注 10–30% 错判", C_MUTED),
            ("结果：", "两级全赢（均 -15%/P95 -18%/PIDs -51%）；CPU 压 47% 主导", C_RED),
            ("动机：", "事前轻量预测 + 250ms 兜底 + 在线自校准缺一不可", C_TEAL),
        ],
        size=11.6, line_spacing=1.24, space_after_pt=4.0,
    )

    s5.shapes.add_picture(str(CHARTS / "chart_s5_exp4_5b.png"), Inches(6.28), Inches(1.62), width=Inches(6.50))

    add_handoff_takeaway(
        s5,
        "结论③：亚毫秒事前预测 + 250ms 兜底实现 16 核全赢（P95 -18%、PIDs -51%）",
        "收口下页：三步结论拼成完整两级运行时架构",
    )
    add_notes(
        s5,
        "动机实验 5a & 4/5b：执行前可预测性、16 核端到端对照与 5 维资源审计",
        "最后一组动机实验回答三个关键问题：启动前认不认得准？只做事后监控行不行？多维资源谁是主矛盾？\n\n"
        "1. 实验 5a（为什么做）：既然微观层需要执行前分流，必须先证实启动前可见特征能不能低误报认出重调用，同时避免过拟合。\n"
        "- （怎么做）：在 537 条轨迹上严格按完整任务 5 折留出（零未来信息泄漏），并对 SWE 任务按 21 个独立 GitHub 仓库做跨仓库留出。\n"
        "- （结果）：只看工具名（Bash）误报 62.8% 不可用；只用命令结构 + 同会话因果历史，就能在 0.6% 误报下抓出 88.3% 的可归因总 CPU（跨 21 新仓库抓 77.8%）；相反，堆 180 维命令文本 TF-IDF 在新仓库上过拟合暴跌（73.9%→47.8%）；另外占 0.3% 的极少数超长尾（≥5s）事前很难精准回归。\n"
        "- （动机）：不用重模型，用极轻量结构+历史分类器管第一拍，把极少数未知/长尾留给事后兜底。\n\n"
        "2. 实验 4 & 5b（为什么做）：在大核数高并发下正面比较“纯事后反馈 Reactive”与“事前预测+兜底”，测错判容忍度，并定量排序 5 维资源压力。\n"
        "- （怎么做）：16 物理核 × 110 个不重复真实任务（24 QA + 54 BCB + 32 SWE + 8-worker 检索池），对比 10 个策略 × 3 轮轮换（剔除首轮冷页缓存偏差，采用严格热缓存公平口径，零逃逸、零 OOM、SMT 干扰 <1%），同步 50ms 采集 CPU/内存/PIDs/磁盘 I/O/检索队列 5 维指标。\n"
        "- （结果）：① 纯事后 Reactive 虽然 250ms 迁移 155 次/轮，但启动瞬间突发已撞完检索，检索 P95 仍停在 1.47s（近无控 1.66s）、峰值 PIDs 仍冲 961；② 零训练规则实用版（`two_tier_real_t1`）实现三类家族全赢：整体均耗降 15.0%（11.05→9.39s，Oracle 9.21s -16.7%）、整体 P95 降 18.1%（23.46→19.23s）、QA 提速 21.6%、检索 P95 降 27.6%、BCB 提速 13.2%、SWE 提速 8.2%、总 CPU 省 12.8%、峰值 PIDs 腰斩 51.4%（1034→503）；③ 10–30% 双向错判下配合 250ms 兜底仍稳定守住收益（6 核高压下关兜底检索 P95 恶化 19%）；④ 5 维实测排序：CPU PSI 46.5% 远超磁盘 I/O PSI 6.9% 与内存 PSI 0%（峰值 8.4 GiB）。\n"
        "- （动机）：证明必须走“执行前轻量预测 + 250ms 事后兜底 + 运行后在线自校准”闭环，且主动调度聚焦 CPU/并发、其余四维作护栏。"
    )

    # =========================================================================
    # SLIDE 6: 逻辑④（架构收口）— 三步动机直接拼成两级原型与 16 核核心收益
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "④ 架构收口：三步结论拼成两级原型与 16 核收益", "结论①→宏观核回收｜结论②+③→微观预测对齐与兜底｜5 维审计→底层护栏", 6, chain_step=4)

    add_card(s6, 0.55, 1.38, 12.23, 0.54, fill=C_BG_GRAY, border=C_BORDER, rounded=True)
    add_textbox(s6, 0.75, 1.43, 11.83, 0.42, "多类并发 Agent 请求流：检索问答（延迟敏感）  ｜  代码生成（高频校验）  ｜  代码修复与构建（轻重混杂）", size=13.8, bold=True, color=C_INK, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    add_arrow(s6, 6.46, 1.97, 0.40, 0.24, direction="down", color=C_BLUE)

    # Macro Box
    add_card(s6, 0.55, 2.26, 5.85, 2.24, fill=C_BG_BLUE, border=C_BLUE, accent_left=C_NAVY)
    add_textbox(s6, 0.84, 2.40, 5.35, 0.36, "宏观层（← 结论①）：动态预算与核回收", size=15.8, bold=True, color=C_NAVY)
    add_textbox(
        s6, 0.84, 2.84, 5.35, 1.54,
        "1. 实时监测各组活跃度、队列时延与 LLM 等待态\n"
        "2. 延迟敏感组活跃时保留洁净核（设保底防饿死）\n"
        "3. 空闲期与 LLM 等待期工作守恒即时回收核资源",
        size=13.0, color=C_INK, line_spacing=1.34,
    )

    # Micro Box
    add_card(s6, 6.68, 2.26, 6.10, 2.24, fill=C_BG_GREEN, border=C_TEAL, accent_left=C_TEAL)
    add_textbox(s6, 6.97, 2.40, 5.60, 0.36, "微观层（← 结论②+③）：预测对齐 + 兜底自校准", size=15.8, bold=True, color=C_TEAL)
    add_textbox(
        s6, 6.97, 2.84, 5.60, 1.54,
        "1. 执行前亚毫秒双目标预测：轻重分流 + 并行收益类型\n"
        "2. 轻调用直通快车道；重调用按收益对齐核预算与并发度\n"
        "3. 250 ms 兜底迁移未知脚本，实测画像回写预测器自校准",
        size=13.0, color=C_INK, line_spacing=1.34,
    )

    add_arrow(s6, 6.43, 3.24, 0.22, 0.28, direction="right", color=C_NAVY)
    add_arrow(s6, 3.30, 4.55, 0.38, 0.23, direction="down", color=C_NAVY)
    add_arrow(s6, 9.55, 4.55, 0.38, 0.23, direction="down", color=C_TEAL)

    # OS layer
    add_card(s6, 0.55, 4.83, 12.23, 0.56, fill=C_BG_GRAY, border=C_BORDER, rounded=True)
    add_textbox(s6, 0.75, 4.88, 11.83, 0.44, "底层护栏（← 5 维审计）：Linux cgroup v2（CPU / 内存 / PIDs / I/O）+ 跨生态并行度对齐 + 50 ms 遥测闭环", size=13.3, bold=True, color=C_BLUE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # 3 Big Intuitive KPI Cards (16-core verified value pillars incl. REAL Claude Code v2.1.310!)
    add_textbox(s6, 0.55, 5.50, 12.23, 0.28, "16 核真机实测与真实 Claude Code (v2.1.310) 端到端收益（均直接对比 Linux 默认裸跑；176 真实会话零失败）", size=11.3, bold=True, color=C_MUTED)
    kpis = [
        ("真实 Claude Code 尾时延保护", "QA P95 降 64%", "20 路真实跨生态 7.3s→2.6s；24 路语料三类全赢", C_BG_GREEN, C_TEAL),
        ("峰值内存与排队压力收敛", "峰值内存降 21%–87%", "20 路含 Node 底座 10.1→8.0G、PSI 腰斩；C++ -87%", C_BG_BLUE, C_NAVY),
        ("真实 HTTP 钩子与闭环开销", "钩子 P95 0.50 ms", "预测 0.17–0.30 ms；未知脚本第 2 次自校准直达", C_BG_AMBER, C_AMBER),
    ]
    for i, (k_title, k_num, k_sub, k_bg, k_ac) in enumerate(kpis):
        kx = 0.55 + i * 4.155
        add_card(s6, kx, 5.82, 3.92, 1.12, fill=k_bg, border=C_BORDER, accent_left=k_ac, rounded=False)
        add_textbox(s6, kx + 0.20, 5.88, 3.62, 0.26, k_title, size=11.2, bold=True, color=C_MUTED)
        add_textbox(s6, kx + 0.20, 6.14, 3.62, 0.40, k_num, size=18.2, bold=True, color=k_ac, line_spacing=1.05)
        add_textbox(s6, kx + 0.20, 6.58, 3.62, 0.30, k_sub, size=10.5, color=C_INK, line_spacing=1.15)

    add_notes(
        s6,
        "方案定型与真实 Claude Code 16 核端到端收益",
        "把 6 组动机实验的结果收拢起来，这就是我们定型的两级运行时调度框架，并且我已经把独立原型 `runtime/` 通过原生 HTTP `PreToolUse`/`PostToolUse` 钩子和本地回放网关正式接进了真实 `/home/wxt/.local/bin/claude` (v2.1.310) 进程，在 16 个洁净物理核上跑完了正式端到端对照（正反顺序 2 轮重复，共 176 个真实 Claude Code 会话，0 失败、0 检索报错、0 逃逸、0 OOM、0 残留）：\n\n"
        "- 上半部分是三层架构：宏观层（←结论①）管组间动态核预算与网关 `LLM_INFLIGHT` 零迟滞核回收；微观层（←结论②+③）在 Claude Code `PreToolUse` 钩子内做亚毫秒轻重分流与并行度对齐，后台挂 250ms 进程组兜底抓未知黑盒脚本并回写自校准；底层落标准 Linux cgroup v2 四维护栏。\n\n"
        "- 最底下三张收益卡全部来自 16 核真机实测（直接对比 Linux 默认裸跑，且真实 Claude Code 测试把全部 Node.js CLI 进程和 8-worker 检索底座都计入 16 核 cgroup 内）：\n"
        "  1) 真实 Claude Code 尾时延保护：\n"
        "     • 20 路真实 Claude Code 跨生态并发（4 QA + 4 C++ ninja + 4 Go + 4 Node + 2 zstd + 2 未知脚本）：总 Makespan 快 8.6%（15.74→14.38s），QA 端到端快 33.2%（13.75→9.19s），QA `search.py` 工具 P95 暴降 64.3%（7,300→2,603 ms，快 2.8×），真实 BM25+FAISS 检索 P95 降 44.5%（438→243 ms），轻调用 P95 降 47.4%，zstd 快 29.6%，未知脚本快 26.2%；\n"
        "     • 24 路真实 Claude Code 录制语料并发（8 QA + 8 BCB + 8 SWE）：三类家族全赢（Makespan -3.4%、QA/BCB/SWE 均提速、QA Bash P95 -14.5%、轻调用 P95 -37.6%、总 CPU -6.3%、PIDs -13.8%）；加上 110 任务实测（P95 -18%、检索 -28%）。\n"
        "  2) 峰值内存与排队压力收敛：20 路真实 Claude Code 含全部 Node.js 常驻底座在内，整机峰值内存仍直降 2.17 GiB（10.13→7.96 GiB，-21.4%）、峰值 PIDs 降 21.6%（971→761）、CPU PSI 直接腰斩 53.8%（44.0%→20.3%）；跨生态单负载对齐（实验 6b）峰值内存直降 67%–87%（C++ 11.8→1.6 GiB）。\n"
        "  3) 极低钩子开销与真闭环验证：真实 Claude Code HTTP `PreToolUse` 钩子 P95 仅 0.50–0.62 ms（预测热路径 0.17–0.30 ms）；未知黑盒脚本 `./opaque_eval.sh` 实测第 1 次触发 250ms 兜底迁移（`demoted=True`），第 2 次在同一真实会话中直接命中 `online_calibrated` 事前直达重池（`demoted=False`）。"
    )

    # =========================================================================
    # SLIDE 7: 后续项目执行计划与待确认事项（纯项目交付导向，零论文！）
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "后续项目执行计划与待确认事项", "承接已接入真实 Claude Code 的 16 核原型，按“调优扩规模 → 系统评估 → 稳定交付”推进", 7)

    add_styled_table(
        s7, 0.55, 1.50,
        col_widths=[2.10, 1.75, 4.95, 3.43],
        row_heights=[0.50, 1.15, 1.15, 0.92],
        rows=[
            ["项目阶段", "预计周期", "核心工程任务", "交付物与验收标准"],
            ["阶段二（续）：\n公平性调优与\n规模扩展", "未来 3–4 周\n（12 月）",
             "1. 基于已通的 Claude Code 网关扩至 50+ 并发与长程回放\n"
             "2. 调优核保留上限与公平保底，压低重编译任务让渡\n"
             "3. 完善 OOM / fork 风暴防护与真实云端 API 代理模式",
             "交付：可支撑高并发长跑的运行时系统\n验收：50+ 并发长跑零泄漏、重任务让渡\n可控、钩子决策开销稳定 < 1 ms"],
            ["阶段三：\n16 核系统评估\n与压力测试", "约 4–5 周\n（明年 1 月）",
             "1. 真实 Claude Code 16 核流量动态切换（Phase-Shift）\n"
             "2. 对比 6 类基线与固定内存上限最大并发密度压测\n"
             "3. 关键模块消融（在线自校准/对齐/兜底）与公平性实测",
             "交付：完整 16 核系统评估基准与报告\n验收：动态场景尾时延 P95、敏感负载\n时延与资源效率全面稳定胜出"],
            ["阶段四：\n工程打磨与\n项目稳定交付", "明年 2 月起",
             "1. 整理一键部署脚本、配置文档与全量可复现测试套件\n"
             "2. 根据项目需求对接目标运行环境与后续迭代优化",
             "交付：文档齐备、可一键复现与\n部署的多智能体运行时调度系统"],
        ],
        font_size=12.3,
        bold_cols={0},
    )

    add_card(s7, 0.55, 5.42, 12.23, 1.40, fill=C_BG_AMBER, border=C_AMBER, accent_left=C_AMBER)
    add_textbox(s7, 0.82, 5.52, 11.75, 0.34, "本次组会希望与导师确认的两件事", size=15.5, bold=True, color=C_AMBER)
    add_textbox(
        s7, 0.82, 5.92, 11.75, 0.80,
        "1. 项目核心优化优先级：调度目标以“优先压低敏感/轻负载尾时延”为主，还是对重任务吞吐设定硬性上限？\n"
        "2. 后续评测负载范围：阶段三评估聚焦现有三类真实任务 + 跨生态构建测试，还是需要再补其他特定业务负载？",
        size=13.4, color=C_INK, line_spacing=1.38,
    )

    add_notes(
        s7,
        "后续项目执行计划与待确认事项",
        "最后一页是接下来的项目执行计划，完全按工程落地和验收节点来排：\n\n"
        "1. 12 月（未来 3–4 周），完成阶段二收尾：目前我们已经把真实 Claude Code HTTP 钩子网关在 16 核 20–24 路并发上跑通了，接下来重点做三件事——把真实并发规模扩到 50+ 路和长程回放、调优宏观洁净核保留比例以压低高并发下 C++ 等重编译任务的局部让渡（比如 20 路跨生态里总 Makespan 快了 8.6%、QA P95 降了 64%，但 C++ 均耗从 9.8s 略增到 13.1s，下一步要把这个权衡调得更平顺）、以及补齐真实云端 API 代理模式与极端 OOM/fork 防护。\n\n"
        "2. 明年 1 月（约 4–5 周），集中做阶段三的 16 核真实 Claude Code 系统级评估：跑在线流量比例动态突变（Phase-Shift）、对比 6 类基线、做固定内存上限下的最大无 OOM 并发密度压测以及各模块消融。\n\n"
        "3. 明年 2 月起进入工程打磨和项目交付，补齐一键部署、配置文档和全套复现测试脚本。\n\n"
        "最后想和老师确认两件事，方便我定死下一阶段的调优和评测边界：第一，项目调度目标您看是优先死保敏感负载与轻调用的低尾时延，还是同时给重任务让渡设一个硬上限？第二，后续系统评估是聚焦现有三类真实任务加跨生态构建测试，还是您希望再补一类特定业务负载？请老师指导！"
    )

    prs.save(OUT_PPTX)
    print(f"Saved PPTX -> {OUT_PPTX} ({len(prs.slides)} slides)")

    md_lines = [
        "# 组会汇报演讲备注讲稿（2026-11-25）",
        "",
        f"- 对应 PPT：`{OUT_PPTX.name}`（共 {len(SLIDE_SCRIPTS)} 页，16:9 宽屏，纯项目汇报口径）",
        "- 汇报策略：重点系统呈现 6 组动机实验（每组讲清为什么做、怎么做、实测结果、导出动机）+ 最新 16 核原型进展与后续项目计划；页面只做展示、细节全部放在备注。",
        "",
    ]
    for item in SLIDE_SCRIPTS:
        md_lines.append(f"## 第 {item['slide']} 页：{item['title']}")
        md_lines.append("")
        md_lines.append(item["notes"])
        md_lines.append("")
    OUT_NOTES.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Saved speaker notes -> {OUT_NOTES}")


if __name__ == "__main__":
    build_deck()
