#!/usr/bin/env python3
"""Build a crisp, visual-first, low-text 8-slide advisor briefing PPTX (2026-12-09).

Slides 2-4 use custom 300-DPI architecture & mechanism diagrams instead of walls of text,
followed by 4 high-impact experiment charts across Slides 5-7 and a concise closing decision slide.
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
OUT_PPTX = HERE / "导师汇报-多Agent并发调度系统与公开基准实测-20261209.pptx"

FONT = "Noto Sans CJK SC"
TOTAL_PAGES = 8

# Restrained academic-executive palette
C_NAVY = RGBColor(0x1B, 0x3A, 0x5C)
C_BLUE = RGBColor(0x2B, 0x6C, 0xB0)
C_TEAL = RGBColor(0x14, 0x7A, 0x63)
C_AMBER = RGBColor(0xB8, 0x62, 0x10)
C_RED = RGBColor(0xC0, 0x39, 0x2B)
C_INK = RGBColor(0x1E, 0x29, 0x3B)
C_MUTED = RGBColor(0x52, 0x60, 0x71)
C_LIGHT = RGBColor(0x94, 0xA3, 0xB8)
C_ICE = RGBColor(0xD8, 0xE7, 0xF5)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BORDER = RGBColor(0xD5, 0xDE, 0xE7)
C_BG_CARD = RGBColor(0xF6, 0xF8, 0xFB)
C_BG_BLUE = RGBColor(0xED, 0xF4, 0xFC)
C_BG_TEAL = RGBColor(0xEB, 0xF7, 0xF4)
C_BG_AMBER = RGBColor(0xFD, 0xF5, 0xEC)


def add_rect(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: RGBColor,
    border: RGBColor | None = None,
    border_pt: float = 1.0,
    rounded: bool = False,
) -> Any:
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if border is not None:
        shp.line.color.rgb = border
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    if rounded and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.08
    return shp


def add_textbox(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    size: float = 14.0,
    bold: bool = False,
    color: RGBColor = C_INK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.24,
    space_after: float = 4.0,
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
        p.space_after = Pt(space_after if idx < len(lines) - 1 else 0)
        r = p.add_run()
        r.text = line
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return tb


def add_kv_bullets(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    items: list[tuple[str, str]],
    tag_color: RGBColor = C_NAVY,
    size: float = 12.0,
    line_spacing: float = 1.26,
    space_after: float = 8.0,
) -> Any:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    for idx, (tag, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after if idx < len(items) - 1 else 0)
        r0 = p.add_run()
        r0.text = "▪ "
        r0.font.name = FONT
        r0.font.size = Pt(size)
        r0.font.bold = True
        r0.font.color.rgb = tag_color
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


def add_header(slide: Any, page_num: int, title: str, subtitle: str) -> None:
    add_rect(slide, 0.0, 0.0, 13.333, 0.08, C_NAVY)
    add_textbox(slide, 0.55, 0.24, 11.4, 0.48, title, size=23.5, bold=True, color=C_NAVY, line_spacing=1.05, space_after=0)
    add_textbox(slide, 0.55, 0.72, 11.8, 0.34, subtitle, size=12.3, bold=False, color=C_MUTED, line_spacing=1.05, space_after=0)
    add_rect(slide, 0.55, 1.09, 12.23, 0.018, C_BORDER)
    add_textbox(
        slide, 0.55, 7.12, 9.0, 0.28,
        "多 Agent 并发资源调度运行时 · 导师汇报",
        size=9.5, color=C_LIGHT, line_spacing=1.0, space_after=0,
    )
    add_textbox(
        slide, 11.5, 7.12, 1.28, 0.28,
        f"{page_num} / {TOTAL_PAGES}",
        size=9.5, bold=True, color=C_MUTED, align=PP_ALIGN.RIGHT, line_spacing=1.0, space_after=0,
    )


def build_slide_1(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_rect(slide, 0.0, 0.0, 13.333, 4.45, C_NAVY)
    add_rect(slide, 0.0, 4.45, 13.333, 0.09, C_TEAL)

    add_textbox(
        slide, 0.85, 1.05, 11.6, 0.85,
        "多 Agent 并发资源调度运行时",
        size=38.0, bold=True, color=C_WHITE, line_spacing=1.1, space_after=0,
    )
    add_textbox(
        slide, 0.85, 2.02, 11.4, 0.65,
        "当前系统设计与官方公开数据集实机评测汇报",
        size=21.0, bold=False, color=C_ICE, line_spacing=1.15, space_after=0,
    )
    add_textbox(
        slide, 0.85, 3.25, 11.4, 0.45,
        "独立 16 物理核实测  ·  真实 Claude Code 96–110 路并发  ·  零标签 / 零离线训练  ·  2026-12-09",
        size=13.5, bold=False, color=RGBColor(0xB6, 0xCC, 0xE2), line_spacing=1.1, space_after=0,
    )

    kpis = [
        ("40 / 40 项全胜", "4 种官方公开负载配比（96GB）", "整批耗时 -5%~-9% · 长尾 P95 -8%~-15%\n峰值内存 -12%~-22% · 进程数 -35%~-61%", C_NAVY, C_BG_BLUE),
        ("0 失败 · 快 2.3×", "110 路公开任务 @ 20GB 紧内存", "Linux 28 题崩溃（16 次 OOM）\n我们 0 失败全过 · 峰值稳控 19.65GB", C_TEAL, C_BG_TEAL),
        ("+24.5% 吞吐", "96 路满载持续流（360 次闭环）", "长尾耗时 P95 -51.5% · 进程数 -50.1%\n142 / 142 自动化测试全部通过", C_BLUE, C_BG_CARD),
    ]
    cw = 3.82
    gap = 0.38
    start_x = 0.56
    for i, (big, sub, desc, accent, bg) in enumerate(kpis):
        x = start_x + i * (cw + gap)
        add_rect(slide, x, 4.92, cw, 2.05, bg, border=C_BORDER, border_pt=1.0, rounded=True)
        add_rect(slide, x, 4.92, cw, 0.08, accent)
        add_textbox(slide, x + 0.20, 5.14, cw - 0.40, 0.55, big, size=24.0, bold=True, color=accent, line_spacing=1.05, space_after=0)
        add_textbox(slide, x + 0.20, 5.72, cw - 0.40, 0.34, sub, size=12.5, bold=True, color=C_INK, line_spacing=1.1, space_after=0)
        add_textbox(slide, x + 0.20, 6.12, cw - 0.40, 0.72, desc, size=11.0, color=C_MUTED, line_spacing=1.24, space_after=0)


def build_slide_2(prs: Presentation) -> None:
    """Visual-first architecture overview: 1 large closed-loop diagram + 3 short trait badges."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide, 2,
        "系统整体架构：执行前预测与闭环资源调度",
        "一图总览全链路：工具启动前拦截预测 → 轻重分流与准入对齐 → 共享核执行与实测回传更新",
    )

    add_rect(slide, 0.48, 1.24, 12.37, 4.78, C_WHITE, border=C_BORDER, border_pt=1.0, rounded=True)
    slide.shapes.add_picture(str(CHARTS / "chart_arch_overview.png"), Inches(0.62), Inches(1.32), width=Inches(12.08))

    # 3 super-concise bottom trait pills (visual, zero paragraphs)
    traits = [
        ("零离线训练", "纯在线回归边跑边学，单次决策 < 0.1ms", C_BLUE, C_BG_BLUE),
        ("零业务标签", "自动识别轻重与冷/增量阶段，50ms 监控兜底", C_TEAL, C_BG_TEAL),
        ("零固定阈值", "内存与并发全按硬件比例自适应，跨规格通用", C_NAVY, C_BG_CARD),
    ]
    tw = 3.98
    tgap = 0.215
    ty = 6.18
    for i, (tt, tb, col, bg) in enumerate(traits):
        x = 0.48 + i * (tw + tgap)
        add_rect(slide, x, ty, tw, 0.76, bg, border=C_BORDER, border_pt=1.0, rounded=True)
        add_rect(slide, x, ty, 0.09, 0.76, col)
        add_textbox(slide, x + 0.20, ty + 0.07, tw - 0.30, 0.28, tt, size=12.2, bold=True, color=col, line_spacing=1.0, space_after=0)
        add_textbox(slide, x + 0.20, ty + 0.37, tw - 0.30, 0.32, tb, size=10.6, color=C_INK, line_spacing=1.05, space_after=0)


def build_slide_3(prs: Presentation) -> None:
    """Mechanism Deep-Dive 1: side-by-side visual diagrams for Online Prediction & Dynamic CPU Scheduling."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide, 3,
        "核心机制（一）：在线资源预测与动态算力调度",
        "左侧：5 维在线学习与纠错闭环 ｜ 右侧：共享物理核动态权重与重池三步并发控制",
    )

    # Left visual panel
    add_rect(slide, 0.48, 1.24, 6.08, 4.76, C_WHITE, border=C_BORDER, border_pt=1.0, rounded=True)
    slide.shapes.add_picture(str(CHARTS / "chart_mech_predictor.png"), Inches(0.62), Inches(1.38), width=Inches(5.80))

    # Right visual panel
    add_rect(slide, 6.77, 1.24, 6.08, 4.76, C_WHITE, border=C_BORDER, border_pt=1.0, rounded=True)
    slide.shapes.add_picture(str(CHARTS / "chart_mech_cpu_sched.png"), Inches(6.91), Inches(1.38), width=Inches(5.80))

    # Bottom concise 1-line summary pills
    add_rect(slide, 0.48, 6.14, 6.08, 0.80, C_BG_BLUE, border=C_BLUE, border_pt=1.1, rounded=True)
    add_textbox(
        slide, 0.66, 6.20, 5.72, 0.68,
        "预测效果：公开真实大仓流式实测，重任务耗时相对误差降 51.1%，\n热路径 P95 仅 92.6 µs，几乎零调度开销。",
        size=11.3, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.24, space_after=0,
    )

    add_rect(slide, 6.77, 6.14, 6.08, 0.80, C_BG_TEAL, border=C_TEAL, border_pt=1.1, rounded=True)
    add_textbox(
        slide, 6.95, 6.20, 5.72, 0.68,
        "算力效果：动态权重实现 0 次物理核重建，峰值进程数降 35%–61%，\n总 CPU 消耗降低 12%–15%，同时消除短任务排队阻塞。",
        size=11.3, bold=True, color=C_TEAL, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.24, space_after=0,
    )


def build_slide_4(prs: Presentation) -> None:
    """Mechanism Deep-Dive 2: Left stacked memory reservation diagram + Right 3 crisp engineering cards."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide, 4,
        "核心机制（二）：事前内存预留与高并发工程保障",
        "按总内存比例自动适配不同规格机器，并从执行层和网关层消除高并发卡死与资源泄漏",
    )

    # Left: Memory reservation 3-zone diagram
    add_rect(slide, 0.48, 1.24, 6.55, 5.66, C_WHITE, border=C_BORDER, border_pt=1.0, rounded=True)
    slide.shapes.add_picture(str(CHARTS / "chart_mech_memory.png"), Inches(0.60), Inches(1.36), width=Inches(6.30))
    # Compact formula strip inside bottom of left card
    add_rect(slide, 0.68, 6.12, 6.15, 0.60, C_BG_BLUE, border=C_BORDER, border_pt=0.8, rounded=True)
    add_textbox(
        slide, 0.80, 6.17, 5.90, 0.50,
        "健康区安全扩容名额 = floor( (65% × 总内存 - 已用及已预留) / (2 × 单任务预估) )",
        size=10.8, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.0, space_after=0,
    )

    # Right: 3 clean visual flow cards (minimal text, structured step flow)
    add_textbox(slide, 7.28, 1.24, 5.5, 0.34, "高并发执行稳定性保障", size=14.2, bold=True, color=C_NAVY, space_after=0)

    rcards = [
        (
            "1. 临时脚本文件启动（防解析卡死）",
            C_NAVY,
            C_BG_CARD,
            "包装命令写入私有 .sh  →  仅回传单行 setsid -w bash <.sh>",
            "彻底避免复杂多行脚本与单引号转义拖死解析器，执行完自动清理。",
        ),
        (
            "2. 网关断连即时回收（防名额泄漏）",
            C_TEAL,
            C_BG_TEAL,
            "捕获写回断连异常  →  立即释放槽位与在途内存预留",
            "高压排队触发客户端超时断开时零资源挂死；关闭时统一唤醒全部等待线程。",
        ),
        (
            "3. 全流程自动化回归与独立审计",
            C_BLUE,
            C_BG_BLUE,
            "67 项运行时/真 cgroup 测试  +  75 项录制回放测试 = 142/142 通过",
            "每次实测均核验 0 核逃逸、0 残留；公开数据集已完成独立反作弊审计。",
        ),
    ]
    ry = 1.66
    rh = 1.56
    rgap = 0.24
    for i, (rt, col, bg, flow_line, sub_line) in enumerate(rcards):
        y = ry + i * (rh + rgap)
        add_rect(slide, 7.28, y, 5.57, rh, bg, border=C_BORDER, border_pt=1.0, rounded=True)
        add_rect(slide, 7.28, y, 0.10, rh, col)
        add_textbox(slide, 7.50, y + 0.10, 5.20, 0.32, rt, size=13.0, bold=True, color=col, line_spacing=1.0, space_after=0)
        # Flow highlight strip
        add_rect(slide, 7.50, y + 0.48, 5.18, 0.38, C_WHITE, border=col, border_pt=0.9, rounded=True)
        add_textbox(slide, 7.58, y + 0.51, 5.02, 0.32, flow_line, size=10.4, bold=True, color=C_INK,
                    valign=MSO_ANCHOR.MIDDLE, line_spacing=1.0, space_after=0)
        add_textbox(slide, 7.50, y + 0.94, 5.18, 0.52, sub_line, size=10.6, color=C_MUTED, line_spacing=1.22, space_after=0)


def build_slide_5(prs: Presentation) -> None:
    """Evaluation Benchmarks & Predictor Accuracy."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide, 5,
        "评测体系：100% 官方公开基准与在线预测精度",
        "独立空闲 16 物理核服务器 · 真实 Claude Code 96–110 路并发 · 零标签 · 1:1 真实大模型等待",
    )

    add_textbox(slide, 0.56, 1.24, 6.4, 0.34, "官方公开数据集覆盖（多形态本地工具负载）", size=14.0, bold=True, color=C_NAVY, space_after=0)
    rows_data = [
        ("官方数据集", "覆盖负载形态与代表任务", "当前状态"),
        ("Multi-SWE-bench", "重型多核编译 + 高频并发测试\n(C/C++、Rust、Go、JS 开源大仓)", "核心 4 配比 +\n20GB 紧内存实测"),
        ("SWE-bench Verified", "中轻量脚本执行 + 逻辑排查\n(sympy、django 大型工程)", "核心 4 配比 +\n20GB 紧内存实测"),
        ("BigCodeBench", "数据分析 / 科学计算 / SQLite / 绘图\n(NumPy / SciPy / Pandas / Sklearn)", "核心 4 配比 +\n20GB 紧内存实测"),
        ("Terminal-Bench", "系统运维 / 存储恢复 / 金融数据处理\n(原生零 Docker 多领域命令行任务)", "已纳入新盲录集\n并完成独立审计"),
    ]
    tbl_shape = slide.shapes.add_table(len(rows_data), 3, Inches(0.56), Inches(1.62), Inches(6.55), Inches(2.95))
    tbl = tbl_shape.table
    tbl.columns[0].width = Inches(1.78)
    tbl.columns[1].width = Inches(3.27)
    tbl.columns[2].width = Inches(1.50)

    for r_idx, row in enumerate(rows_data):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = C_NAVY
            else:
                cell.fill.fore_color.rgb = C_WHITE if r_idx % 2 == 1 else C_BG_CARD
            tf = cell.text_frame
            tf.word_wrap = True
            tf.margin_left = Inches(0.08)
            tf.margin_right = Inches(0.06)
            tf.margin_top = Inches(0.04)
            tf.margin_bottom = Inches(0.04)
            lines = val.split("\n")
            for li, ln in enumerate(lines):
                p = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
                p.line_spacing = 1.15
                p.space_after = Pt(0)
                run = p.add_run()
                run.text = ln
                run.font.name = FONT
                run.font.size = Pt(10.8 if r_idx == 0 else 10.2)
                run.font.bold = (r_idx == 0 or c_idx == 0)
                run.font.color.rgb = C_WHITE if r_idx == 0 else (C_NAVY if c_idx == 0 else C_INK)

    add_rect(slide, 0.56, 4.76, 6.55, 2.12, C_BG_CARD, border=C_BORDER, border_pt=1.0, rounded=True)
    add_textbox(slide, 0.74, 4.86, 6.2, 0.30, "统一实测与质量口径", size=12.8, bold=True, color=C_NAVY, space_after=0)
    add_kv_bullets(
        slide, 0.72, 5.18, 6.22, 1.62,
        [
            ("硬件与并发：", "独立 16 物理核 (NUMA 1)，96–110 路真实 Claude Code 进程同发。"),
            ("1:1 真实回放：", "逐帧保留真实大模型等待与流式输出节奏，全程零任务标签盲跑。"),
            ("公平与完备：", "正反交替跑序消偏；0 核逃逸、0 残留；142/142 自动化测试通过。"),
        ],
        tag_color=C_TEAL, size=11.0, line_spacing=1.22, space_after=6.0,
    )

    add_rect(slide, 7.36, 1.26, 5.42, 4.02, C_WHITE, border=C_BORDER, border_pt=1.0, rounded=True)
    slide.shapes.add_picture(str(CHARTS / "chart_predictor.png"), Inches(7.48), Inches(1.60), width=Inches(5.18))

    add_rect(slide, 7.36, 5.46, 5.42, 1.42, C_BG_TEAL, border=C_TEAL, border_pt=1.2, rounded=True)
    add_textbox(slide, 7.56, 5.58, 5.02, 0.36, "在线预测核心实测", size=13.0, bold=True, color=C_TEAL, space_after=0)
    add_textbox(
        slide, 7.56, 5.96, 5.02, 0.82,
        "▪ 重任务时长预测相对误差降 51.1%（8.54 → 4.18）\n▪ 预测热路径 P95 仅 92.6 微秒，可忽略不计",
        size=11.6, bold=False, color=C_INK, line_spacing=1.30, space_after=4,
    )


def build_slide_6(prs: Presentation) -> None:
    """Result 1: 96 GiB x 4 Official Public Workload Mixtures."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide, 6,
        "核心结果 1：正常内存（96GB）× 4 种负载画像全面胜过 Linux",
        "从 3 套官方公开集抽样构造 4 种资源配比（均衡 / 75% 高频突发 / 75% 轻交互分析 / 75% 重计算高内存）· 零标签盲跑",
    )

    add_rect(slide, 0.48, 1.22, 12.37, 4.46, C_WHITE, border=C_BORDER, border_pt=1.0, rounded=True)
    slide.shapes.add_picture(str(CHARTS / "chart_4mix_matrix.png"), Inches(0.58), Inches(1.30), width=Inches(12.17))

    pills = [
        ("整批总耗时", "-5.1% ~ -9.2%", C_NAVY, C_BG_BLUE),
        ("任务长尾 P95", "-8.2% ~ -15.1%", C_TEAL, C_BG_TEAL),
        ("轻命令 P95 延迟", "-31.3% ~ -73.1%", C_BLUE, C_BG_BLUE),
        ("峰值内存 / 进程数", "-12%~-22% / -35%~-61%", C_AMBER, C_BG_AMBER),
    ]
    pw = 2.94
    pgap = 0.20
    py = 5.82
    for i, (lbl, val, col, bg) in enumerate(pills):
        x = 0.48 + i * (pw + pgap)
        add_rect(slide, x, py, pw, 0.72, bg, border=C_BORDER, border_pt=1.0, rounded=True)
        add_textbox(slide, x + 0.12, py + 0.06, pw - 0.24, 0.25, lbl, size=10.5, bold=True, color=C_MUTED,
                    align=PP_ALIGN.CENTER, line_spacing=1.0, space_after=0)
        add_textbox(slide, x + 0.10, py + 0.33, pw - 0.20, 0.34, val, size=14.2, bold=True, color=col,
                    align=PP_ALIGN.CENTER, line_spacing=1.0, space_after=0)

    add_rect(slide, 0.48, 6.64, 12.37, 0.40, C_NAVY, rounded=True)
    add_textbox(
        slide, 0.65, 6.67, 12.0, 0.34,
        "结论：4 种差异化负载画像 × 10 项全局核心指标 = 40 / 40 全胜 Linux（总 CPU 同步省 12%–15%），收益不依赖特定任务比例。",
        size=11.8, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.0, space_after=0,
    )


def build_slide_7(prs: Presentation) -> None:
    """Result 2: 20 GiB Tight Memory & 96-Way Sustained Stream."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide, 7,
        "核心结果 2：20GB 紧内存极限 & 96 路满载持续流",
        "高内存压力下实现 0 OOM 稳定快跑；高饱和持续流下吞吐提升与长尾耗时腰斩同步达成",
    )

    add_rect(slide, 0.48, 1.24, 6.08, 4.74, C_WHITE, border=C_BORDER, border_pt=1.0, rounded=True)
    slide.shapes.add_picture(str(CHARTS / "chart_20g_tight_mem.png"), Inches(0.60), Inches(1.33), width=Inches(5.84))

    add_rect(slide, 6.77, 1.24, 6.08, 4.74, C_WHITE, border=C_BORDER, border_pt=1.0, rounded=True)
    slide.shapes.add_picture(str(CHARTS / "chart_sustained96.png"), Inches(6.89), Inches(1.36), width=Inches(5.84))

    add_rect(slide, 0.48, 6.12, 6.08, 0.86, C_BG_TEAL, border=C_TEAL, border_pt=1.2, rounded=True)
    add_textbox(
        slide, 0.64, 6.19, 5.76, 0.72,
        "20GB 无 swap 极限：Linux 28 题崩溃（16 次 OOM），\n我们 0 失败全过、峰值稳控 19.65GB、总耗时快 2.3×、均值快 3.7×。",
        size=11.4, bold=True, color=C_TEAL, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.25, space_after=0,
    )

    add_rect(slide, 6.77, 6.12, 6.08, 0.86, C_BG_BLUE, border=C_BLUE, border_pt=1.2, rounded=True)
    add_textbox(
        slide, 6.93, 6.19, 5.76, 0.72,
        "96 路满载持续流：整批吞吐 +24.5%，总耗时 -19.7%，\n任务长尾 P95 腰斩（95.3s → 46.2s，-51.5%），进程数降 50.1%。",
        size=11.4, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.25, space_after=0,
    )


def build_slide_8(prs: Presentation) -> None:
    """Summary & Next-Step Choices."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide, 8,
        "阶段总结与下一步方向",
        "单机通用调度闭环与公开权威验证均已完成，请导师指导下一阶段主攻重点",
    )

    status_cards = [
        ("系统通用性闭环", "纯在线 5 维预测 + 动态权重 + 压力伸缩 + 按比例内存准入；零离线训练、零任务标签、零固定阈值。", C_NAVY, C_BG_BLUE),
        ("公开基准全面验证", "4 种公开配比 40/40 胜 Linux；20GB 紧内存 0 失败快 2.3×；96 路满载吞吐 +24.5%、长尾 -51.5%。", C_TEAL, C_BG_TEAL),
        ("工程与审计完备", "142/142 自动化测试通过；全部实测 0 核逃逸、0 残留；新 4 数据集盲录版已完成独立反作弊审计。", C_BLUE, C_BG_CARD),
    ]
    sw = 3.92
    sgap = 0.23
    for i, (t, b, col, bg) in enumerate(status_cards):
        x = 0.56 + i * (sw + sgap)
        add_rect(slide, x, 1.32, sw, 1.72, bg, border=C_BORDER, border_pt=1.0, rounded=True)
        add_rect(slide, x, 1.32, 0.10, 1.72, col)
        add_textbox(slide, x + 0.22, 1.46, sw - 0.34, 0.34, t, size=14.0, bold=True, color=col, space_after=0)
        add_textbox(slide, x + 0.22, 1.86, sw - 0.34, 1.06, b, size=11.5, color=C_INK, line_spacing=1.28, space_after=0)

    add_textbox(slide, 0.56, 3.32, 12.0, 0.38, "下一步可选重点方向（可单选主攻或分阶段推进）", size=15.0, bold=True, color=C_NAVY, space_after=0)

    next_cards = [
        (
            "方向 A · 偏论文深度：单机调度精细化挖潜",
            C_TEAL,
            C_BG_TEAL,
            [
                ("新盲录公开基线：", "在已纳入 Terminal-Bench 的 4 套官方盲录集上完成全量实机基线。"),
                ("预测与分流细化：", "引入命令作用域特征区分单测与全量套件；为短增量任务落独立微突发通道。"),
                ("利用率继续拔高：", "用内存预测置信度替代固定保底提升紧内存并发；探索空闲持槽动态让核。"),
            ],
        ),
        (
            "方向 B · 偏工程落地：大机多节点规模扩展",
            C_NAVY,
            C_BG_BLUE,
            [
                ("多 NUMA 大机扩展：", "从 16 核扩展至 64 / 128 核多 NUMA 服务器，按节点分域调度避免跨核抖动。"),
                ("跨节点会话路由：", "前置轻量会话路由器，按各域实时负载与内存余量自动分配 Agent 落点。"),
                ("生产环境对接：", "对接真实上游大模型代理与 200+ 路大规模并发容器/宿主机部署验证。"),
            ],
        ),
    ]
    nw = 5.98
    ngap = 0.27
    ny = 3.82
    nh = 3.04
    for i, (ntitle, col, bg, items) in enumerate(next_cards):
        x = 0.56 + i * (nw + ngap)
        add_rect(slide, x, ny, nw, nh, bg, border=col, border_pt=1.3, rounded=True)
        add_rect(slide, x, ny, nw, 0.48, col)
        add_textbox(slide, x + 0.20, ny + 0.08, nw - 0.40, 0.34, ntitle, size=14.0, bold=True, color=C_WHITE,
                    valign=MSO_ANCHOR.MIDDLE, line_spacing=1.0, space_after=0)
        add_kv_bullets(slide, x + 0.18, ny + 0.62, nw - 0.36, nh - 0.74, items, tag_color=col, size=12.0, line_spacing=1.28, space_after=10.0)


def attach_speaker_notes(prs: Presentation) -> None:
    """Attach per-slide speaker notes from 演讲稿.md so Presenter View works automatically."""
    import re
    script_path = HERE / "演讲稿.md"
    if not script_path.is_file():
        return
    txt = script_path.read_text(encoding="utf-8")
    # Split on ### P1..P8 headers up to ## 第二部分
    main_part = txt.split("## 第二部分", 1)[0]
    sections = re.split(r"(?m)^###\s+P\d+\s*·[^\n]*\n+", main_part)[1:]
    for slide, sec in zip(prs.slides, sections):
        clean = re.sub(r"\n+---\s*$", "", sec.strip()).strip()
        slide.notes_slide.notes_text_frame.text = clean


def main() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    build_slide_1(prs)
    build_slide_2(prs)
    build_slide_3(prs)
    build_slide_4(prs)
    build_slide_5(prs)
    build_slide_6(prs)
    build_slide_7(prs)
    build_slide_8(prs)
    attach_speaker_notes(prs)

    prs.save(OUT_PPTX)
    print(f"Saved {len(prs.slides)}-slide PPTX -> {OUT_PPTX}")


if __name__ == "__main__":
    main()
