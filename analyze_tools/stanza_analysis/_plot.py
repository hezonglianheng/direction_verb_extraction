"""Stanza 句法分析结果的 SVG 绘图。

只依赖 matplotlib；使用无界面后端，显式输出 SVG。中文依赖系统 CJK 字体，
``resolve_cjk_font`` 会优先使用调用方指定的字体文件，其次按常见字体名探测，
最后扫描 matplotlib 已登记的字体，避免在缺字环境下静默输出方框。
"""

from __future__ import annotations

import math
import textwrap
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.ft2font import FT2Font
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path as MplPath

matplotlib.rcParams["svg.fonttype"] = "path"
"""SVG 中的文字转成路径，换机器打开时不依赖本机字体。"""

matplotlib.rcParams["axes.unicode_minus"] = False

CJK_FONT_CANDIDATES = (
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "PingFang SC",
    "WenQuanYi Zen Hei",
    "Arial Unicode MS",
    "SimSun",
)

_CJK_PROBE = "中"
_TOKEN_COLORS = {
    "ADJ": "#2F6DB3",
    "ADP": "#8C6D1F",
    "ADV": "#B05A00",
    "AUX": "#7A4E9E",
    "CCONJ": "#6A6A6A",
    "DET": "#6A6A6A",
    "NOUN": "#1F7A4D",
    "NUM": "#B03A48",
    "PART": "#8A5A00",
    "PRON": "#8E44AD",
    "PROPN": "#1F7A4D",
    "PUNCT": "#999999",
    "SCONJ": "#6A6A6A",
    "SYM": "#666666",
    "VERB": "#B22222",
    "X": "#666666",
}


def _font_covers(path: str | Path) -> bool:
    try:
        return FT2Font(str(path)).get_char_index(ord(_CJK_PROBE)) != 0
    except (OSError, RuntimeError, ValueError):
        return False


@lru_cache(maxsize=1)
def _scan_installed_cjk_font() -> str | None:
    """在 matplotlib 已登记的字体中找第一个含“中”字形的文件。"""
    # 触发字体缓存初始化；首次导入 matplotlib 时 ttflist 可能还是空的。
    font_manager.findfont(FontProperties(family="DejaVu Sans"))
    seen: set[str] = set()
    for entry in font_manager.fontManager.ttflist:
        path = entry.fname
        if path in seen:
            continue
        seen.add(path)
        if _font_covers(path):
            return path
    return None


def resolve_cjk_font(font_path: str | Path | None = None) -> FontProperties | None:
    """返回可绘制中文的字体；找不到时返回 ``None``（调用方负责警告）。"""
    if font_path:
        path = Path(font_path).expanduser()
        if not path.is_file():
            raise ValueError(f"字体文件不存在：{path}")
        if not _font_covers(path):
            raise ValueError(f"字体文件不含中文字形（未找到“{_CJK_PROBE}”）：{path}")
        return FontProperties(fname=str(path))

    for name in CJK_FONT_CANDIDATES:
        try:
            path = font_manager.findfont(
                FontProperties(family=name), fallback_to_default=False
            )
        except ValueError:
            continue
        if _font_covers(path):
            return FontProperties(fname=path)

    path = _scan_installed_cjk_font()
    if path:
        return FontProperties(fname=path)
    return None


def _apply_font(artist, font: FontProperties | None) -> None:
    if font is not None:
        artist.set_fontproperties(font)


def _token_font_size(count: int) -> float:
    if count <= 18:
        return 11.0
    if count <= 30:
        return 9.5
    if count <= 45:
        return 8.0
    return 6.8


def _arc_lanes(arcs: Sequence[tuple[int, int, int, int]]) -> list[int]:
    """按区间重叠情况给依存弧分配车道，减少完全重合。

    ``arcs`` 每项为 ``(start, end, dependent_index, head_index)``，区间两端均为
    词下标。共享端点的弧也视为重叠，因为两条弧会在同一个词上方汇合。
    """
    lanes: list[list[tuple[int, int]]] = []
    assigned: list[int] = [0] * len(arcs)
    order = sorted(range(len(arcs)), key=lambda i: (arcs[i][1] - arcs[i][0], arcs[i][0]))
    for idx in order:
        start, end, _, _ = arcs[idx]
        for lane, intervals in enumerate(lanes):
            if all(end < left or start > right for left, right in intervals):
                intervals.append((start, end))
                assigned[idx] = lane
                break
        else:
            lanes.append([(start, end)])
            assigned[idx] = len(lanes) - 1
    return assigned


def _arrow_head_x(start: int, end: int, head_index: int) -> float:
    """返回箭头应落下的横坐标（支配词在左端或右端）。"""
    return start + 0.5 if head_index == start else end + 0.5


def _arrow_triangle(
    head_x: float,
    mid: float,
    control_y: float,
    base_y: float,
) -> list[tuple[float, float]]:
    """构造指向 ``head_x`` 的箭头三角形；尖端必须落在支配词一端。"""
    dx, dy = head_x - mid, base_y - control_y
    norm = math.hypot(dx, dy) or 1.0
    ux, uy = dx / norm, dy / norm
    px, py = -uy, ux
    tip = 0.085
    half = 0.045
    return [
        (head_x, base_y),
        (head_x - ux * tip + px * half, base_y - uy * tip + py * half),
        (head_x - ux * tip - px * half, base_y - uy * tip - py * half),
    ]


def render_dependency_tree(
    sentence,
    output_path: str | Path,
    *,
    title: str | None = None,
    font: FontProperties | None = None,
) -> Path:
    """把一个句子的依存树画成 SVG。

    ``sentence`` 需要提供 ``tokens``，每项至少有 ``id/text/upos/xpos/head/deprel``。
    """
    words = list(getattr(sentence, "tokens", ()) or ())
    if not words:
        raise ValueError("句子没有可绘制的词")

    count = len(words)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    base_y = 0.32
    arcs: list[tuple[int, int, int, int]] = []
    roots: list[int] = []
    for index, word in enumerate(words):
        head = int(getattr(word, "head", 0) or 0)
        if head == 0 or head == word.id or not 1 <= head <= count:
            roots.append(index)
            continue
        start, end = sorted((index, head - 1))
        arcs.append((start, end, index, head - 1))

    lanes = _arc_lanes(arcs)
    rises = [
        max(0.0, 0.45 + 0.16 * (end - start) + lane * 0.42)
        for (_start, _end, _dep, _head), lane in zip(arcs, lanes)
    ]
    top = base_y + max(rises + [0.35]) + 0.45
    if roots:
        top = max(top, 1.55)

    width = max(7.0, min(50.0, count * 0.62))
    height = max(3.2, min(16.0, top + 2.3))
    fig, ax = plt.subplots(figsize=(width, height))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.axis("off")

    font_size = _token_font_size(count)
    pos_size = max(6.0, font_size - 2.4)
    id_size = max(5.5, font_size - 3.2)

    for index, word in enumerate(words):
        x = index + 0.5
        upos = getattr(word, "upos", "") or "?"
        color = _TOKEN_COLORS.get(upos, "#333333")
        token_text = getattr(word, "text", "") or ""
        ax.text(
            x,
            0.0,
            token_text,
            ha="center",
            va="bottom",
            fontsize=font_size,
            color="#111111",
            fontproperties=font,
            zorder=3,
        )
        ax.text(
            x,
            -0.22,
            upos,
            ha="center",
            va="top",
            fontsize=pos_size,
            color=color,
            fontproperties=font,
            zorder=3,
        )
        ax.text(
            x,
            -0.52,
            str(getattr(word, "id", index + 1)),
            ha="center",
            va="top",
            fontsize=id_size,
            color="#999999",
            fontproperties=font,
            zorder=3,
        )

    for (start, end, _dep, _head), lane, rise in zip(arcs, lanes, rises):
        x0, x1 = start + 0.5, end + 0.5
        mid = (x0 + x1) / 2
        control_y = base_y + 2 * rise
        path = MplPath(
            [(x0, base_y), (mid, control_y), (x1, base_y)],
            [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3],
        )
        ax.add_patch(
            PathPatch(
                path,
                fill=False,
                edgecolor="#4C72B0",
                linewidth=1.15,
                alpha=0.95,
                capstyle="round",
                zorder=2,
            )
        )

        # 箭头落在支配词一端：head 在左端时箭头向左，在右端时向右。
        head_x = _arrow_head_x(start, end, _head)
        ax.add_patch(
            Polygon(
                _arrow_triangle(head_x, mid, control_y, base_y),
                closed=True,
                facecolor="#4C72B0",
                edgecolor="none",
                zorder=2,
            )
        )

        deprel = getattr(words[_dep], "deprel", "") or ""
        if deprel:
            ax.text(
                mid,
                base_y + rise + 0.08,
                deprel,
                ha="center",
                va="bottom",
                fontsize=max(6.0, font_size - 2.6),
                color="#4A4A4A",
                fontproperties=font,
                bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "alpha": 0.82, "edgecolor": "none"},
                zorder=4,
            )

    for index in roots:
        x = index + 0.5
        ax.plot(
            [x, x],
            [base_y, top - 0.12],
            linestyle=(0, (2, 2)),
            linewidth=1.0,
            color="#777777",
            zorder=1,
        )
        ax.text(
            x,
            top,
            "ROOT",
            ha="center",
            va="bottom",
            fontsize=max(6.5, font_size - 2.0),
            color="#555555",
            fontproperties=font,
            zorder=3,
        )

    ax.set_xlim(-0.35, count + 0.35)
    ax.set_ylim(-0.85, top + 0.75)

    if title:
        wrapped = "\n".join(textwrap.wrap(title, width=52)) or title
        ax.set_title(
            wrapped,
            loc="left",
            fontsize=max(8.0, font_size - 0.5),
            color="#222222",
            fontproperties=font,
            pad=10,
        )

    fig.tight_layout()
    fig.savefig(output_path, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def render_distribution(
    counts: Mapping[str, int],
    output_path: str | Path,
    *,
    title: str,
    xlabel: str,
    font: FontProperties | None = None,
    color_map: str = "tab20",
) -> Path:
    """把 ``标签 -> 数量`` 画成横向条形图 SVG。"""
    if not counts:
        raise ValueError("没有可绘制的统计项")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    items = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    labels = [str(label) for label, _ in items]
    values = [int(value) for _, value in items]
    longest = max(len(label) for label in labels)
    fig, ax = plt.subplots(
        figsize=(max(6.5, min(16.0, longest * 0.16 + 5.5)), max(3.0, len(labels) * 0.42 + 1.5))
    )
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    cmap = plt.get_cmap(color_map)
    bars = ax.barh(
        range(len(labels)),
        values,
        color=[cmap(index % 20) for index in range(len(labels))],
        height=0.68,
    )
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    if font is not None:
        for label in ax.get_yticklabels():
            _apply_font(label, font)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    _apply_font(ax.xaxis.label, font)
    ax.set_title(title, pad=12)
    _apply_font(ax.title, font)
    ax.grid(axis="x", linestyle=":", linewidth=0.8, alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    max_value = max(values) or 1
    ax.set_xlim(0, max_value * 1.14)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_width() + max_value * 0.012,
            bar.get_y() + bar.get_height() / 2,
            str(value),
            va="center",
            fontsize=8,
            color="#333333",
            fontproperties=font,
        )

    fig.tight_layout()
    fig.savefig(output_path, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def pos_counts(sentences: Iterable) -> Counter:
    return Counter(
        (getattr(word, "upos", "") or "?")
        for sentence in sentences
        for word in sentence.tokens
    )


def deprel_counts(sentences: Iterable) -> Counter:
    return Counter(
        (getattr(word, "deprel", "") or "?")
        for sentence in sentences
        for word in sentence.tokens
    )


def render_pos_distribution(sentences: Sequence, output_path: str | Path, *, font=None) -> Path:
    sentences = list(sentences)
    counts = pos_counts(sentences)
    token_count = sum(counts.values())
    return render_distribution(
        counts,
        output_path,
        title=f"词性分布（{len(sentences)} 句 / {token_count} 词）",
        xlabel="词数",
        font=font,
    )


def render_deprel_distribution(sentences: Sequence, output_path: str | Path, *, font=None) -> Path:
    sentences = list(sentences)
    counts = deprel_counts(sentences)
    token_count = sum(counts.values())
    return render_distribution(
        counts,
        output_path,
        title=f"依存关系分布（{len(sentences)} 句 / {token_count} 词）",
        xlabel="词数",
        font=font,
        color_map="Set2",
    )
