"""Render hit-rate plots from matrix cells and, optionally, HTTP runs of the same view.

    python cluster/figures.py DEST MATRIX_OUTPUT... [--real RUNS]

RUNS holds one directory per HTTP run named ARM-GB with the result.json
written by http_score.py.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

INK = "#163348"
MUTED = "#435969"
ORACLE = "#975028"
TIERS = (
    ("local_tokens", "#355975", "GPU"),
    ("ram_tokens", "#23837D", "本机 RAM"),
    ("rdma_tokens", "#91C4C1", "对端 RDMA"),
)
MISS = "#e9eef1"
ARMS = ("A", "T", "TB", "TBM", "B", "C")
LABEL = (
    "A  PR #480     T  A + 拉取后续接本机尾巴     TB  T + 按字节回收（每轮 4 GiB）     "
    "TBM  TB + 只拉一个恢复点的 KDA / SWA\n"
    "B  PR #481：TBM + FULL 拉取期间先查恢复点     C  PR #482：B + 单池 stride 淘汰（α = 0.15）"
)
MNAME = {"pro": "Kimi-K3.1-Pro", "k3": "Kimi-K3"}
TNAME = {"kimi": "Kimi 含图", "agentx": "AgentX"}
DNAME = {
    "8p": "8 个 TP8 副本，每副本 1 个缓存服务，开启 GPU 前缀复用与前缀感知路由",
    "tp8": "1 个跨机 TP8 副本，每 Pod 1 个缓存服务、每个 socket 存一份，关闭 GPU 前缀读取",
}
UNIT = {"8p": "GB / 副本", "tp8": "GB / Pod"}


def load(roots):
    """Read the cells of every root. A cell found in several roots is averaged."""
    runs = defaultdict(list)
    for root in roots:
        for path in root.glob("*/*/*/*/*/result.json"):
            try:
                cell = json.loads(path.read_text())
            except ValueError:
                continue  # A running cell has an empty result.
            deployment, model, trace, arm, name = path.relative_to(root).parts[:5]
            cap = int(name.split("-")[1].removesuffix("GB"))
            runs[deployment, model, trace, arm, cap].append(cell)
    cells = {}
    for key, group in runs.items():
        cell = dict(group[0], runs=len(group))
        for field, value in group[0].items():
            if type(value) in (int, float):
                cell[field] = sum(run[field] for run in group) / len(group)
        # Outcome shares are taken over the queries of all runs.
        members = Counter()
        for run in group:
            members.update(run.get("member_outcomes") or {})
        cell["member_outcomes"] = dict(members)
        cells[key] = cell
    return cells


def axis(ax):
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbcad0")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#d9e3e7", lw=0.65)
    ax.tick_params(axis="both", length=0, labelcolor=MUTED, pad=4)
    ax.set_xticks(range(len(ARMS)), ARMS, fontsize=11)
    ax.set_yticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)], fontsize=9)
    ax.set_ylim(0, 104)
    ax.set_xlim(-0.61, len(ARMS) - 0.39)


def heading(fig, title, desc, handles):
    height = fig.get_figheight()
    fig.text(
        0.04, 1 - 0.35 / height, title, size=22, color=INK, weight="bold", va="top"
    )
    fig.text(0.041, 1 - 0.95 / height, desc, size=12, color=MUTED, va="top")
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.034, 1 - 1.25 / height),
        frameon=False,
        ncols=len(handles),
        fontsize=11,
    )


def notes(ax, x, rows, first):
    """Write one column of numbers under a bar, with row names on the first panel."""
    for k, (name, text, style) in enumerate(rows):
        y = -0.2 - 0.115 * k
        ax.text(x, y, text, transform=ax.get_xaxis_transform(), ha="center", **style)
        if first and x == 0:
            ax.text(
                -0.07, y, name, transform=ax.transAxes, ha="right", size=8, color=MUTED
            )


def hits(cells, deployment, model, dest):
    traces = [t for t in TNAME if any(k[:3] == (deployment, model, t) for k in cells)]
    caps = sorted({k[4] for k in cells if k[:2] == (deployment, model)})
    if not traces:
        return
    fig, axes = plt.subplots(
        len(traces),
        len(caps),
        figsize=(4.6 * len(caps) + 2.4, 5.1 * len(traces) + 7.25),
        sharey=True,
        squeeze=False,
    )
    height = fig.get_figheight()
    fig.subplots_adjust(
        left=0.1, right=0.985, top=1 - 2.35 / height, bottom=5.95 / height, hspace=1.2
    )
    sample = next(v for k, v in cells.items() if k[:2] == (deployment, model))
    heading(
        fig,
        f"{MNAME[model]}　固定清单回放的前缀命中",
        f"{DNAME[deployment]}  ·  每副本 {sample['concurrency'] / sample['p']:.0f} 个并发  ·  "
        f"发完整份清单  ·  容量为十进制 {UNIT[deployment]}",
        [Patch(color=c, label=name) for _, c, name in TIERS]
        + [
            Patch(color=MISS, label="未命中"),
            Line2D([], [], lw=1.8, c=ORACLE, label="串行构造可达"),
            Line2D([], [], ls="--", lw=1.5, c=ORACLE, label="串行内容上限"),
        ],
    )
    for i, trace in enumerate(traces):
        for j, cap in enumerate(caps):
            ax = axes[i, j]
            axis(ax)
            ax.set_title(f"{cap:g} GB", color=INK, pad=9, size=12)
            if j == 0:
                row = [
                    v for k, v in cells.items() if k[:3] == (deployment, model, trace)
                ]
                runs = min(v["runs"] for v in row)
                ax.set_ylabel(
                    f"{TNAME[trace]}\n清单 {row[0]['view_requests']:,.0f} 条"
                    + (f"，{runs} 次均值" if runs > 1 else ""),
                    weight="bold",
                    color=INK,
                    size=12,
                )
            for x, arm in enumerate(ARMS):
                cell = cells.get((deployment, model, trace, arm, cap))
                if cell is None:
                    continue
                ax.bar(x, 100, 0.72, color=MISS, zorder=1)
                share = {f: 100 * cell[f] / cell["prompt_tok"] for f, _, _ in TIERS}
                bottom = 0
                for field, color, _ in TIERS:
                    ax.bar(x, share[field], 0.72, bottom=bottom, color=color, zorder=2)
                    if field == "local_tokens" and share[field] > 6:
                        ax.text(
                            x,
                            share[field] / 2,
                            f"{share[field]:.1f}",
                            ha="center",
                            va="center",
                            size=9,
                            color="white",
                        )
                    bottom += share[field]
                # The references follow each arm's own arrival order and routing.
                ceiling = 100 * cell["ceiling_tokens"] / cell["prompt_tok"]
                reachable = 100 * cell["reachable_tokens"] / cell["prompt_tok"]
                for level, style in ((reachable, "-"), (ceiling, "--")):
                    ax.plot(
                        [x - 0.42, x + 0.42],
                        [level] * 2,
                        color=ORACLE,
                        ls=style,
                        lw=1.3,
                        zorder=3,
                    )
                notes(
                    ax,
                    x,
                    (
                        (
                            "总命中",
                            f"{cell['total_pct']:.1f}",
                            dict(weight="bold", color=INK, size=10),
                        ),
                        (
                            "RAM",
                            f"{share['ram_tokens']:.1f}",
                            dict(color=TIERS[1][1], size=9),
                        ),
                        (
                            "RDMA",
                            f"{share['rdma_tokens']:.1f}",
                            dict(color="#426d72", size=9),
                        ),
                        (
                            "串行可达",
                            f"{reachable:.1f}",
                            dict(color=ORACLE, size=9),
                        ),
                        (
                            "内容上限",
                            f"{ceiling:.1f}",
                            dict(color=ORACLE, size=9),
                        ),
                        (
                            "GPU 忙 %",
                            f"{cell['gpu_busy_pct']:.0f}",
                            dict(color=MUTED, size=9),
                        ),
                        (
                            "调度步数",
                            f"{cell['ticks']:,.0f}",
                            dict(color=MUTED, size=8),
                        ),
                        (
                            "完成请求",
                            f"{cell['requests']:,.0f}",
                            dict(color=MUTED, size=8),
                        ),
                    ),
                    j == 0,
                )
    fig.text(0.041, 0.95 / height, LABEL, size=11.5, color=INK, va="bottom")
    fig.text(
        0.041,
        0.3 / height,
        "同一份请求清单按全局顺序排队：并发有空位就发最靠前且前序轮次已返回的那条，不等思考时间，发完为止；模拟每个调度步记一拍。"
        "按整份清单的全部输入 token 计分，每格独立冷启，各项以 % 表示。\n"
        "串行内容上限：清单按到达顺序逐条执行、缓存不限容量时可恢复的最深前缀。"
        "串行构造可达：同样串行并预知未来，只用同等主存容量跨请求留存，受压时丢弃下次读取最晚的对象（Belady 式）构造出的可行调度。",
        size=10,
        color=MUTED,
    )
    fig.savefig(dest / f"hits-{deployment}-{model}.png", dpi=190, facecolor="white")
    plt.close(fig)


def missing(cell):
    """Percent of cross-node member queries that found no usable copy."""
    members = cell.get("member_outcomes") or {}
    total = sum(members.values())
    if not total:
        return "—"
    return f"{100 * (members.get('both_miss', 0) + members.get('one_miss', 0)) / total:.2f}"


def real(cells, runs, dest):
    measured = {}
    for path in runs.glob("*/result.json"):
        arm, cap = path.parent.name.split("-")
        measured[arm, int(cap)] = json.loads(path.read_text())
    caps = sorted({cap for _, cap in measured})
    if not caps:
        return
    # The heading and the footnote need the width of two panels.
    width = 5.6 * max(len(caps), 2) + 4
    fig, axes = plt.subplots(
        1, len(caps), figsize=(width, 9.6), sharey=True, squeeze=False
    )
    fig.subplots_adjust(
        left=1.9 / width, right=0.98, top=1 - 2.35 / 9.6, bottom=4.1 / 9.6, wspace=0.12
    )
    sample = next(iter(measured.values()))
    tick = next(c["tick_seconds"] for k, c in cells.items() if k[0] == "tp8")
    heading(
        fig,
        "Kimi-K3.1-Pro 跨机 TP8　同一份负载的模拟与真机",
        "两个 4 卡 Pod 组成 1 个 TP8 副本  ·  Kimi 含图负载  ·  外部缓存命中，GPU 前缀读取关闭  ·  容量为十进制 GB / Pod",
        [
            Patch(color=TIERS[1][1], label="模拟"),
            Line2D([], [], ls="", marker="D", ms=8, color=ORACLE, label="真机"),
        ],
    )
    for j, cap in enumerate(caps):
        ax = axes[0, j]
        axis(ax)
        ax.set_title(f"{cap:g} GB", color=INK, pad=9, size=12)
        if j == 0:
            ax.set_ylabel("外部缓存命中", weight="bold", color=INK, size=12)
        for x, arm in enumerate(ARMS):
            sim = cells.get(("tp8", "pro", "kimi", arm, cap))
            run = measured.get((arm, cap))
            if sim:
                ax.bar(x, sim["ext_pct"], 0.72, color=TIERS[1][1], zorder=2)
            if run:
                ax.plot(x, run["ext_pct"], "D", ms=8, color=ORACLE, zorder=4)
            cell = lambda field, fmt: " / ".join(  # noqa: E731
                format(r[field], fmt) if r and field in r else "—" for r in (sim, run)
            )
            notes(
                ax,
                x,
                (
                    (
                        "命中 %",
                        cell("ext_pct", ".1f"),
                        dict(weight="bold", color=INK, size=10),
                    ),
                    (
                        "GPU 忙 %",
                        cell("gpu_busy_pct", ".0f"),
                        dict(color=MUTED, size=9),
                    ),
                    ("耗时 s", cell("span_seconds", ",.0f"), dict(color=MUTED, size=9)),
                    ("TTFT 中位 s", cell("ttft_p50", ".1f"), dict(color=MUTED, size=9)),
                    ("完成请求", cell("requests", ",.0f"), dict(color=MUTED, size=8)),
                    (
                        "跨机缺成员 %",
                        " / ".join(missing(r) if r else "—" for r in (sim, run)),
                        dict(color=MUTED, size=9),
                    ),
                ),
                j == 0,
            )
    fig.text(0.041, 0.75 / 9.6, LABEL, size=11.5, color=INK)
    fig.text(
        0.041,
        0.38 / 9.6,
        f"每格数字为 模拟 / 真机。两者用同一份 {sample['requests']:,.0f} 条的清单和同一套准入规则（32 并发），模拟的耗时按每个调度步 {tick:g} 秒折算。"
        "跨机缺成员 = 两个 Pod 的检查点成员查询中 one_miss + both_miss 的占比（PR #481 起才有该查询）。",
        size=10,
        color=MUTED,
    )
    fig.savefig(dest / "real-vs-sim-tp8-pro.png", dpi=190, facecolor="white")
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest", type=Path)
    cli.add_argument("roots", type=Path, nargs="*", help="matrix.py output directories")
    cli.add_argument("--real", type=Path, help="directory of scored HTTP runs")
    a = cli.parse_args()
    fonts = {f.name for f in fontManager.ttflist}
    plt.rcParams["font.family"] = next(
        f for f in ("Hiragino Sans GB", "PingFang SC", "Noto Sans CJK SC") if f in fonts
    )
    a.dest.mkdir(parents=True, exist_ok=True)
    cells = load(a.roots)
    for deployment, model in sorted({k[:2] for k in cells}):
        hits(cells, deployment, model, a.dest)
    if a.real:
        real(cells, a.real, a.dest)


if __name__ == "__main__":
    main()
