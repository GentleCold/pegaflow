"""Render the four plots from audited whole-trace counts."""

import argparse
import json
from pathlib import Path
from matrix import CAPS

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

INK = "#163348"
MUTED = "#435969"
ORACLE = "#975028"
TIERS = {
    "gpu": ("#355975", "GPU"),
    "ram": ("#23837D", "本机 RAM"),
    "rdma": ("#91C4C1", "对端 RDMA"),
    "miss": ("#e9eef1", "未命中"),
    "unserved": ("#d5a5a0", "超出单请求 GPU 容量"),
}
SPACE = {
    "useful": ("#2a8b70", "可恢复且后续前缀包含"),
    "kda": ("#eeb655", "不可恢复 KDA"),
    "mla": ("#df8855", "不可恢复 MLA"),
    "swa": ("#b4ce82", "不可恢复 SWA"),
    "unused": ("#a796bb", "后续前缀未包含"),
    "extra": ("#7c9db8", "跨副本重复"),
}
ARMS = "ABC"
LABEL = "A  PR #480     B  A + 每批最多 4 GiB、按需拉回 KDA / SWA     C  B + 单池留浅、保 tip、软降级（α = 0.15）"
MNAME = {"pro": "Kimi-K3.1-Pro + DSpark", "k3": "Kimi-K3"}
TNAME = {"kimi": "Kimi 含图", "agentx": "AgentX"}


def pct(n, d):
    return 100 * n / d if d else 0


def axis(ax):
    for s in ["left", "right", "top"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbcad0")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#d9e3e7", lw=0.65)
    ax.tick_params(axis="both", length=0, labelcolor=MUTED, pad=4)
    ax.set_xticks(range(3), list(ARMS), fontsize=11)
    ax.set_yticks(
        [0, 25, 50, 75, 100], [f"{t}%" for t in (0, 25, 50, 75, 100)], fontsize=9
    )
    ax.set_ylim(0, 106)
    ax.set_xlim(-0.61, 2.61)


def stack(ax, rows, colors, denominator, field_prefix=""):
    for x, row in enumerate(rows):
        bottom = 0
        for k, (c, _) in colors.items():
            value = pct(row[field_prefix + k], row[denominator])
            ax.bar(x, value, 0.72, bottom=bottom, color=c, zorder=2)
            bottom += value


def key(r):
    return (r["model"], r["trace"], r["arm"], r["capacity_gb"])


def heading(fig, title, desc):
    fig.text(0.041, 0.956, title, size=24, color=INK, weight="bold", va="top")
    fig.text(0.042, 0.904, desc, size=13, color=MUTED, va="top")


def legend(fig, colors, y, more=()):
    h = [Patch(color=color, label=label) for color, label in colors.values()] + list(
        more
    )
    fig.legend(
        handles=h,
        loc="upper left",
        bbox_to_anchor=(0.036, y),
        frameon=False,
        ncols=len(h),
        fontsize=11,
    )


def hits(index, model, dest):
    fig, axes = plt.subplots(2, 6, figsize=(18.4, 10.1), sharey=True)
    fig.subplots_adjust(
        left=0.064, right=0.989, top=0.755, bottom=0.199, hspace=0.99, wspace=0.18
    )
    sample = index[model, "kimi", "A", CAPS[0]]
    blocks = sample["gpu_blocks"]
    scope = "Kimi 15 分钟 / AgentX 全量" if sample["window"] == "quick" else "全量"
    runtime = sample["replay_vllm"]
    heading(
        fig,
        f"{MNAME[model]}　{scope}请求的前缀命中分布",
        f"vLLM {runtime}  ·  8 个 TP8 副本  ·  DCP1  ·  {blocks:,} GPU blocks / 副本  ·  开启 GPU 前缀复用与前缀感知路由  ·  容量单位为十进制 GB / 副本",
    )
    tiers = {
        k: v
        for k, v in TIERS.items()
        if k != "unserved"
        or any(r["unserved"] for r in index.values() if r["model"] == model)
    }
    legend(
        fig,
        tiers,
        0.862,
        [Line2D([], [], ls="--", lw=1.5, c=ORACLE, label="串行内容上界")],
    )
    for i, trace in enumerate(("kimi", "agentx")):
        first = index[model, trace, "A", CAPS[0]]
        for j, cap in enumerate(CAPS):
            ax = axes[i, j]
            axis(ax)
            cells = [index[model, trace, a, cap] for a in ARMS]
            stack(ax, cells, tiers, "input_tokens")
            ax.axhline(
                pct(first["content_ceiling_tokens"], first["input_tokens"]),
                color=ORACLE,
                ls="--",
                lw=1.2,
                zorder=3,
            )
            ax.set_title(f"{cap:g} GB", color=INK, pad=9, size=12)
            if j == 0:
                ax.set_ylabel(
                    f"{TNAME[trace]}\n{first['requests']:,} 条",
                    weight="bold",
                    color=INK,
                    size=12,
                )
            for x, r in enumerate(cells):
                gpu = pct(r["gpu"], r["input_tokens"])
                if gpu > 6:
                    ax.text(
                        x,
                        gpu / 2,
                        f"{gpu:.1f}",
                        ha="center",
                        va="center",
                        size=9,
                        color="white",
                    )
                ax.text(
                    x,
                    -0.21,
                    f"{r['hit_pct']:.1f}",
                    **dict(
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        weight="bold",
                        c=INK,
                        size=10,
                    ),
                )
                for yy, k, col in (
                    (-0.33, "ram", TIERS["ram"][0]),
                    (-0.44, "rdma", "#426d72"),
                ):
                    ax.text(
                        x,
                        yy,
                        f"{pct(r[k], r['input_tokens']):.1f}",
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        color=col,
                        size=9,
                    )
            if j == 0:
                for yy, word in ((-0.21, "总命中"), (-0.33, "RAM"), (-0.44, "RDMA")):
                    ax.text(
                        -0.05,
                        yy,
                        word,
                        transform=ax.transAxes,
                        ha="right",
                        size=8,
                        color=MUTED,
                    )
    fig.text(0.042, 0.056, LABEL, size=12, color=INK)
    rejected = sum(r["save_rejections"] for r in index.values() if r["model"] == model)
    fig.text(
        0.042,
        0.026,
        f"按全部输入 token 计分，含前 180 秒。每格独立冷启一次，各项以 % 表示。该布局回放共记录 {rejected:,} 次缓存池空间不足导致的保存拒绝。",
        size=10,
        color=MUTED,
    )
    save(
        fig,
        dest
        / ("01-pro-prefix-hits.png" if model == "pro" else "02-k3-prefix-hits.png"),
    )


def effective(index, dest):
    fig, axes = plt.subplots(4, 6, figsize=(18.4, 13.8), sharey=True)
    fig.subplots_adjust(
        left=0.087, right=0.989, top=0.81, bottom=0.12, hspace=0.72, wspace=0.21
    )
    fig.text(
        0.04, 0.962, "外存有效容量与驻留字节构成", size=24, color=INK, weight="bold"
    )
    fig.text(
        0.041,
        0.925,
        "8 个 TP8 副本  ·  第 6、10、14 分钟同步取 8 台缓存清单  ·  未来前缀统计至各负载最后一条请求",
        color=MUTED,
        size=13,
    )
    legend(fig, SPACE, 0.905)
    for i, (model, trace) in enumerate(
        (("pro", "kimi"), ("pro", "agentx"), ("k3", "kimi"), ("k3", "agentx"))
    ):
        for j, cap in enumerate(CAPS):
            ax = axes[i, j]
            axis(ax)
            cells = [index[model, trace, a, cap] for a in ARMS]
            stack(ax, cells, SPACE, "resident", "bytes_")
            ax.set_title(f"{cap:g} GB / 副本", color=INK, fontsize=11, pad=4)
            if j == 0:
                ax.set_ylabel(
                    ("K3.1-Pro" if model == "pro" else "K3") + " · " + TNAME[trace],
                    weight="bold",
                    color=INK,
                    size=12,
                )
                ax.text(
                    -0.05,
                    -0.26,
                    "实占 GB",
                    size=8,
                    color=MUTED,
                    transform=ax.transAxes,
                    ha="right",
                )
            for x, r in enumerate(cells):
                val = pct(r["bytes_useful"], r["resident"])
                ax.text(
                    x,
                    max(val / 2, 3),
                    f"{val:.1f}",
                    ha="center",
                    va="center",
                    size=9,
                    color="white" if val > 7 else INK,
                )
                ax.text(
                    x,
                    -0.26,
                    f"{r['resident'] / 24e9:,.0f}",
                    ha="center",
                    transform=ax.get_xaxis_transform(),
                    size=8,
                    color=MUTED,
                )
    fig.text(0.041, 0.059, LABEL, size=12, color=INK)
    fig.text(
        0.041,
        0.033,
        "按三个快照的实际字节加总。实占是平均每副本驻留 GB。每种对象的额外副本先单列；绿色标数为有效驻留占比（%）。",
        size=10,
        color=MUTED,
    )
    save(fig, dest / "03-effective-residency.png")


def hour(dest, alignment):
    fig, ax = plt.subplots(figsize=(12.6, 7.3))
    fig.subplots_adjust(left=0.091, right=0.971, top=0.735, bottom=0.30)
    heading(
        fig,
        "双机 TP8　一小时会话负载的外存命中率",
        "Kimi-K3.1-Pro + DSpark  ·  vLLM 0.35.0  ·  一副本，两台各四卡  ·  DCP1  ·  GPU 跨请求前缀读取关闭",
    )
    colors = ["#355975", "#23837d", "#8bbfba"]
    handles = [
        Patch(color=c, label=label)
        for c, label in zip(colors, ("A  PR #480", "B  公共改动", "C  加淘汰策略"))
    ]
    handles += [
        Line2D([], [], c=ORACLE, ls="--", label=f"理论上界 {alignment['ceiling']:.2f}%")
    ]
    fig.legend(
        handles=handles,
        bbox_to_anchor=(0.036, 0.854),
        loc="upper left",
        ncols=5,
        frameon=False,
        fontsize=10,
    )
    axis(ax)
    ax.set_ylim(0, 104)
    levels = sorted(alignment["cells"], key=float)
    ax.set_xlim(-0.55, len(levels) - 0.45)
    ax.set_ylabel("外存恢复 token / 全部输入 token", color=INK)
    ax.set_xticks(range(len(levels)), [f"{c} GB / Pod" for c in levels], size=12)
    ax.axhline(alignment["ceiling"], color=ORACLE, ls="--", lw=1.2, zorder=2)
    for i, cap in enumerate(levels):
        for j, (arm, col) in enumerate(zip(ARMS, colors)):
            runs = alignment["cells"][str(cap)][arm]
            x = i - 0.21 + j * 0.21
            y = runs["mean_pct"]
            low, high = runs["range_pct"]
            ax.bar(x, y, 0.16, color=col, zorder=3)
            ax.errorbar(
                x,
                y,
                yerr=[[max(0, y - low)], [max(0, high - y)]],
                fmt="none",
                lw=1.25,
                capsize=4,
                ecolor=INK,
                zorder=4,
            )
            ax.text(
                x,
                min(low, y - 2) - 3,
                f"{y:.2f}",
                ha="center",
                va="center",
                size=9.5,
                weight="bold",
                color=INK if arm == "C" else "white",
            )
    fig.text(
        0.043,
        0.154,
        f"每档五次独立冷启，条形为均值，误差线为最小至最大值。{alignment['requests']:,} 条、{alignment['sessions']} 个会话，共 {alignment['input_tokens']:,} 个输入 token。",
        fontsize=10.5,
        color=INK,
    )
    fig.text(
        0.043,
        0.109,
        "按归档发送时间到达，同会话等待上一轮完成。",
        fontsize=10.5,
        color=MUTED,
    )
    fig.text(
        0.043,
        0.064,
        "原生 AsyncScheduler，双端各两个 NUMA 池、共八个保存 rank。计算与复制使用耗时模型；按会话等到上轮完成。",
        fontsize=10.5,
        color=MUTED,
    )
    save(fig, dest / "04-hour-external-hits.png")


def save(fig, path):
    fig.savefig(path, dpi=205, facecolor="white", metadata={"Title": path.stem})
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("scored", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    fonts = {f.name for f in fontManager.ttflist}
    plt.rcParams["font.family"] = next(
        f for f in ("Hiragino Sans GB", "PingFang SC", "Noto Sans CJK SC") if f in fonts
    )
    scored = json.loads(args.scored.read_text())
    index = {key(r): r for r in scored}
    args.dest.mkdir(exist_ok=True, parents=True)
    assert len(index) == len(scored) == 72
    for model in ("pro", "k3"):
        hits(index, model, args.dest)
    effective(index, args.dest)
    hour(args.dest, json.loads((args.scored.parent / "hour.json").read_text()))


if __name__ == "__main__":
    main()
