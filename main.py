"""校园流浪猫种群动力学与 TNR 策略优化 —— 一键运行入口（main.py）。

用法：
    python main.py
    python main.py --params params.csv --outdir outputs --seed 42

严格遵循《模型规格 v1》第 9 节开发规则：
    1. 所有参数仅从 params.csv 读取，绝不编造默认文献数值。
    2. 若 params.csv 中存在缺失基线值（MISSING），发出报警并输出待填清单后安全退出。
    3. 所有图表均配置中文字体并输出到 outputs/ 目录。
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

from model import (
    ParamTable,
    SimulationResult,
    critical_sterilization_rate,
    load_params,
    max_eigenvalue,
    numerical_critical_s,
    simulate,
    simulate_baseline,
    transition_matrix,
)
from optimize import (
    evaluate_strategies,
    pareto_frontier,
    solve_fixed_budget,
    solve_target_population,
)
from sensitivity import monte_carlo_analysis, tornado_analysis


REQUIRED_CORE_SYMBOLS = (
    "F",
    "g0",
    "p_A",
    "p_S",
    "Kc",
    "I",
    "N0",
    "c_T",
    "c_a",
    "c_f",
    "T",
    "MC",
)


def configure_chinese_font() -> str:
    """自动检测并配置跨平台中文字体（macOS / Windows / Linux），解决中文与负号显示问题。"""
    candidates = [
        "PingFang SC",
        "PingFang HK",
        "Heiti TC",
        "Hiragino Sans GB",
        "STHeiti",
        "Songti SC",
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Arial Unicode MS",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = [name for name in candidates if name in available]
    plt.rcParams["font.sans-serif"] = chosen + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return chosen[0] if chosen else "DejaVu Sans"


def _plot_fig1_baseline_growth(
    F: float,
    g0: float,
    p_A: float,
    p_S: float,
    Kc: float,
    I: float,
    n0_tiers: list[float],
    T: int,
    out_path: Path,
) -> dict[float, dict[str, SimulationResult]]:
    """图 1：不干预时校园猫种群增长轨迹（三档 N0，对比无密度制约与含密度制约）。"""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=200)
    colors = ["#2b5c8f", "#d95f02", "#1b9e77"]
    results: dict[float, dict[str, Any]] = {}

    for idx, n0 in enumerate(n0_tiers):
        c = colors[idx % len(colors)]
        sim_exp = simulate_baseline(
            F=F, g0=g0, p_A=p_A, p_S=p_S, N0=n0, T=T, I=I, Kc=None
        )
        sim_dd = simulate_baseline(
            F=F, g0=g0, p_A=p_A, p_S=p_S, N0=n0, T=T, I=I, Kc=Kc
        )
        results[n0] = {"unconstrained": sim_exp, "density_dependent": sim_dd}

        axes[0].plot(
            sim_exp.years,
            sim_exp.N,
            marker="o",
            markersize=4,
            linewidth=2.0,
            color=c,
            label=f"初始 N0={n0:g}（第5年:{sim_exp.N_year5:.1f}, 第10年:{sim_exp.N_year10:.1f}）",
        )
        axes[1].plot(
            sim_dd.years,
            sim_dd.N,
            marker="s",
            markersize=4,
            linewidth=2.0,
            color=c,
            label=f"初始 N0={n0:g}（第5年:{sim_dd.N_year5:.1f}, 第10年:{sim_dd.N_year10:.1f}）",
        )

    for ax, subtitle in zip(
        axes,
        ["(a) 无密度制约（指数增长）", f"(b) 含密度制约（Kc={Kc:g}）"],
    ):
        if T >= 5:
            ax.axvline(5, color="gray", linestyle=":", alpha=0.6)
        if T >= 10:
            ax.axvline(10, color="gray", linestyle="--", alpha=0.6)
        ax.set_title(subtitle, fontsize=12, fontweight="bold")
        ax.set_xlabel("时间 t（年）")
        ax.set_ylabel("雌猫总数 N(t)（只）")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=9)

    fig.suptitle("研究问题 1：不干预情况下校园雌猫种群增长趋势", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return results


def _plot_fig2_critical_s_and_immigration(
    F: float,
    g0: float,
    p_A: float,
    p_S: float,
    Kc: float,
    N0: float,
    T: int,
    imm_tiers: list[tuple[str, float]],
    out_path: Path,
) -> dict[str, float | None]:
    """图 2：解析临界绝育比例特征值验证及三档迁入对数值临界比例的影响。"""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=200)

    s_dense = np.linspace(0.0, 1.0, 201)
    eig_curve = np.array(
        [max_eigenvalue(transition_matrix(F=F, g=g0, p_A=p_A, s=float(sv))) for sv in s_dense]
    )
    crit = critical_sterilization_rate(F=F, g0=g0, p_A=p_A)
    s_star = crit["s_star"]

    axes[0].plot(s_dense, eig_curve, color="#2b5c8f", linewidth=2.2, label="最大特征值 λ_max(M(s))")
    axes[0].axhline(1.0, color="#c0392b", linestyle="--", linewidth=1.5, label="稳定阈值 λ = 1")
    axes[0].axvline(s_star, color="#1b9e77", linestyle="-.", linewidth=1.8, label=f"解析临界比例 s* = {s_star:.3f}")
    axes[0].scatter([s_star], [crit["lambda_max"]], color="#c0392b", zorder=5, s=45)
    axes[0].set_title("(a) 无迁入无密度制约：转移矩阵最大特征值", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("年绝育比例 s")
    axes[0].set_ylabel("最大特征值 λ_max")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=9)

    colors = ["#1b9e77", "#d95f02", "#7570b3"]
    imm_s_num: dict[str, float | None] = {}
    for idx, (tier_name, i_val) in enumerate(imm_tiers):
        c = colors[idx % len(colors)]
        n_end_curve = np.array(
            [
                simulate(
                    F=F, g0=g0, p_A=p_A, p_S=p_S, N0=N0, T=T, s=float(sv), I=i_val, Kc=Kc
                ).N[-1]
                for sv in s_dense
            ]
        )
        s_num = numerical_critical_s(
            F=F, g0=g0, p_A=p_A, p_S=p_S, N0=N0, T=T, I=i_val, Kc=Kc
        )
        imm_s_num[tier_name] = s_num
        s_txt = f"s*_num={s_num:.3f}" if s_num is not None else "仅靠绝育无法压回N0"
        axes[1].plot(
            s_dense,
            n_end_curve,
            color=c,
            linewidth=2.0,
            label=f"{tier_name} (I={i_val:g}，{s_txt})",
        )
        if s_num is not None:
            axes[1].axvline(s_num, color=c, linestyle=":", alpha=0.75)

    axes[1].axhline(N0, color="#333333", linestyle="--", linewidth=1.4, label=f"初始总数 N0 = {N0:g}")
    axes[1].set_title(f"(b) 含密度制约与迁入：第 {T} 年总猫数随 s 变化", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("年绝育比例 s")
    axes[1].set_ylabel(f"第 {T} 年总猫数 N({T})（只）")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=9)

    fig.suptitle("研究问题 2：临界绝育比例 s* 与迁入效应分析", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return imm_s_num


def _plot_fig3_heatmaps(opt_res: dict[str, Any], T: int, out_path: Path) -> None:
    """图 3：策略 B (s, a) 与策略 C (s, φ) 的第 T 年猫数与累计总成本热力图。"""
    grid = opt_res["grid"]
    extent = [float(grid[0]), float(grid[-1]), float(grid[0]), float(grid[-1])]

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 10.0), dpi=200)

    panels = [
        (axes[0, 0], opt_res["B"]["N_T"], "viridis_r", f"策略 B (TNR+领养)：第 {T} 年总猫数", "领养比例 a", "猫数（只）"),
        (axes[0, 1], opt_res["B"]["total_cost"], "YlOrRd", f"策略 B (TNR+领养)：{T} 年累计总成本", "领养比例 a", "相对成本"),
        (axes[1, 0], opt_res["C"]["N_T"], "viridis_r", f"策略 C (TNR+限喂)：第 {T} 年总猫数", "限制投喂强度 φ", "猫数（只）"),
        (axes[1, 1], opt_res["C"]["total_cost"], "YlOrRd", f"策略 C (TNR+限喂)：{T} 年累计总成本", "限制投喂强度 φ", "相对成本"),
    ]

    for ax, mat, cmap, title, ylabel, cbar_label in panels:
        im = ax.imshow(
            mat,
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap=cmap,
        )
        cs = ax.contour(
            grid,
            grid,
            mat,
            levels=6,
            colors="white",
            linewidths=0.8,
            alpha=0.75,
        )
        ax.clabel(cs, inline=True, fontsize=8, fmt="%.1f")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("年绝育比例 s")
        ax.set_ylabel(ylabel)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(cbar_label)

    fig.suptitle("第 6 节网格搜索：决策组合对种群规模与总成本的影响", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig4_pareto(
    opt_res: dict[str, Any],
    T: int,
    best_budget_sol: dict[str, Any] | None,
    best_target_sol: dict[str, Any] | None,
    budget_val: float,
    target_val: float,
    out_path: Path,
) -> None:
    """图 4：三套策略的成本—效果散点及帕累托前沿对比图。"""
    fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=200)
    styles = {
        "A": ("#2b5c8f", "o", "策略A：仅TNR (a=0, φ=0)"),
        "B": ("#1b9e77", "^", "策略B：TNR+领养 (φ=0)"),
        "C": ("#d95f02", "s", "策略C：TNR+限制投喂 (a=0)"),
    }

    for key in ("B", "C", "A"):
        color, marker, label = styles[key]
        recs = opt_res["by_strategy"][key]
        costs = [r["total_cost"] for r in recs]
        pops = [r["N_T"] for r in recs]
        ax.scatter(costs, pops, color=color, marker=marker, alpha=0.25, s=22)

        front = pareto_frontier(recs)
        ax.plot(
            [r["total_cost"] for r in front],
            [r["N_T"] for r in front],
            color=color,
            marker=marker,
            markersize=5,
            linewidth=2.2,
            label=f"{label} 前沿",
        )

    global_front = pareto_frontier(opt_res["candidates"])
    ax.plot(
        [r["total_cost"] for r in global_front],
        [r["N_T"] for r in global_front],
        color="#111111",
        linestyle="--",
        linewidth=1.5,
        label="三策略综合最优前沿",
    )

    if best_budget_sol is not None:
        ax.scatter(
            [best_budget_sol["total_cost"]],
            [best_budget_sol["N_T"]],
            color="#e7298a",
            marker="*",
            s=180,
            zorder=6,
            label=(
                f"预算≤{budget_val:.1f}最优: {best_budget_sol['strategy']} "
                f"(s={best_budget_sol['s']:.2f}, a={best_budget_sol['a']:.2f}, φ={best_budget_sol['phi']:.2f})"
            ),
        )
    if best_target_sol is not None:
        ax.scatter(
            [best_target_sol["total_cost"]],
            [best_target_sol["N_T"]],
            color="#66a61e",
            marker="D",
            s=90,
            zorder=6,
            label=(
                f"目标N({T})≤{target_val:.1f}最省: {best_target_sol['strategy']} "
                f"(成本={best_target_sol['total_cost']:.1f})"
            ),
        )

    ax.set_title(f"研究问题 3：三套干预策略的成本与第 {T} 年猫数帕累托前沿", fontsize=13, fontweight="bold")
    ax.set_xlabel(f"{T} 年累计总成本（相对单位，绝育1只=1）")
    ax.set_ylabel(f"第 {T} 年雌猫总数 N({T})（只）")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig5_tornado(torn_res: dict[str, Any], T: int, out_path: Path) -> None:
    """图 5：关键参数 ±20% 单因素灵敏度龙卷风图。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=200)

    panels = [
        (
            axes[0],
            torn_res["s_numerical_bars"],
            torn_res["base_s_numerical"],
            f"(a) 对数值临界绝育比例 s*_num 的影响（基线={torn_res['base_s_numerical']:.3f}）",
            "数值临界绝育比例 s*_num",
        ),
        (
            axes[1],
            torn_res["N_T_bars"],
            torn_res["base_N_T"],
            f"(b) 对第 {T} 年总猫数的影响（s={torn_res['s_policy']:.2f}，基线={torn_res['base_N_T']:.1f}）",
            f"第 {T} 年总猫数 N({T})（只）",
        ),
    ]

    for ax, bars, base_val, title, xlabel in panels:
        y_pos = np.arange(len(bars))
        labels = [b["label"] for b in bars]
        low_deltas = [b["out_at_low"] - base_val for b in bars]
        high_deltas = [b["out_at_high"] - base_val for b in bars]

        ax.barh(
            y_pos,
            low_deltas,
            left=base_val,
            height=0.55,
            color="#377eb8",
            alpha=0.85,
            label="参数下调 -20%",
        )
        ax.barh(
            y_pos,
            high_deltas,
            left=base_val,
            height=0.55,
            color="#e41a1c",
            alpha=0.85,
            label="参数上调 +20%",
        )
        ax.axvline(base_val, color="#222222", linestyle="--", linewidth=1.3)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.grid(True, axis="x", alpha=0.25)
        ax.legend(fontsize=9, loc="lower right")

    fig.suptitle("第 7 节灵敏度分析：单参数上下浮动 ±20% 龙卷风图", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig6_monte_carlo(
    mc_no_tnr: dict[str, Any],
    mc_crit_tnr: dict[str, Any],
    s_crit: float,
    T: int,
    out_path: Path,
) -> None:
    """图 6：蒙特卡洛抽样种群轨迹 90% 置信带与临界绝育比例分布图。"""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=200)
    years = np.arange(T + 1)

    axes[0].plot(
        years, mc_no_tnr["N_median_traj"], color="#d95f02", linewidth=2.2, label="不干预 (s=0) 中位数"
    )
    axes[0].fill_between(
        years,
        mc_no_tnr["N_p5_traj"],
        mc_no_tnr["N_p95_traj"],
        color="#d95f02",
        alpha=0.20,
        label="不干预 90% 区间 [P5, P95]",
    )

    axes[0].plot(
        years,
        mc_crit_tnr["N_median_traj"],
        color="#1b9e77",
        linewidth=2.2,
        label=f"基线临界 TNR (s={s_crit:.2f}) 中位数",
    )
    axes[0].fill_between(
        years,
        mc_crit_tnr["N_p5_traj"],
        mc_crit_tnr["N_p95_traj"],
        color="#1b9e77",
        alpha=0.22,
        label="基线临界 TNR 90% 区间 [P5, P95]",
    )
    axes[0].set_title(f"(a) 蒙特卡洛（{mc_no_tnr['n_samples']} 次）种群规模 90% 区间", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("时间 t（年）")
    axes[0].set_ylabel("雌猫总数 N(t)（只）")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=9)

    s_samples = mc_no_tnr["s_star_samples"]
    p5, p95 = mc_no_tnr["s_star_ci90"]
    med = mc_no_tnr["s_star_median"]
    axes[1].hist(s_samples, bins=30, color="#2b5c8f", alpha=0.75, edgecolor="white")
    axes[1].axvline(med, color="#111111", linewidth=2.0, label=f"中位数 = {med:.3f}")
    axes[1].axvline(p5, color="#c0392b", linestyle="--", linewidth=1.6, label=f"P5 = {p5:.3f}")
    axes[1].axvline(p95, color="#c0392b", linestyle="--", linewidth=1.6, label=f"P95 = {p95:.3f}")
    axes[1].set_title("(b) 解析临界绝育比例 s* 抽样分布与 90% 区间", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("解析临界绝育比例 s*")
    axes[1].set_ylabel("频数")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=9)

    fig.suptitle("第 7 节蒙特卡洛不确定性分析（均匀抽样）", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _extract_mc_ranges(table: ParamTable) -> dict[str, tuple[float, float]]:
    """从参数表读取蒙特卡洛区间；若某参数未填低/高值则报警并退化为固定基线值。"""
    mc_syms = ("F", "g0", "p_A", "p_S", "Kc", "I", "N0")
    table.check_ranges(mc_syms)
    ranges: dict[str, tuple[float, float]] = {}
    for sym in mc_syms:
        entry = table.entries[sym]
        base = float(entry.baseline)  # type: ignore[arg-type]
        lo = entry.low if entry.low is not None else base
        hi = entry.high if entry.high is not None else base
        if lo > hi:
            lo, hi = hi, lo
        ranges[sym] = (float(lo), float(hi))
    return ranges


def run_pipeline(
    params_path: str | Path = "params.csv",
    output_dir: str | Path = "outputs",
    seed: int = 42,
    budget: float | None = None,
    target_N: float | None = None,
    grid_step: float = 0.05,
) -> dict[str, Any]:
    """执行完整建模分析流水线并输出全部结果与图表到 output_dir。"""
    font_used = configure_chinese_font()
    table = load_params(params_path)

    ok, missing_core = table.has_baselines(REQUIRED_CORE_SYMBOLS)
    if not ok:
        print("=" * 68)
        print("[警告] params.csv 存在尚未填写的基线参数（占位符 MISSING）！")
        print("缺失参数列表:", ", ".join(missing_core))
        print("遵照《模型规格 v1》第 9 节开发规则，程序绝不编造数值，已跳过数值求解与绘图。")
        print("请组员核对文献并在 params.csv 中填齐上述参数后重新运行 `python main.py`。")
        print("=" * 68)
        return {
            "status": "incomplete_params",
            "missing_baselines": table.missing_baselines,
            "missing_core": missing_core,
            "font": font_used,
        }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    F = table.get_baseline("F")
    g0 = table.get_baseline("g0")
    p_A = table.get_baseline("p_A")
    p_S = table.get_baseline("p_S")
    Kc = table.get_baseline("Kc")
    I_base = table.get_baseline("I")
    N0_base = table.get_baseline("N0")
    c_T = table.get_baseline("c_T")
    c_a = table.get_baseline("c_a")
    c_f = table.get_baseline("c_f")
    T = int(round(table.get_baseline("T")))
    mc_count = int(round(table.get_baseline("MC")))

    # N0 三档情景（低、基线、高）
    n0_entry = table.entries["N0"]
    n0_tiers = sorted(
        {
            float(v)
            for v in (n0_entry.low, n0_entry.baseline, n0_entry.high)
            if v is not None
        }
    )

    # 迁入 I 三档情景（0、低档、高档）
    i_entry = table.entries["I"]
    imm_tiers: list[tuple[str, float]] = [("无迁入基线", float(I_base))]
    if i_entry.low is not None and i_entry.low != I_base:
        imm_tiers.append(("低档迁入", float(i_entry.low)))
    if i_entry.high is not None and i_entry.high != I_base:
        imm_tiers.append(("高档迁入", float(i_entry.high)))

    # 1. 问题 1：无干预增长曲线
    q1_res = _plot_fig1_baseline_growth(
        F=F,
        g0=g0,
        p_A=p_A,
        p_S=p_S,
        Kc=Kc,
        I=I_base,
        n0_tiers=n0_tiers,
        T=T,
        out_path=out_dir / "fig1_baseline_growth.png",
    )

    # 2. 问题 2：临界绝育比例与迁入效应
    crit_info = critical_sterilization_rate(F=F, g0=g0, p_A=p_A)
    imm_s_num = _plot_fig2_critical_s_and_immigration(
        F=F,
        g0=g0,
        p_A=p_A,
        p_S=p_S,
        Kc=Kc,
        N0=N0_base,
        T=T,
        imm_tiers=imm_tiers,
        out_path=out_dir / "fig2_critical_s_and_immigration.png",
    )

    # 3. 问题 3 & 第 6 节：三策略网格搜索、热力图与帕累托前沿
    opt_res = evaluate_strategies(
        F=F,
        g0=g0,
        p_A=p_A,
        p_S=p_S,
        N0=N0_base,
        T=T,
        I=I_base,
        Kc=Kc,
        c_T=c_T,
        c_a=c_a,
        c_f=c_f,
        step=grid_step,
    )
    _plot_fig3_heatmaps(
        opt_res=opt_res, T=T, out_path=out_dir / "fig3_heatmaps_B_C.png"
    )

    # 若未通过命令行指定预算或目标，取仅 TNR 在 s* 附近所需总成本作为参考预算，0.5*N0 作为参考目标
    ref_tnr_sim = simulate(
        F=F,
        g0=g0,
        p_A=p_A,
        p_S=p_S,
        N0=N0_base,
        T=T,
        s=crit_info["s_star"],
        I=I_base,
        Kc=Kc,
        c_T=c_T,
        c_a=c_a,
        c_f=c_f,
    )
    budget_val = float(ref_tnr_sim.total_cost if budget is None else budget)
    target_val = float(0.5 * N0_base if target_N is None else target_N)

    best_budget_sol = solve_fixed_budget(opt_res["candidates"], budget=budget_val)
    best_target_sol = solve_target_population(opt_res["candidates"], target_N=target_val)
    best_by_strat = {
        k: solve_fixed_budget(opt_res["by_strategy"][k], budget=budget_val)
        for k in ("A", "B", "C")
    }

    _plot_fig4_pareto(
        opt_res=opt_res,
        T=T,
        best_budget_sol=best_budget_sol,
        best_target_sol=best_target_sol,
        budget_val=budget_val,
        target_val=target_val,
        out_path=out_dir / "fig4_pareto_strategies.png",
    )

    # 4. 第 7 节：龙卷风灵敏度分析
    torn_res = tornado_analysis(
        F=F,
        g0=g0,
        p_A=p_A,
        p_S=p_S,
        Kc=Kc,
        I=I_base,
        N0=N0_base,
        T=T,
        I_alt_high=i_entry.high,
    )
    _plot_fig5_tornado(torn_res=torn_res, T=T, out_path=out_dir / "fig5_tornado.png")

    # 5. 第 7 节：蒙特卡洛分析（报告 90% 区间）
    mc_ranges = _extract_mc_ranges(table)
    mc_no_tnr = monte_carlo_analysis(
        param_ranges=mc_ranges,
        T=T,
        s=0.0,
        n_samples=mc_count,
        seed=seed,
    )
    mc_crit_tnr = monte_carlo_analysis(
        param_ranges=mc_ranges,
        T=T,
        s=crit_info["s_star"],
        n_samples=mc_count,
        seed=seed,
    )
    _plot_fig6_monte_carlo(
        mc_no_tnr=mc_no_tnr,
        mc_crit_tnr=mc_crit_tnr,
        s_crit=crit_info["s_star"],
        T=T,
        out_path=out_dir / "fig6_monte_carlo.png",
    )

    # 6. 输出汇总表与可读报告（汇报第 5 年与第 10 年）
    base_dd = q1_res[N0_base]["density_dependent"]
    base_exp = q1_res[N0_base]["unconstrained"]
    metrics_rows = [
        ("解析临界绝育比例 s*", f"{crit_info['s_star']:.4f}", "无迁入、无密度制约"),
        ("M(s*) 最大特征值 (numpy)", f"{crit_info['lambda_max']:.6f}", "验证清单第1项：应等于1（若s*>0）"),
        ("不干预基线第5年猫数（无密度制约）", f"{base_exp.N_year5:.2f}" if base_exp.N_year5 is not None else "N/A", f"N0={N0_base:g}"),
        ("不干预基线第10年猫数（无密度制约）", f"{base_exp.N_year10:.2f}" if base_exp.N_year10 is not None else "N/A", f"N0={N0_base:g}"),
        ("不干预基线第5年猫数（含密度制约）", f"{base_dd.N_year5:.2f}" if base_dd.N_year5 is not None else "N/A", f"N0={N0_base:g}, Kc={Kc:g}"),
        ("不干预基线第10年猫数（含密度制约）", f"{base_dd.N_year10:.2f}" if base_dd.N_year10 is not None else "N/A", f"N0={N0_base:g}, Kc={Kc:g}"),
        (
            "蒙特卡洛 s* 中位数 [90%区间]",
            f"{mc_no_tnr['s_star_median']:.3f} [{mc_no_tnr['s_star_ci90'][0]:.3f}, {mc_no_tnr['s_star_ci90'][1]:.3f}]",
            f"MC={mc_count}, seed={seed}",
        ),
    ]
    if mc_crit_tnr["N_year10_ci90"] is not None:
        metrics_rows.append(
            (
                f"蒙特卡洛 s=s* 第10年猫数中位数 [90%区间]",
                f"{mc_crit_tnr['N_year10_median']:.2f} [{mc_crit_tnr['N_year10_ci90'][0]:.2f}, {mc_crit_tnr['N_year10_ci90'][1]:.2f}]",
                f"MC={mc_count}, seed={seed}",
            )
        )
    for k in ("A", "B", "C"):
        sol_k = best_by_strat[k]
        if sol_k is not None:
            metrics_rows.append(
                (
                    f"同预算({budget_val:.1f})下{sol_k['strategy_label']}最小第{T}年猫数",
                    f"{sol_k['N_T']:.2f}",
                    f"s={sol_k['s']:.2f}, a={sol_k['a']:.2f}, φ={sol_k['phi']:.2f}, 总成本={sol_k['total_cost']:.2f}",
                )
            )

    csv_out = out_dir / "summary_metrics.csv"
    with csv_out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["指标", "数值", "说明"])
        writer.writerows(metrics_rows)

    report_lines = [
        "校园流浪猫种群动力学与 TNR 策略优化 —— 运行结果摘要",
        "=" * 60,
        f"参数文件: {params_path}",
        f"输出目录: {out_dir}（使用中文字体: {font_used}）",
        "",
        "核心指标汇总：",
    ]
    for name, val, note in metrics_rows:
        report_lines.append(f"  - {name}: {val}  ({note})")
    report_lines.append("")
    report_lines.append("迁入情景数值临界比例 s*_num：")
    for tier_name, s_num in imm_s_num.items():
        s_str = f"{s_num:.4f}" if s_num is not None else "仅靠绝育无法在T年内压回N0"
        report_lines.append(f"  - {tier_name}: {s_str}")

    report_text = "\n".join(report_lines) + "\n"
    (out_dir / "summary_report.txt").write_text(report_text, encoding="utf-8")
    print(report_text)

    return {
        "status": "ok",
        "font": font_used,
        "critical": crit_info,
        "immigration_s_num": imm_s_num,
        "best_budget_solution": best_budget_sol,
        "best_target_solution": best_target_sol,
        "best_by_strategy": best_by_strat,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="校园流浪猫种群动力学与 TNR 策略优化（一键生成全部结果与图表）"
    )
    parser.add_argument("--params", default="params.csv", help="参数表 CSV 路径（默认 params.csv）")
    parser.add_argument("--outdir", default="outputs", help="结果与图表输出目录（默认 outputs）")
    parser.add_argument("--seed", type=int, default=42, help="蒙特卡洛随机种子（默认 42）")
    parser.add_argument("--budget", type=float, default=None, help="优化问题一的固定总预算（可选）")
    parser.add_argument("--target", type=float, default=None, help="优化问题二的第T年目标猫数（可选）")
    parser.add_argument("--step", type=float, default=0.05, help="网格搜索步长（默认 0.05）")
    args = parser.parse_args()

    run_pipeline(
        params_path=args.params,
        output_dir=args.outdir,
        seed=args.seed,
        budget=args.budget,
        target_N=args.target,
        grid_step=args.step,
    )


if __name__ == "__main__":
    main()
