"""参数表读取报警测试与端到端全流程冒烟测试（覆盖模型规格第 9 节开发规则）。"""

from __future__ import annotations

from pathlib import Path
import warnings

import pytest

from main import run_pipeline
from model import ParameterMissingWarning, load_params
from optimize import evaluate_strategies, pareto_frontier, solve_fixed_budget, solve_target_population


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_repo_params_csv_emits_warning_for_missing_baselines() -> None:
    """读取仓库真实的 params.csv 时，必须对空缺基线参数报警，且绝不编造数值。"""
    params_path = REPO_ROOT / "params.csv"
    assert params_path.exists(), "仓库根目录缺少 params.csv"

    with pytest.warns(ParameterMissingWarning) as record:
        table = load_params(params_path)

    expected_missing = {"F", "g0", "p_A", "p_S", "Kc", "c_a", "c_f"}
    assert set(table.missing_baselines) == expected_missing

    # 决策变量 s, a, φ 不应被误判为缺失常数
    for dec in ("s", "a", "φ"):
        assert dec in table.entries
        assert table.entries[dec].is_decision is True
        assert dec not in table.missing_baselines

    # 已有基线值应被正确解析
    assert table.get_baseline("I") == 0.0
    assert table.get_baseline("N0") == 60.0
    assert table.get_baseline("c_T") == 1.0
    assert table.get_baseline("T") == 10.0
    assert table.get_baseline("MC") == 5000.0

    # 报警文本中包含缺失符号
    joined_msg = " ".join(str(w.message) for w in record)
    for sym in expected_missing:
        assert sym in joined_msg


def test_load_params_skips_example_row_defensively(tmp_path: Path) -> None:
    """即使 CSV 中仍残留第 2 行示例行，load_params 也应自动跳过。"""
    csv_file = tmp_path / "with_example.csv"
    csv_file.write_text(
        "符号,含义,基线值,低值,高值,来源（作者 年份 表号 页码）,状态,备注\n"
        "示例（使用前删除）,填写格式示例,x.xx,x.xx,x.xx,作者 年份 表号 页码,待查 / 已核对 / 假设,备注\n"
        "T,模拟年数,10,,,约定,约定,\n",
        encoding="utf-8",
    )
    table = load_params(csv_file)
    assert "示例（使用前删除）" not in table.entries
    assert table.get_baseline("T") == 10.0


def test_main_pipeline_skips_cleanly_when_repo_params_incomplete(tmp_path: Path) -> None:
    """当 params.csv 含 MISSING 占位符时，main.py 发出报警并安全跳过数值计算，不崩溃也不编造数值。"""
    out_dir = tmp_path / "outputs_incomplete"
    with pytest.warns(ParameterMissingWarning):
        result = run_pipeline(params_path=REPO_ROOT / "params.csv", output_dir=out_dir)

    assert result["status"] == "incomplete_params"
    assert set(result["missing_baselines"]) == {"F", "g0", "p_A", "p_S", "Kc", "c_a", "c_f"}


def test_end_to_end_pipeline_generates_all_results_and_figures(tmp_path: Path) -> None:
    """使用临时合成测试 CSV 验证：一旦组员填齐 params.csv，一条命令跑出全部结果与中文图表。"""
    synthetic_csv = tmp_path / "synthetic_params.csv"
    # 注：以下纯属软件管道冒烟测试夹具，全部标为“假设”，不代表任何真实文献值
    synthetic_csv.write_text(
        "符号,含义,基线值,低值,高值,来源（作者 年份 表号 页码）,状态,备注\n"
        "F,每只可育雌成猫每年留存到普查时的雌幼猫数,2.0,1.5,2.5,合成测试夹具,假设,仅用于管道测试\n"
        "g0,幼猫长成成猫的年存活率,0.4,0.3,0.5,合成测试夹具,假设,仅用于管道测试\n"
        "p_A,可育成猫年存活率,0.7,0.6,0.8,合成测试夹具,假设,仅用于管道测试\n"
        "p_S,绝育成猫年存活率,0.8,0.7,0.9,合成测试夹具,假设,仅用于管道测试\n"
        "Kc,容纳量参数,80,50,120,合成测试夹具,假设,仅用于管道测试\n"
        "I,每年迁入或弃养的成猫数,0,2,6,合成测试夹具,假设,仅用于管道测试\n"
        "N0,初始总猫数（三档情景）,60,30,100,组内假设,假设,中档为基线\n"
        "s,每年被绝育的可育成猫比例（决策变量）,,,,,,在 0 到 1 之间扫描\n"
        "a,每年被领养的幼猫比例（决策变量）,,,,,,\n"
        "φ,投喂限制强度（决策变量）,,,,,,在 0 到 1 之间\n"
        "c_T,绝育一只的成本（相对单位）,1,,,约定,约定,以此为成本单位\n"
        "c_a,领养一只的成本（相对单位）,0.8,0.5,1.2,合成测试夹具,假设,仅用于管道测试\n"
        "c_f,限制投喂的年成本（相对单位，φ = 1 时）,15,10,25,合成测试夹具,假设,仅用于管道测试\n"
        "T,模拟年数,10,,,约定,约定,汇报第 5 年和第 10 年\n"
        "MC,蒙特卡洛次数,300,,,约定,约定,测试加速\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "outputs"
    with warnings.catch_warnings():
        warnings.simplefilter("error", ParameterMissingWarning)
        result = run_pipeline(params_path=synthetic_csv, output_dir=out_dir, seed=42)

    assert result["status"] == "ok"
    expected_files = [
        "fig1_baseline_growth.png",
        "fig2_critical_s_and_immigration.png",
        "fig3_heatmaps_B_C.png",
        "fig4_pareto_strategies.png",
        "fig5_tornado.png",
        "fig6_monte_carlo.png",
        "summary_report.txt",
        "summary_metrics.csv",
    ]
    for fname in expected_files:
        fpath = out_dir / fname
        assert fpath.exists(), f"缺少预期输出文件: {fname}"
        assert fpath.stat().st_size > 0, f"输出文件为空: {fname}"


def test_optimization_solvers_and_pareto_frontier() -> None:
    """验证网格搜索、固定预算优化（问题一）、固定目标优化（问题二）及帕累托前沿单调性。"""
    opt = evaluate_strategies(
        F=2.0,
        g0=0.4,
        p_A=0.7,
        p_S=0.8,
        N0=60.0,
        T=10,
        I=0.0,
        Kc=80.0,
        c_T=1.0,
        c_a=0.8,
        c_f=15.0,
        step=0.1,
    )
    all_candidates = opt["candidates"]
    assert len(all_candidates) > 0

    best_budget = solve_fixed_budget(all_candidates, budget=120.0)
    assert best_budget is not None
    assert best_budget["total_cost"] <= 120.0 + 1e-9

    best_target = solve_target_population(all_candidates, target_N=35.0)
    assert best_target is not None
    assert best_target["N_T"] <= 35.0 + 1e-9

    frontier = pareto_frontier(all_candidates)
    assert len(frontier) >= 2
    # 帕累托前沿上成本递增时，第 T 年猫数必须严格递减
    costs = [pt["total_cost"] for pt in frontier]
    pops = [pt["N_T"] for pt in frontier]
    assert all(costs[i] <= costs[i + 1] for i in range(len(costs) - 1))
    assert all(pops[i] > pops[i + 1] for i in range(len(pops) - 1))
