"""参数表读取报警测试与端到端全流程冒烟测试（覆盖模型规格第 9 节开发规则）。"""

from __future__ import annotations

from pathlib import Path
import warnings

import pytest

from main import _extract_mc_ranges, run_pipeline
from model import ParameterMissingWarning, load_params, simulate
from optimize import evaluate_strategies, pareto_frontier, solve_fixed_budget, solve_target_population
from sensitivity import tornado_analysis


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_repo_params_csv_is_complete_and_sourced() -> None:
    """仓库根目录 params.csv 应已填齐全部核心基线与区间，无缺失报警，且文献参数来源非空。"""
    params_path = REPO_ROOT / "params.csv"
    assert params_path.exists(), "仓库根目录缺少 params.csv"

    with warnings.catch_warnings():
        warnings.simplefilter("error", ParameterMissingWarning)
        table = load_params(params_path)

    assert table.missing_baselines == []

    # 决策变量 s, a, φ 应正确识别
    for dec in ("s", "a", "φ"):
        assert dec in table.entries
        assert table.entries[dec].is_decision is True

    # 所有非决策核心基线均有合理正/非负值且非假设项具备文献来源
    for sym in ("F", "g0", "p_A", "p_S", "Kc", "I", "N0", "c_T", "c_a", "c_f", "T", "MC"):
        assert table.get_baseline(sym) >= 0.0
    for lit_sym in ("F", "g0", "p_A", "p_S"):
        assert table.entries[lit_sym].source.strip() != ""
        assert table.entries[lit_sym].status == "已核对"


def test_missing_baselines_emit_warning_and_skip_cleanly(tmp_path: Path) -> None:
    """当 CSV 含 MISSING 占位符时，load_params 发出报警且 main.py 安全跳过，不编造数值。"""
    incomplete_csv = tmp_path / "incomplete_params.csv"
    incomplete_csv.write_text(
        "符号,含义,基线值,低值,高值,来源（作者 年份 表号 页码）,状态,备注\n"
        "F,繁殖,MISSING,,,,待查,\n"
        "g0,幼猫存活,MISSING,,,,待查,\n"
        "p_A,可育成猫存活,MISSING,,,,待查,\n"
        "p_S,绝育成猫存活,MISSING,,,,待查,\n"
        "Kc,容纳量,MISSING,,,,待查,\n"
        "I,迁入,0,,,,假设,\n"
        "N0,初始雌猫数,60,30,100,组内假设,假设,\n"
        "s,绝育比例（决策变量）,,,,,,\n"
        "a,领养比例（决策变量）,,,,,,\n"
        "φ,限制投喂（决策变量）,,,,,,\n"
        "c_T,绝育成本,1,,,约定,约定,\n"
        "c_a,领养成本,MISSING,,,,假设,\n"
        "c_f,限喂成本,MISSING,,,,假设,\n"
        "T,年数,10,,,约定,约定,\n"
        "MC,次数,5000,,,约定,约定,\n",
        encoding="utf-8",
    )
    expected_missing = {"F", "g0", "p_A", "p_S", "Kc", "c_a", "c_f"}

    with pytest.warns(ParameterMissingWarning) as record:
        table = load_params(incomplete_csv)
    assert set(table.missing_baselines) == expected_missing
    joined_msg = " ".join(str(w.message) for w in record)
    for sym in expected_missing:
        assert sym in joined_msg

    with pytest.warns(ParameterMissingWarning):
        result = run_pipeline(params_path=incomplete_csv, output_dir=tmp_path / "out_inc")
    assert result["status"] == "incomplete_params"
    assert set(result["missing_baselines"]) == expected_missing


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

    # 汇总报告必须包含优化问题二与第 5 年指标
    report_txt = (out_dir / "summary_report.txt").read_text(encoding="utf-8")
    assert "问题二全局最优" in report_txt
    assert "第5年" in report_txt

    # 蒙特卡洛抽样区间应覆盖基线 I=0 且不含情景变量 N0
    table = load_params(synthetic_csv)
    mc_ranges = _extract_mc_ranges(table)
    assert mc_ranges["I"] == (0.0, 6.0)
    assert "N0" not in mc_ranges


def test_optimization_solvers_and_pareto_frontier() -> None:
    """验证网格搜索（含可行上界）、固定预算/年度预算优化、目标优化及帕累托前沿单调性。"""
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
    assert max(c["s"] for c in all_candidates) <= 0.85 + 1e-9
    assert max(c["a"] for c in all_candidates) <= 0.50 + 1e-9
    assert max(c["phi"] for c in all_candidates) <= 0.80 + 1e-9

    best_budget = solve_fixed_budget(all_candidates, budget=120.0, annual_budget=25.0)
    assert best_budget is not None
    assert best_budget["total_cost"] <= 120.0 + 1e-9
    assert best_budget["max_annual_cost"] <= 25.0 + 1e-9

    best_target = solve_target_population(all_candidates, target_N=35.0)
    assert best_target is not None
    assert best_target["N_T"] <= 35.0 + 1e-9

    frontier = pareto_frontier(all_candidates)
    assert len(frontier) >= 2
    costs = [pt["total_cost"] for pt in frontier]
    pops = [pt["N_T"] for pt in frontier]
    assert all(costs[i] <= costs[i + 1] for i in range(len(costs) - 1))
    assert all(pops[i] > pops[i + 1] for i in range(len(pops) - 1))


def test_cost_scale_tornado_infeasible_and_short_horizon(tmp_path: Path) -> None:
    """验证两性成本折算、龙卷风无解不伪造 1.0、I=0 不混排及 T<10 不崩溃。"""
    sim_x2 = simulate(
        F=2.0, g0=0.4, p_A=0.7, p_S=0.8, N0=60.0, T=4, s=0.5, c_T=1.0, sex_cost_scale=2.0
    )
    sim_x1 = simulate(
        F=2.0, g0=0.4, p_A=0.7, p_S=0.8, N0=60.0, T=4, s=0.5, c_T=1.0, sex_cost_scale=1.0
    )
    assert sim_x2.total_cost == pytest.approx(2.0 * sim_x1.total_cost, rel=1e-12)
    assert sim_x2.N_year5 is None and sim_x2.N_year10 is None

    # 高迁入导致 s=1 也无法压回 N0 时，龙卷风如实标记 infeasible 而非伪造 1.0
    torn = tornado_analysis(
        F=2.0, g0=0.4, p_A=0.7, p_S=0.8, Kc=80.0, I=0.0, N0=60.0, T=10, I_alt_high=25.0
    )
    assert all(b["symbol"] != "I" for b in torn["s_numerical_bars"])
    assert torn["immigration_shift"] is not None
    assert torn["immigration_shift"]["s_num_at_high"] is None
    assert torn["immigration_shift"]["infeasible_at_high"] is True

    # 启用限制投喂但缺 Kc 应明确报错
    with pytest.raises(ValueError):
        simulate(F=2.0, g0=0.4, p_A=0.7, p_S=0.8, N0=60.0, T=5, phi=0.5, Kc=None)

    # T=4 短周期端到端绘图不应崩溃
    short_csv = tmp_path / "short.csv"
    short_csv.write_text(
        "符号,含义,基线值,低值,高值,来源（作者 年份 表号 页码）,状态,备注\n"
        "F,繁殖,2.0,1.5,2.5,测试,假设,\n"
        "g0,幼猫存活,0.4,0.3,0.5,测试,假设,\n"
        "p_A,可育成猫存活,0.7,0.6,0.8,测试,假设,\n"
        "p_S,绝育成猫存活,0.8,0.7,0.9,测试,假设,\n"
        "Kc,容纳量,80,50,120,测试,假设,\n"
        "I,迁入,0,2,6,测试,假设,\n"
        "N0,初始雌猫数,60,30,100,测试,假设,\n"
        "c_T,绝育成本,1,,,约定,约定,\n"
        "c_a,领养成本,0.8,0.5,1.2,测试,假设,\n"
        "c_f,限喂成本,15,10,25,测试,假设,\n"
        "T,年数,4,,,约定,约定,\n"
        "MC,次数,50,,,约定,约定,\n",
        encoding="utf-8",
    )
    res = run_pipeline(params_path=short_csv, output_dir=tmp_path / "out_short", seed=1)
    assert res["status"] == "ok"


def test_build_ppt_skeleton_and_populated_modes(tmp_path: Path) -> None:
    """验证 PPT 生成脚本在占位骨架模式与完整图文嵌入模式下均可生成 11 页有效 .pptx。"""
    build_ppt = pytest.importorskip("build_ppt")
    TOTAL_SLIDES = build_ppt.TOTAL_SLIDES
    build_presentation = build_ppt.build_presentation

    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    # 1. 占位骨架模式（outputs 目录为空，无 run_manifest.json）
    skel_ppt = build_presentation(
        params_path=REPO_ROOT / "params.csv",
        outputs_dir=tmp_path / "empty_out",
    )
    assert skel_ppt.exists() and skel_ppt.stat().st_size > 0
    prs_skel = Presentation(str(skel_ppt))
    assert len(prs_skel.slides) == TOTAL_SLIDES

    # 2. 完整图文嵌入模式（先用合成夹具生成 6 张图与汇总 CSV，再构建 PPT）
    full_csv = tmp_path / "full_params.csv"
    full_csv.write_text(
        "符号,含义,基线值,低值,高值,来源（作者 年份 表号 页码）,状态,备注\n"
        "F,繁殖,2.0,1.5,2.5,测试,假设,\n"
        "g0,幼猫存活,0.4,0.3,0.5,测试,假设,\n"
        "p_A,可育成猫存活,0.7,0.6,0.8,测试,假设,\n"
        "p_S,绝育成猫存活,0.8,0.7,0.9,测试,假设,\n"
        "Kc,容纳量,80,50,120,测试,假设,\n"
        "I,迁入,0,2,6,测试,假设,\n"
        "N0,初始雌猫数,60,30,100,测试,假设,\n"
        "c_T,绝育成本,1,,,约定,约定,\n"
        "c_a,领养成本,0.8,0.5,1.2,测试,假设,\n"
        "c_f,限喂成本,15,10,25,测试,假设,\n"
        "T,年数,10,,,约定,约定,\n"
        "MC,次数,100,,,约定,约定,\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "full_out"
    run_pipeline(params_path=full_csv, output_dir=out_dir, seed=7)
    full_ppt = build_presentation(params_path=full_csv, outputs_dir=out_dir, group_no="第1组", members="甲、乙、丙")
    prs_full = Presentation(str(full_ppt))
    assert len(prs_full.slides) == TOTAL_SLIDES
    pic_count = sum(
        1 for s in prs_full.slides for sh in s.shapes if sh.shape_type == MSO_SHAPE_TYPE.PICTURE
    )
    assert pic_count == 6


def _synthetic_csv(tmp_path: Path, name: str = "syn.csv", i_row: str = "I,迁入,0,2,6,测试,假设,", p_a_row: str = "p_A,可育成猫存活,0.7,0.6,0.8,测试,假设,") -> Path:
    path = tmp_path / name
    path.write_text(
        "符号,含义,基线值,低值,高值,来源（作者 年份 表号 页码）,状态,备注\n"
        "F,繁殖,2.0,1.5,2.5,测试,假设,\n"
        "g0,幼猫存活,0.4,0.3,0.5,测试,假设,\n"
        f"{p_a_row}\n"
        "p_S,绝育成猫存活,0.8,0.7,0.9,测试,假设,\n"
        "Kc,容纳量,80,50,120,测试,假设,\n"
        f"{i_row}\n"
        "N0,初始雌猫数,60,30,100,测试,假设,\n"
        "c_T,绝育成本,1,,,约定,约定,\n"
        "c_a,领养成本,0.8,0.5,1.2,测试,假设,\n"
        "c_f,限喂成本,15,10,25,测试,假设,\n"
        "T,年数,10,,,约定,约定,\n"
        "MC,次数,50,,,约定,约定,\n",
        encoding="utf-8",
    )
    return path


def test_immigration_tier_label_follows_baseline_value(tmp_path: Path) -> None:
    """I 基线非 0 时，报告不得再把基线档标成“无迁入基线”。"""
    csv_path = _synthetic_csv(tmp_path, i_row="I,迁入,3,1,5,测试,假设,")
    out = tmp_path / "out_ibase"
    res = run_pipeline(params_path=csv_path, output_dir=out, seed=1)
    assert res["status"] == "ok"
    assert "无迁入基线" not in res["immigration_s_num"]
    assert "基线迁入 (I=3)" in res["immigration_s_num"]
    assert "无迁入基线" not in (out / "summary_report.txt").read_text(encoding="utf-8")


def test_missing_immigration_range_is_reported(tmp_path: Path) -> None:
    """I 低/高档缺失时，迁入分析退化必须在报告中明确提示。"""
    csv_path = _synthetic_csv(tmp_path, i_row="I,迁入,0,,,测试,假设,")
    out = tmp_path / "out_noi"
    with pytest.warns(ParameterMissingWarning):
        res = run_pipeline(params_path=csv_path, output_dir=out, seed=1)
    assert res["status"] == "ok"
    assert "迁入效应未参与本次分析" in (out / "summary_report.txt").read_text(encoding="utf-8")


def test_shared_constants_and_probability_cap_consistent(tmp_path: Path) -> None:
    """成本折算/决策上界默认值单一来源；龙卷风与蒙特卡洛共用存活率上限，基线超限时上调柱方向不颠倒。"""
    import inspect

    import model
    import optimize
    from sensitivity import PROBABILITY_CAP

    for fn in (model.simulate, optimize.evaluate_strategies):
        assert inspect.signature(fn).parameters["sex_cost_scale"].default == model.DEFAULT_SEX_COST_SCALE
    sig = inspect.signature(optimize.evaluate_strategies).parameters
    assert sig["s_max"].default == model.DEFAULT_S_MAX
    assert sig["a_max"].default == model.DEFAULT_A_MAX
    assert sig["phi_max"].default == model.DEFAULT_PHI_MAX

    # 基线 p_A=0.995 超过上限：上调端点不得低于基线
    torn = tornado_analysis(F=2.0, g0=0.4, p_A=0.995, p_S=0.8, Kc=80.0, I=0.0, N0=60.0, T=10)
    rec = next(b for b in torn["s_analytical_bars"] if b["symbol"] == "p_A")
    assert rec["input_high"] >= 0.995 - 1e-12

    # 蒙特卡洛区间的存活率上限与龙卷风一致
    csv_path = _synthetic_csv(tmp_path, p_a_row="p_A,可育成猫存活,0.9,0.8,1.0,测试,假设,")
    ranges = _extract_mc_ranges(load_params(csv_path))
    assert ranges["p_A"][1] == pytest.approx(PROBABILITY_CAP)


def test_make_grid_honors_step_and_upper() -> None:
    from optimize import make_grid

    g = make_grid(step=0.3, upper=0.85)
    assert g[0] == 0.0 and g[-1] == pytest.approx(0.85)
    assert list(g[:3]) == pytest.approx([0.0, 0.3, 0.6])
    assert len(make_grid(step=0.05, upper=0.85)) == 18
    assert list(make_grid(step=0.05, upper=0.0)) == [0.0]


def test_degenerate_decision_grid_does_not_crash(tmp_path: Path) -> None:
    """s_max=a_max=0 的单点网格应可出图，且无 matplotlib 退化坐标轴警告。"""
    csv_path = _synthetic_csv(tmp_path)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = run_pipeline(params_path=csv_path, output_dir=tmp_path / "o0", seed=1, s_max=0.0, a_max=0.0)
    assert res["status"] == "ok"
    assert not any("identical low and high" in str(w.message) for w in rec)


def test_infeasible_targets_reported(tmp_path: Path) -> None:
    csv_path = _synthetic_csv(tmp_path)
    out = tmp_path / "o_inf"
    run_pipeline(params_path=csv_path, output_dir=out, seed=1, budget=0.01, target_N=0.001, annual_budget=0.01)
    txt = (out / "summary_report.txt").read_text(encoding="utf-8")
    assert "无可行解" in txt
    assert "问题二·策略A：仅TNR" in txt and "问题二·策略B：TNR+领养" in txt


def test_partial_immigration_note_and_nonuniform_heatmap(tmp_path: Path) -> None:
    """只缺 I 低值时不误报“未参与”，且非整除步长 step=0.3 热力图正常生成。"""
    csv_path = _synthetic_csv(tmp_path, i_row="I,迁入,0,,6,测试,假设,")
    out = tmp_path / "o_partial"
    with pytest.warns(ParameterMissingWarning):
        res = run_pipeline(params_path=csv_path, output_dir=out, seed=1, grid_step=0.3)
    assert res["status"] == "ok"
    txt = (out / "summary_report.txt").read_text(encoding="utf-8")
    assert "缺少低值" in txt
    assert "未参与本次分析" not in txt
    assert (out / "fig3_heatmaps_B_C.png").stat().st_size > 0
