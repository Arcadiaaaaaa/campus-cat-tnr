# 校园流浪猫种群动力学与 TNR 策略优化

数学建模课程项目（三人小组，课堂展示用）。严格依据《校园流浪猫种群动力学与 TNR 策略优化：模型规格（v1）》实现。

## 1. 仓库结构

| 文件 / 目录 | 说明 |
| :--- | :--- |
| `params.csv` | **唯一参数数据源**（由 Google Sheets 参数表第 1 个标签页导出，已跳过示例行；未填基线值标记为 `MISSING`） |
| `model.py` | 参数加载与缺失报警、三状态 $(K, A, S)$ 离散年步长动力学、解析与数值临界绝育比例 $s^*$ |
| `optimize.py` | 三套策略（A 仅 TNR、B TNR+领养、C TNR+限制投喂）网格搜索、预算/目标优化求解与帕累托前沿 |
| `sensitivity.py` | 单因素 $\pm 20\%$ 龙卷风灵敏度分析与 `5000` 次均匀抽样蒙特卡洛不确定性分析（报告 90% 区间） |
| `main.py` | 一键运行入口：一条命令输出全部结果汇总表与中文图表至 `outputs/` |
| `tests/` | `pytest` 自动化测试集（覆盖规格第 7 节验证清单第 1–4 项及参数报警、端到端出图测试） |
| `outputs/` | 运行 `main.py` 后生成的中文图表（`.png`）与第 5/10 年指标汇总（`.csv` / `.txt`） |
| `AI_LOG.md` | 每次开发会话的变更与核验记录 |

## 2. 环境准备

项目已在本地 `.venv` 配置好依赖；新克隆环境可执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 3. 参数填写与更新说明

当前 `params.csv` 中以下 7 个参数基线值仍为占位符 `MISSING`（遵照开发规则，未编造任何文献数值）：
- 文献待查参数：`F`、`g0`、`p_A`、`p_S`、`Kc`（以及各自的 `低值`、`高值`、`来源`）
- 组内假设参数：`c_a`、`c_f`（以及 `I`、`c_a`、`c_f` 的 `低值`、`高值`）

组员回原文核对并在 Google Sheets 确认后，将数值同步更新至 `params.csv`（注意：非“假设/约定”类参数需填写 `来源` 列，否则运行时会发出提醒警告）。

## 4. 运行测试与一键出图

### 运行验证清单测试

```bash
.venv/bin/pytest -v
```

### 一条命令生成全部结果与中文图表

```bash
.venv/bin/python main.py
```

可选命令行参数：

```bash
.venv/bin/python main.py --params params.csv --outdir outputs --seed 42 --step 0.05 --budget 120 --target 30
```

当 `params.csv` 填齐后，`outputs/` 下会自动生成：
- `fig1_baseline_growth.png`：问题 1 不干预三档初始规模增长曲线（无密度制约 vs 含密度制约，标注第 5/10 年）
- `fig2_critical_s_and_immigration.png`：问题 2 转移矩阵最大特征值验证与迁入三档数值临界比例对比
- `fig3_heatmaps_B_C.png`：第 6 节策略 B $(s, a)$ 与策略 C $(s, \varphi)$ 猫数及总成本热力图
- `fig4_pareto_strategies.png`：问题 3 三套策略成本—效果帕累托前沿对比
- `fig5_tornado.png`：第 7 节关键参数 $\pm 20\%$ 龙卷风灵敏度图
- `fig6_monte_carlo.png`：第 7 节蒙特卡洛 90% 区间带与 $s^*$ 抽样分布图
- `summary_metrics.csv` / `summary_report.txt`：第 5 年与第 10 年关键结果及特征值核验表

## 5. 组员协作流程（Fork + Pull Request）

本仓库为公开仓库，组员无需等待协作者邀请，直接通过 **Fork + Pull Request** 提交改动，由 `@Arcadiaaaaaa` 审核后合入 `main`：

1. 打开 https://github.com/Arcadiaaaaaa/campus-cat-tnr ，点击右上角 **Fork** 到个人账号并 `git clone` 到本地。
2. 修改后先在本地运行 `.venv/bin/pytest -q` 确保测试全部通过，并按规格第 9 节更新 `AI_LOG.md`。
3. `git push` 到自己的 Fork 仓库，在 GitHub 点击 **Contribute → Open pull request** 提交到本仓库 `main` 分支，由 `@Arcadiaaaaaa` 审核合并。

