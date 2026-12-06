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
| `build_ppt.py` | 答辩 PPT 生成脚本（移植 `alfatta/slidev-theme-mint` 主题 + 原生 OOXML 动效）：未填齐参数时生成 13 页占位骨架；跑完 `main.py` 后一键嵌入 6 张高清图、真实指标与页间转场/元素动效（`--anim-mode auto|click|none`） |
| `tests/` | `pytest` 自动化测试集（覆盖规格第 7 节验证清单第 1–4 项及参数报警、端到端出图测试） |
| `outputs/` | 运行 `main.py` 后生成的中文图表（`.png`）、第 5/10 年指标汇总（`.csv` / `.txt`）与 `run_manifest.json`（已在 `.gitignore` 中忽略，不入库） |
| `AI_LOG.md` | 每次开发会话的变更与核验记录 |

## 2. 环境准备

项目已在本地 `.venv` 配置好依赖；新克隆环境可执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 3. 参数来源与更新说明

当前 `params.csv` 已完成全部参数填写并通过自动化核验（零 `MISSING`、零缺失警告）：
- **同行评审文献参数**（状态 `已核对`）：`F`、`g0`、`p_A`、`p_S` 均取自 Boone et al. (2019, *Front. Vet. Sci.* Table 1)、Nutter et al. (2004, *JAVMA*)、Danner et al. (2010) 与 Schmidt et al. (2007, *J. Wildl. Manage.*) 原文实测/基准表。
- **有据假设参数**（状态 `假设`）：`Kc`、`I`（低/高档）、`N0`、`c_a`（参考 Benka et al. 2022, *JFMS* Table 2 领养/绝育成本比与高校社团送养成本）、`c_f` 均已标注依据。

如组员后续调整任意参数，只需更新 `params.csv` 后重跑 `main.py` 即可刷新全部图表与汇总表（非“假设/约定”类参数须填写 `来源` 列，否则运行时会发出提醒警告）。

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
.venv/bin/python main.py --params params.csv --outdir outputs --seed 42 --step 0.05 --budget 120 --annual-budget 25 --target 30 --s-max 0.85 --a-max 0.50 --phi-max 0.80
```

当 `params.csv` 填齐后，`outputs/` 下会自动生成：
- `fig1_baseline_growth.png`：问题 1 不干预三档初始规模增长曲线（无密度制约 vs 含密度制约，标注第 5/10 年）
- `fig2_critical_s_and_immigration.png`：问题 2 转移矩阵最大特征值验证与迁入三档数值临界比例对比
- `fig3_heatmaps_B_C.png`：第 6 节策略 B $(s, a)$ 与策略 C $(s, \varphi)$ 猫数及总成本热力图
- `fig4_pareto_strategies.png`：问题 3 三套策略成本—效果帕累托前沿对比
- `fig5_tornado.png`：第 7 节关键参数 $\pm 20\%$ 龙卷风灵敏度图
- `fig6_monte_carlo.png`：第 7 节蒙特卡洛 90% 区间带与 $s^*$ 抽样分布图
- `summary_metrics.csv` / `summary_report.txt`：第 5 年与第 10 年关键结果及特征值核验表

### 一键生成课堂答辩 PPT

```bash
.venv/bin/python build_ppt.py --school "XX大学 XX学院" --class-name "XX班" --teacher "XXX" --group "第X组" --members "张三、李四、王五"
```

班级、教师、学校等个人信息不写入代码，仅通过命令行参数传入（缺省为 `[待填…]` 占位）。
`main.py` 成功运行后会写入 `outputs/run_manifest.json`（记录 `params.csv` 的 SHA-256 与运行设置）；`build_ppt.py` 仅当 `params.csv` 无缺失基线且哈希与清单一致时才嵌入图表/指标，否则一律输出占位骨架，避免旧图或合成数值混入答辩材料。

输出位于 `outputs/campus_cat_tnr_slides.pptx`（填齐 `params.csv` 并运行 `main.py` 后重新执行该命令即可自动刷新全部图表与数值）。

## 5. 组员协作流程（Fork + Pull Request）

本仓库为公开仓库，组员无需等待协作者邀请，直接通过 **Fork + Pull Request** 提交改动，由 `@Arcadiaaaaaa` 审核后合入 `main`：

1. 打开 https://github.com/Arcadiaaaaaa/campus-cat-tnr ，点击右上角 **Fork** 到个人账号并 `git clone` 到本地。
2. 修改后先在本地运行 `.venv/bin/pytest -q` 确保测试全部通过，并按规格第 9 节更新 `AI_LOG.md`。
3. `git push` 到自己的 Fork 仓库，在 GitHub 点击 **Contribute → Open pull request** 提交到本仓库 `main` 分支，由 `@Arcadiaaaaaa` 审核合并。

