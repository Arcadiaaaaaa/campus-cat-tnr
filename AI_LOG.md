# AI 开发日志（AI_LOG.md）

遵照《模型规格 v1》第 9 节开发规则：每次开发会话记录所做工作、改动文件及待组内确认事项。

---

## 会话 1（2026-12-04）

### 1. 云端规格与参数表只读核对
- 使用已安装的 Google Drive 工具（`gdrive readonly export` 只读导出，未对任何 Google 文件做任何修改）读取：
  1. **模型规格（Doc）**：《校园流浪猫种群动力学与 TNR 策略优化：模型规格（v1）》（ID: `1CHTKDUAG_HzHrwbAVbdUPwY5-0xhRoLIEmUFUneOlj4`）
  2. **参数表（Sheet 第 1 个标签页）**：《参数表（流浪猫 TNR）》（ID: `1G3qtj0cs4_ZMiwBLwhvzr2wTgb1MiduhL3-J5oufSlw`）
- 制定实现计划并经用户确认后开始编码。

### 2. 开发工作流（TDD 测试先行）
1. **参数导出**：跳过 Sheet 第 2 行示例行，生成仓库根目录 `params.csv`（共 15 条记录）。对基线值为空的 7 个参数（`F`、`g0`、`p_A`、`p_S`、`Kc`、`c_a`、`c_f`）标记显式占位符 `MISSING`，未编造任何数值或文献来源。
2. **先写测试（红灯确认）**：在编写业务模块前完成 `tests/test_verification.py` 与 `tests/test_params_and_pipeline.py`，运行 `.venv/bin/pytest` 确认初始红灯失败。
3. **编写实现**：严格依据规格第 2–7 节实现核心动力学、三策略优化、龙卷风灵敏度与蒙特卡洛抽样及一键出图入口。
4. **测试验证（绿灯通过）**：运行 `.venv/bin/pytest -v -W default`，共 **241 项测试全部通过**（覆盖验证清单第 1–4 项、缺失参数报警与端到端中文图表生成）；运行 `.venv/bin/python main.py` 验证当前未填齐参数时正确发出 `ParameterMissingWarning` 并安全退出。

### 3. 新增 / 修改文件清单
- `params.csv`：由参数表第 1 个标签页导出的唯一参数源（含 `MISSING` 占位符）。
- `model.py`：`load_params()` 参数读取与报警、转移矩阵 $M(s)$、`numpy` 最大特征值核验、解析 $s^*$ 与数值临界比例 $s^*_{\text{num}}$、初始稳定年龄分布、通用及无干预基线模拟。
- `optimize.py`：策略 A（仅 TNR）、策略 B（TNR+领养）、策略 C（TNR+限制投喂）网格搜索（默认步长 `0.05`）、固定预算最优求解、固定目标最优求解及帕累托前沿提取。
- `sensitivity.py`：`F, g0, p_A, p_S, Kc, I` 单参数 $\pm 20\%$ 龙卷风分析与 `5000` 次均匀抽样蒙特卡洛分析（报告中位数及 90% 区间 `[P5, P95]`）。
- `main.py`：单命令运行入口，自动检测跨平台中文字体，填齐参数后一键在 `outputs/` 生成 6 张中文展示图与第 5/10 年汇总表。
- `tests/test_verification.py`：覆盖规格第 7 节验证清单第 1–4 项。
- `tests/test_params_and_pipeline.py`：覆盖 `params.csv` 缺失值报警、防御性跳过示例行、优化求解器及端到端出图测试。
- `requirements.txt`、`pytest.ini`、`.gitignore`、`README.md`、`AI_LOG.md`：依赖、测试配置与项目文档。

### 4. 记录供三人组讨论的规格 v1 边界细节（未擅自改动规格）
1. **预算约束口径（第 6 节）**：因每年 $A(t), K(t)$ 动态变化，代码统一采用 **$T=10$ 年累计总成本**作为预算与问题二总成本指标；绝育只数取 $s\cdot A(t)$（先绝育后死亡），领养只数取 $a\cdot K(t)$。后续可在参数表补充固定预算 `B` 与目标猫数 `N_target`（当前支持 `--budget` / `--target` 命令行指定）。
2. **限制投喂极端点 $\varphi = 1$（第 4.4 节）**：采用代数等价式 $g(N) = \frac{g_0 K_c(1-\varphi)}{K_c(1-\varphi) + N}$，当 $\varphi=1$ 时自然收敛到 `0`，避免除零。
3. **龙卷风图边界（第 7 节）**：解析 $s^*$ 不依赖 $p_S, K_c, I$，因此龙卷风图同时计算第 4.2 节数值临界比例 $s^*_{\text{num}}$；当基线 `I = 0` 且参数表填有 `I` 高档值时，自动改用 `[0, 高值]` 展示迁入敏感性；存活率参数上浮后截断至 `[0, 1]`。

---

## 会话 2（2026-12-04：初始化 Git 与创建 GitHub 私有仓库）

### 1. 本次会话工作
- 初始化本地 Git 仓库（默认分支 `main`），确认 `.venv/`、`__pycache__/`、`.pytest_cache/`、`.DS_Store` 已通过 `.gitignore` 忽略。
- 创建 GitHub 私有仓库 `Arcadiaaaaaa/campus-cat-tnr`，完成首次提交并推送 `main` 分支至 `origin`。
- 将仓库 GitHub Actions 工作流默认令牌权限配置为最小只读权限（`default_workflow_permissions: read`、`can_approve_pull_request_reviews: false`）。
- 保留 `@Arcadiaaaaaa` 唯一管理员（Admin）权限，并准备组员协作者（`push` / Write 权限）邀请说明。

### 2. 修改文件清单
- `AI_LOG.md`：追加会话 2 操作记录。

---

## 会话 3（2026-12-05：切换为公开仓库并配置 PR 审核保护）

### 1. 本次会话工作
- 将 GitHub 仓库 `Arcadiaaaaaa/campus-cat-tnr` 可见性从 `private` 切换为 `public`（方便组员免邀请直接 Fork 协作），并启用合并后自动删除分支及允许更新分支选项。
- 新增 `.github/CODEOWNERS`（`* @Arcadiaaaaaa`），并在 `README.md` 补充 Fork + Pull Request 协作流程说明。
- 配置 `main` 分支保护规则：外部/组员提交需通过 PR 并经 1 名 Code Owner（`@Arcadiaaaaaa`）审核通过（开启 `dismiss_stale_reviews: true`、`require_code_owner_reviews: true`，设置 `enforce_admins: false` 避免管理员自审死锁，并禁用强制推送 `allow_force_pushes: false` 与删除分支 `allow_deletions: false`）。

### 2. 修改文件清单
- `.github/CODEOWNERS`：设置默认全文件代码所有者为 `@Arcadiaaaaaa`。
- `README.md`：新增第 5 节“组员协作流程（Fork + Pull Request）”。
- `AI_LOG.md`：追加会话 3 操作记录。

---

## 会话 4（2026-12-06：修复 5 项模型与代码审查漏洞）

### 1. 本次会话工作
1. **统一雌猫与成本量纲**：`params.csv` 与全部图表标签统一为雌猫口径；`model.py` 在 `simulate()` 中增加 `sex_cost_scale=2.0`（按 1:1 性别比将绝育/领养支出折算为全种群成本，与全校园限制投喂成本 `c_f * φ` 统一量纲），并补充成本非负、`low <= high` 及 `φ > 0` 需提供 `Kc` 的校验。
2. **解耦情景分档与蒙特卡洛抽样**：`main.py` 中蒙特卡洛固定基准 `N0`，仅对生物/环境参数 `(F, g0, p_A, p_S, Kc, I)` 抽样，且自动扩展区间覆盖基线值（防止 `I` 填 `基线=0, 低=2, 高=6` 时遗漏基线 `0`）。
3. **约束优化可行上界与年度预算**：`optimize.py` 为决策网格加入现实可行上界（默认 `s <= 0.85, a <= 0.50, φ <= 0.80`）并记录峰值年成本 `max_annual_cost`，优化求解支持可选 `--annual-budget`，避免出现 `1.0` 极端角点解。
4. **修正龙卷风灵敏度分析**：`sensitivity.py` 仅对非零基线参数做 `±20%` 扰动（`I=0` 跳变单独记录在 `immigration_shift`，不混排），无解 `None` 如实保留并标记 `infeasible_*`；存活率上浮上限截断至 `0.99`；`fig5` 改为三子图展示解析 $s^*$、数值 $s^*_{\text{num}}$（无解处标注 `>1(无解)`）与 $N(T)$，并处理同侧柱子错位防遮挡。
5. **补齐报告输出与边界修复**：`summary_metrics.csv` / `summary_report.txt` 补齐优化问题二（全局及分策略最优）与第 5 年指标；修复 `T < 10` 时 `fig1` 格式化 `None` 崩溃问题。

### 2. 修改文件清单与核验
- 修改文件：`params.csv`、`model.py`、`optimize.py`、`sensitivity.py`、`main.py`、`tests/test_params_and_pipeline.py`、`README.md`、`AI_LOG.md`、`requirements.txt`。
- 新增文件：`build_ppt.py`（基于 `python-pptx` 一键生成 11 页 16:9 课堂答辩 PPT 骨架至 `outputs/campus_cat_tnr_slides.pptx`，支持未填齐参数时的占位模式与运行 `main.py` 后的全自动图表/数值刷新模式）。
- 核验结果：`.venv/bin/pytest -q` 全部 **243 项测试通过**（含 PPT 骨架与完整图文嵌入模式测试）；已运行 `.venv/bin/python build_ppt.py` 生成 11 页答辩骨架。

---

## 会话 5（2026-12-06：多文件耦合审查与修复）

### 1. 修复项
1. **迁入档位标签与参数脱钩**（`main.py`）：基线档不再写死为“无迁入基线”，`I` 基线非 0 时显示 `基线迁入 (I=…)`。
2. **迁入区间缺失显式提示**（`main.py`）：区分 `I` 低/高值均缺（迁入效应未参与）与仅缺一档（三档情景不完整），控制台与 `summary_report.txt` 准确提示。
3. **共享常量单一来源**（`model.py` → `optimize.py` / `main.py`）：新增 `DEFAULT_SEX_COST_SCALE`、`DEFAULT_S_MAX`、`DEFAULT_A_MAX`、`DEFAULT_PHI_MAX`；`main.py` 显式向 `evaluate_strategies` 与参考预算模拟传入 `sex_cost_scale`，保证预算口径与网格搜索一致。
4. **存活率上限统一**（`sensitivity.py` / `main.py`）：龙卷风与蒙特卡洛区间共用 `PROBABILITY_CAP=0.99`；基线已超上限时上限放宽到基线，“上调”柱方向不再颠倒。
5. **热力图对齐**（`main.py`）：二维多点网格改用 `pcolormesh(..., shading="nearest")`，兼容非等距尾格且与 `contour` 坐标精准对齐；单点网格保留固定半宽 `imshow`，消除退化坐标轴警告。
6. **小问题**：`make_grid` 严格按 `step` 步长并补上界端点，不再悄悄改步长；问题一/二全局与各子策略无可行解时均在汇总表中写明“无可行解”。

### 2. 修改文件与核验
- 修改：`model.py`、`optimize.py`、`sensitivity.py`、`main.py`、`tests/test_params_and_pipeline.py`、`AI_LOG.md`。
- 核验：新增 7 项回归测试；`.venv/bin/pytest` 共 **250 项通过**；边界参数（T=1、I 基线非 0、p_A=0.995、区间全缺/半缺、step=0.3、s_max=0 等）端到端均无崩溃、无异常警告。

### 3. 待组内确认
- 真实 `params.csv` 中 `I` 的低/高档仍为空，需组内设定后迁入分析才完整。
- 决策变量上界仍为代码常量（`params.csv` 备注仅作说明）；如需由表驱动可后续加入参数行。

## 会话 6（2026-12-06：build_ppt 一致性校验、脱敏与热力图收尾）

1. **结果一致性校验（最高优先级）**：`main.py` 运行开始即作废旧 `outputs/run_manifest.json`，全部成功后才写入新清单（`params.csv` 的 SHA-256 + seed/步长/上界/成本折算/T/MC/N0 档位等）；`build_ppt.py` 仅当 `params.csv` 无缺失基线且哈希匹配时才嵌入图表与指标，否则输出占位骨架并在第 5 页说明原因。
2. **脱敏**：`build_ppt.py` 中学校/学院、班级、教师姓名默认值改为 `[待填…]` 占位，新增 `--school` 参数，实际信息由命令行传入。
3. **文案去硬编码**：移除“242 项测试”；MC 次数、N0 三档、T 年数取自 `params.csv`；决策上界、步长、成本折算系数取自 manifest（无效时取 `model.py` 常量）；第 6/7/11 页预判式结论在占位模式下改为 `[待真实参数运行后填写结论]`，有效模式下措辞改为不超出数据（如不再断言“迁入是最大风险源”）。
4. **热力图**：`pcolormesh(nearest)` 之上补 `set_xlim/set_ylim`，坐标轴下界不再为负。
5. **`.gitignore`** 增加 `outputs/`、`*.pptx`、`build_ppt.py`、`tests/test_ppt_manifest.py`（PPT 相关文件仅本地保留不入库），并在 `tests/test_params_and_pipeline.py` 使用 `pytest.importorskip("build_ppt")` 保证组员克隆仓库后无 `build_ppt.py` 也能顺利跑通测试；`model.py` 新增 `DEFAULT_GRID_STEP`、`MANIFEST_NAME`、`params_sha256` 作为共享定义。
6. 新增 `tests/test_ppt_manifest.py`（7 项，移除测试中的真实姓名/校名/班级字面量）；`.venv/bin/pytest` 共 **257 项通过**。

---

## 会话 7（2026-12-06：文献检索补全 `params.csv` 与全流程实测出图）

1. **权威文献参数核对并填入 `params.csv`**（全部源自 NCBI PMC 开放获取原文表及同行评审论文，零编造）：
   - `F = 2.45 [1.80, 3.15]`：Boone et al. (2019, *Front. Vet. Sci.*, PMC6676151) Table 1（1.4 胎/年 × 3.5 只/胎 × 0.5 雌）；Nutter et al. (2004, *JAVMA*)。
   - `g0 = 0.25 [0.15, 0.40]`：Boone et al. (2019) Table 1（低密度幼猫死亡率 75%，即存活率 0.25）；Nutter et al. (2004)。
   - `p_A = 0.76 [0.56, 0.88]`：Danner et al. (2010) 未绝育雌猫 0.759；Schmidt et al. (2007, *J. Wildl. Manage.*) 0.56–0.90。
   - `p_S = 0.90 [0.80, 0.95]`：Boone et al. (2019) Table 1（成猫年死亡率 10%，即存活率 0.90）；Schmidt et al. (2007)。
   - `Kc = 80 [50, 120]`（假设，无干预平衡点约 124 只雌猫）；`I = 0 [2, 6]`（假设，参考 Boone et al. 2019 扩散/弃养规模）；`c_a = 2.0 [1.2, 5.5]`（假设，参考 Benka et al. 2022 *JFMS* PMC9511502 Table 2 成本比 1.78–5.57）；`c_f = 20 [10, 35]`（假设）。
2. **更新测试并全流程跑通**：将缺失参数保护测试改为独立临时夹具，原仓库测试升级为校验真实 `params.csv` 完整性与来源非空；运行 `main.py` 与 `build_ppt.py` 生成 6 张高清中文图、汇总表及含真实数据的 11 页答辩 PPT，肉眼核验 6 张图均排版清晰；`.venv/bin/pytest -q` **257 项零警告通过**。


---

## 会话 8（2026-12-06：按 `alfatta/slidev-theme-mint` 主题重构答辩 PPT）

1. **完整移植 `slidev-theme-mint` 视觉体系至 `build_ppt.py`**：
   - 配色与渐变：原生 OOXML 线性渐变 `teal-500 (#14B8A6) → sky-500 (#0EA5E9)`（封面/封底 `45°` 对角渐变、内容页左右栏 `135°` 渐变）+ 纯白画布 + 极简纯黑主标题 + `#F1F5F9` 行内胶囊标签 + 极细横线表格与柔和投影浮卡。
   - 六种主题版式全覆盖：`cover`（含左侧建筑感 L 框与纯矢量三状态 TNR 仓室图）、`default`、`default-alt`、`image-left`（策略 B/C 热力图跨边浮卡）、`image-right`（帕累托前沿跨边浮卡）、`end`（薄荷渐变极简致谢页）。
   - 图表比例优化：页数扩展为 **13 页**，为超宽三联龙卷风图（`fig5`）与蒙特卡洛图（`fig6`）分配独立全宽页面，避免双全景图并排挤压；同时保持零装饰性位图（`_pics` 严格为 6 / 0），完整保留 `run_manifest.json` 哈希校验与脱敏默认占位。
2. **视觉核验与测试**：重新生成 `outputs/campus_cat_tnr_slides.pptx`，通过 macOS QuickLook 逐页导出 13 张渲染图完成肉眼排版巡检并精修第 1/4/9/13 页细节；`.venv/bin/pytest -q` **257 项全部通过**。


---

## 会话 9（2026-12-06：调研开源 PPT 动效工具并为答辩 PPT 注入原生 OOXML 动效）

1. **开源工具调研与选型**：检索 GitHub 开源 PPT 动效生态，重点评估并参照高星项目 **`hugohe3/ppt-master`**（MIT，原生 PowerPoint 16 OOXML 48 种转场 + 203 种对象动画引擎），同时对比 `jeertmans/manim-slides`、`caseyh-peach/AnimatedPowerPointCreator` 与 `singerla/pptx-automizer`。
2. **原生 OOXML 动效集成至 `build_ppt.py`**：
   - 新增零外部依赖的页间转场与分节拍同步入场引擎（支持 `--anim-mode auto|click|none`）：
     - **页间转场**：封面→目录采用 `reveal`（带 MCE `fade` 回退），章节切换（第 6/8/10/12 页）采用左推 `push`，章内连续页与封底采用克制 `fade`。
     - **对象入场**：静态保留渐变边栏、页眉与页脚锚点；图表/卡片/公式/KPI 按逻辑单元同步运动（`ascend` 浮入、`fade` 淡入、封底虚线 `wipe` 擦除），默认 `auto` 模式翻页后 1 秒内优雅错峰展开。
3. **严格校验与回归测试**：使用 `hugohe3/ppt-master` 自带的 `validate_pptx_transition_package` 与 `validate_pptx_animation_package(require_supported_effects=True)` 对 `auto`/`click`/`none` 三种产物零报错通过；在 `tests/test_ppt_manifest.py` 新增 `test_ppt_animations_and_transitions_modes` 测试，`.venv/bin/pytest -q` 全量通过。
