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


