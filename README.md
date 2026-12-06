# pcb-fault-gym

**硬件排障训练营：基于嘉立创EDA `.eprj3` 的可控故障注入、多解等价判卷、一人一卷防抄与多模型难度标定系统。**

面向高校电子实验课、电赛培训、硬件面试与新手自测：输入一块健康的 `.eprj3` 工程，自动注入高隐蔽性的真实硬件故障并生成防抄袭变体考卷；学习者在嘉立创EDA 中排查修复后，系统基于网表图同构与参数规则自动完成多解判卷，并由 AI 提供分级提示与知识点讲解。

## 核心工程目标

1. **高隐蔽性故障库（≥ 12 类）**：覆盖典型真实硬件坑（分压反馈阻值错致输出电压超标、TX/RX 接反、I²C 漏上拉、LDO 引脚序错、启动引脚错配、晶振负载电容不匹配、LED 极性反等），每类标注知识点与难度，统计 **ERC/DRC 无法直接查出的隐蔽率**，并附网表变化与定量计算证明（如输出电压从 3.3V 漂移至 5.1V）。
2. **多解等价自动判卷（准确率 100%）**：
   - 精准区分“全修好 / 只修一半 / 修错并引入新 Bug”三种答卷；
   - 支持**等价修法**判对（如换用其他合理阻值组合、用网络标签替代飞线等）。
3. **一人一卷防抄袭**：为不同学习者生成难度一致、故障组合不同的考卷，并同步扰动位号、网络名与局部布局，防止通过与原开源工程直接 `diff` 作弊。
4. **AI 双重角色（助教 + 虚拟考生）**：
   - 教学侧：提供三级渐进提示（不直接剧透答案）与故障原理解析；
   - 评测侧：让多家厂商大模型作为“虚拟考生”解题，以模型解题率标定题目难度系数。

## 路线图

- [x] 接入 `eda-core` 共享底座（CLI 封装、网表比对与图同构引擎、多模型适配层）
- [x] MVP：以 555 呼吸灯板为底板，完成 3 类典型故障注入 + 4 种答卷自动判卷演示
- [x] 扩充至 ≥ 12 类故障库 + 一人一卷防抄扰动器 + 自动重开/ERC/DRC 健壮性校验
- [ ] 多模型真实厂商标定实验与 ≥ 3 个可运行完整验收样例

## MVP 实测结果（真实 555 呼吸灯板 + lceda-pro 4.1.126）

| 项目 | 结果 |
| :--- | :--- |
| 底板 | `呼吸灯板-555.eprj3` 只读副本（26 器件 / 22 网络 / 72 连通引脚），原始工程 **18 个文件 SHA-256 全部未变** |
| 故障注入 | 3 类全部注入成功，`waitForPersistReady` + `waitForAllDocsConsistent` 双屏障均落定 |
| 重开健壮性 | 关闭会话后从磁盘重新打开：`state=ready`，26 器件，重开网表与注入态 **F1 = 1.0**（0 缺失 / 0 多余连接） |
| 只多出预期故障 | 重开工程与本题健康基线相比，增量与计划故障逐项一致（缺失/多余连接 + 阻值变化集合完全相等） |
| **ERC 隐蔽率** | **3/3 = 100%**，逐故障前后 ERC 违规多重集（severity:rule 计数）完全一致，未新增任何条目 |
| 判卷准确率 | **4/4 = 100%**（全修 100 / 等价修法 100 / 半修 60 / 修错+新 Bug 0 并点名 10 处新缺陷） |

### 三类故障与定量证明

| 故障 | 注入手段 | 网表证明 | 定量影响 | ERC |
| :--- | :--- | :--- | :--- | :--- |
| `PFG-R-VALUE` 定时电阻篡改 | 用**真实器件替换** R2（100 kΩ → 220 kΩ，立创 0402WGF2203TCE） | 仅 1 处 value diff，连通性不变 | THR 结点 RC（跨 C1 1 µF）由 100 ms → 220 ms；呼吸周期 ×2.20、频率 ×0.45（−54.5%） | 静默 |
| `PFG-POLARITY` 极性反接 | D2 旋转 180° | D2.1/D2.2 在 `SYS` 与 `LEDN` 间互换（7+7 引脚对） | 正向电流 (5−2)/1 kΩ = 3.00 mA → 反偏 ≈ 0 mA | 静默 |
| `PFG-OPEN-NODE` 关键结点隐蔽断线 | 把 THR 的 2 条线组改名为 `THR_FB` | 缺失 **6** 引脚对，无引脚悬空 | 555 TRIG/THRES 与定时电容失联，振荡停摆 | 静默 |

> **隐蔽性定义严格**：本项目判定的“查不出来”指**不新增任何 ERC 条目**，而非仅“无 error”。
> 这一点是实测出来的：若只改 `Value` 文本而不换器件，编辑器 ERC 会报 `ATTRMATCHCODE`（符号库值
> 与属性不一致），因此故障 1 的实现是**真实器件替换**（`sch_SourcePrimitiveComponent.replace`），
> 换完 ERC 多重集与健康板完全一致。

## 555 呼吸灯板体验考卷（无剧透挑战）

想直接体验「ERC 零新增、焊出来却不工作」的隐蔽故障？可直接下载已打包好的纯原理图体验卷：

- 下载链接：[`challenges/challenge-555-3faults.zip`](challenges/challenge-555-3faults.zip)（仅 76 KB，解压后用嘉立创EDA专业版打开 `challenge-555-v1.eprj3` → `Schematic1`）
- 考卷特性：内藏 **3 处高隐蔽故障**（阻值错配 / 极性反接 / 静默反馈断链），经实机 ERC 校验比健康原板**新增 0 条 Warning/Error**；已移除原 PCB/拼板文件（`--strip-pcb`），杜绝靠「更新 PCB」比对作弊，也不含标准答案文件。
- 欢迎在 [GitHub Issues](https://github.com/For-Zer/pcb-fault-gym/issues/new?template=trial_feedback.md) 提交你的排查结论或提交希望加入的新题型建议。

## 快速开始

```powershell
# 列出故障库
python -m pcb_fault_gym faults

# 生成一份考题工程 + 标准答案（自动复制底板，原始工程只读；--strip-pcb 生成纯原理图防比对考卷）
python -m pcb_fault_gym inject --paper my-paper-001 --seed 7 --strip-pcb
#   → C:/Users/Admin/Documents/LCEDA-Pro/projects/pcb-fault-gym-work/my-paper-001/
#   → answer_key.json（标准答案 + 干扰记录 + 验证证据）、build_report.json

# 判卷：接受 .eprj3 工程/目录，或导出的网表 JSON
python -m pcb_fault_gym grade --answer-key output/answer_key.json --submission <学生提交工程>

# 一键跑完 MVP：注入 3 故障 + 4 份答卷批改 + 落盘报告
python -m pcb_fault_gym demo --out output/demo
#   → output/demo/demo_report.json、answer_key.json、sheets/<答卷>/grade_report.json
```

### 故障库（12 类，全部实测 ERC 静默）

| fault id | 类别 | 说明 |
| :--- | :--- | :--- |
| `PFG-R-VALUE` | value-tamper | 555 定时电阻阻值篡改（RC 周期 ×2.2） |
| `PFG-C-VALUE` | value-tamper | 定时电容容值缩一个数量级（RC 周期 ÷10） |
| `PFG-LED-CURRENT` | value-tamper | LED 限流电阻偏离设计值（正向电流 3.00 → 0.59 mA） |
| `PFG-POLARITY` | polarity | 有极性器件整体旋转 180° |
| `PFG-PIN-SWAP` | polarity | 有极性器件**不旋转**、仅引脚网络对调（丝印看起来仍正确） |
| `PFG-OPEN-NODE` | open | 关键定时节点被静默拆成两个同形子网 |
| `PFG-BIAS-OPEN` | open | 偏置电阻被孤立成两脚孤岛，偏置通路断开 |
| `PFG-NET-MISWIRE` | miswire | 状态引脚被错接到常开电源轨 |
| `PFG-DECOUP-MISWIRE` | miswire | 去耦电容接地端被挪到信号网（附容抗表） |
| `PFG-RC-MISMATCH` | miswire | 定时网络错接（**所有印字值都正确**，只有拓扑错） |
| `PFG-SIGNAL-SWAP` | miswire | 两条关键信号交叉错接 |
| `PFG-HIDDEN-SHORT` | short | 两条网络被合并成一条（电路**更**连通，故 ERC 全静默） |

在真实 `呼吸灯板-555` 副本上逐故障建卷实测：**12/12 适用，ERC 违规多重集与健康板完全一致（172 条，
逐规则计数相同），隐蔽率 100%**。

### 一人一卷防抄袭

```powershell
python -m pcb_fault_gym inject --paper pfg-S001 --student-id S001 --obfuscate `
  --faults-from-student --seed 42
#   → 位号与非电源/地网络名重映射；answer_key.json 记 obfuscation_map（含正/反向映射表）
```

- 学生拿原开源工程直接 `diff` 无法定位故障：位号与逻辑网名都换了，仅保留电源/地网名以便可读性。
- 扰动**构造上得分中性**：判分按「同网引脚对」比对、忽略网络名，且代码会把扰动计划在内存中重放并用
  `is_topologically_equivalent` 实测证明拓扑未变（555 板：改 26 个位号 + 17 个网名，131 个同网引脚对不变）。
- 故障自身涉及的器件/网络会被排除在重命名之外，否则注入器找不到目标。
- 等难度采样：`--faults-from-student` 让不同学生拿到不同故障组合，且禁止同一份卷内难度档/类别重复，
  难度总和对齐。

### 三级渐进提示与难度标定

```powershell
python -m pcb_fault_gym coach --out output/coach
#   → output/coach/hints.json（12 故障 × 3 级，逐级泄露审计）

python -m pcb_fault_gym calibrate --answer-key output/answer_key.json `
  --models '[{"provider":"...","model":"...","base_url":"...","api_key_env":"MY_KEY"}]' `
  --out output/calibration
#   → output/calibration/calibration.json + calibration.md（difficulty_index = 1 - solve_rate）
```

提示分级是**硬规则**而非文案约定：L1 只讲症状与「该测什么」，L2 收到模块/网络，L3 才点名器件与定量排查法。
`audit_hint` 会逐条重读生成文本并报出越级泄露的标识符，`build_hint_set` 把审计结论写进产物；实测 36/36 无泄露。

难度**实测**而非主观标注：把考卷网表 + BOM（不含标准答案）交给多个模型定位故障，按
`difficulty_index = 1 - solve_rate` 计算；只有命中答案键归属到该故障的器件才算解出，乱报不相关器件得 0 分。
模型通过 `eda_core.eval.BenchmarkRunner` 调度，`ModelConfig` 只写环境变量名，**不硬编码任何 API Key**。

### 临时考卷清理

集成测试会在编辑器工程根目录的 `pcb-fault-gym-work/` 下建真实考卷工程，因此 `tests/conftest.py` 带与另两仓
同规格的护栏：名字必须带 `pfg-e2e`/`pfg-test-`/`pfg-cal-`/`pfg-obf-` 前缀，且必须是工作目录的**直接子目录**，
另有保护名单（`pfg-demo`/`pfg-verify` 永不删除）；会话级 sweep 作为兜底，测试中途失败也不会留垃圾。

### 答案与判卷语义

- `answer_key.json` 同时给出**标准答案网表**、每个故障的**可执行修复配方**（声明式 op 列表）、
  逐故障期望引脚–网络关系、以及阻值容差带（默认 ±10%）。
- 判卷按**故障维度**独立评分：连通性（引脚是否落回同一导体，**忽略网络名**）+ 参数（是否落在容差带内），
  两者都过才给分，因此“改了阻值但没接通”“接通了但阻值错”都能被精确区分。
- **等价修法**：换用容差带内的其他真实器件、把整条网络改名、用网络标签连通、互换引脚网络接线，
  均可拿满分；`equivalent_repair` 标记会记录哪些满分是通过等价路径达到的。
- **新缺陷**：先扣除标准答案已解释的差异，剩余差异按项扣分并在报告中点名具体引脚/器件。

## 共享底座接入

本项目复用 `eda-core`（本地同级目录 `../eda-core`）的以下能力，开发期为可编辑依赖：

| 用途 | 来源 |
| :--- | :--- |
| `.eprj3` 无头打开、网表导出（判卷真值） | `eda_core.netlist.export_netlist_from_project` |
| 标准化网表模型与引脚–网络对 **F1** | `eda_core.netlist.NetlistGraph` / `compare_pin_net_pairs` |
| **等价修法判对**（网络标签改写、等效阻值组合） | `eda_core.netlist.is_topologically_equivalent` + `component_diffs` |
| Source API 写入与落盘屏障、会话销毁 | `eda_core.cli.EdaCliClient` |
| 虚拟考生难度标定 | `eda_core.eval.BenchmarkRunner` |

安装：

```powershell
cd e:\geminiworker\eda-core; python -m pip install -e ".[dev]"
cd e:\geminiworker\pcb-fault-gym; python -m pip install -e ".[dev]"
```

## 测试

```powershell
python -m pytest                    # 全部（含真实编辑器端到端，约 10 分钟）
python -m pytest -m "not integration"   # 仅离线单元测试
```

`tests/data/` 存的是从真实 `呼吸灯板-555` 工程导出并提交的网表夹具，因此离线单元测试不需要编辑器，
也不会碰用户工程。

## 开源协议

MIT License
