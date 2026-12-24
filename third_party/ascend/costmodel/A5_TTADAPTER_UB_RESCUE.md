# 3.3 A5 全部配置 UB 溢出后的双 IR 绝对峰值建模与自动寻优

Ascend 950PR · 设计与验收说明

**原始配置有一条能够正常执行，就沿用原来的寻优流程。全部原始配置都因 UB 超限失败时，TA 才取原有 tiling 与三类编译特性的默认档位做笛卡尔积，用规划前 HIVM 和同一次编译的 TTAdapter 估算 UB，用 TTIR 预测耗时。默认全量送编，成功的候选由原有 do_bench 测速。** 不需要在算子中设置 costmodel 策略。20% 为待验证的误差目标。

## 3.3.1 触发与数据流

```mermaid
flowchart TD
    A["原始配置，保留用户的常规寻优流程"] --> B{"是否全部确认 UB overflow"}
    B -->|否| C["正常执行或保留原始错误"]
    B -->|是| D["收集同次编译的 TTAdapter、规划前 HIVM 和容量"]
    D --> E["原 tiling × MultiBuffer × CV Pipeline × VF Fusion"]
    E --> F["按 tiling 选择匹配的原始记录"]
    F --> G["模拟缓冲区、流水、多缓冲和融合变化"]
    G --> H["按作用域排布，对齐并取最高结束偏移"]
    H --> I["记录预测字节、硬件容量和超限标记"]
    I --> J["按 tiling 生成性能 TTIR，按模型可识别的参数组合评分"]
    J --> K["候选比例默认为 100%，全部送入原有编译流程"]
    K --> L["编译成功的候选交给 do_bench"]
    L --> M["缓存并执行最佳配置"]
```

- 仅 A5 的 `autotune` 和 `max_autotune` 启用这条路径。单配置直跑、多配置批量编译和失败缓存均按真实失败原因判定。普通编译错误和无有效计时不触发扩增。
- 原始池沿用已有的 `early_config_prune` 和 `perf_model`。仅在该池全员确认溢出后扩增一轮。原先显式设置的三类编译参数不限制扩增档位。无有效测速时报告失败，不递归扩增。
- 默认策略为 `{"enable_ub": True, "enable_perf": True, "top_k": 1.0}`。当前精度验证阶段只打 UB 超限标记，不按它剪枝。性能模型默认评分且保留 100% 候选。显式关闭任一模型仍扩增，`costmodel=False` 跳过两种预测。
- A5 以编译器报告的有效容量为准。历史样本 `requires 3167232 bits while 2031616 bits available` 对应需求量 395,904 B、容量 253,952 B。两者相差 141,952 B。失败需求和成功分配峰值分列。

## 3.3.2 独立的默认扩增搜索空间

**组合规则为每组原始 tiling 直接乘以下三类默认档位。** 不按原先的编译参数锁定、保留、排序、挑选或缩小档位，不按算子类型选取子集。原始编译参数只用于解释首次失败。输入、tiling、grid 和非本次搜索维度的调用语义保持一致。相同 tiling 仅因原三类选项不同而重复时共用同一个候选集合。

### 3.3.2.1 MultiBuffer 多缓冲

| 参数 | 默认档位 | 组合方式 |
|---|---|---|
| `num_stages` 与 `multibuffer` | (1, False)、(2, True)、(3, True) | 3 个自动请求。2、3 均为打开自动多缓冲，不能推断实际副本数为 2、3 |
| `multibuffer_mode` | gm、l1、l0c、ub 四层各 1 / 2 | 16 个显式请求。四层全部填写，multibuffer=True，num_stages=None |

自动和显式为互斥的两种接口形式，合计 19 档。旧版 limit 参数不单独展开。GM workspace 由编译器联动，GM、L1、L0C 的字节不能直接累加到 UB。

### 3.3.2.2 CV Pipeline 流水

| 参数 | 默认档位 | 影响位置 |
|---|---|---|
| `enable_dynamic_cv_pipeline` | False / True | TA，关闭时只有一种无槽位请求 |
| `buf_slot_num_of_veccore` | 1 / 2 / 3 | TA 核内 |
| `buf_slot_num_of_crosscore` | 1 / 2 / 3 | TA 跨核 |
| `buf_slot_num_of_gm` | 1 / 2 / 3 | TA GM 加载 |
| `enable_outer_main_loop` | False / True | TA 外层循环 |
| `enable_preload` | False / True | NPUIR 预取，两个流水分支均组合 |

TA 侧关闭 1 档，开启 3×3×3×2=54 档，合计 55 种结构。乘以预取后为 110 档。mixed、同步、balance、workspace 遵循 TA 与后端联动，不将未下发的 tile_mix 作为搜索维度。若 TA 回退，记录真实路径。不依据旧参数或 GM 请求值预删任何组合，候选数与实际生效的不同 IR 数分别统计。

### 3.3.2.3 VF Fusion 融合

| 参数 | 默认档位 | 说明 |
|---|---|---|
| `vf_fusion_mode` | max-parallel、ub-aware-op、all-op | 3 个明确请求。缺省不重复计入 |
| `vf_merge_level` | 沿用 TA 编译路径的有效值 | 历史公开接口 0/1 均被下发成 1，故不乘以 2。切换 fusion mode 与切换 merge level 独立记录 |

### 3.3.2.4 候选总数与示例

一组 tiling 产生 **19 × 110 × 3 = 6,270** 个逻辑请求。N 组独立 tiling 产生 6,270N 个请求。请求数不等于实际编译次数。既不按历史误差调权，也不预选某些“优先档”。同一 TA 结构下 19×2×3=114 个后端请求共用结构分析。

以固定 tiling 为例，直接枚举当前生成器并分别按两个模型的输入分组，得到下表。分组用于复用计算，不会删除编译请求。

| 统计对象 | 数量 | 计算依据 |
|---|---:|---|
| 扩增配置 | 6,270 | 19 种多缓冲请求 × 110 种流水及预取请求 × 3 档 VF |
| UB 模型输入 | 最多 660 | 55 种 TA 结构 × 2 种 UB 份数 × 2 档预取 × 3 档 VF。自动 2/3 按同一份数处理，显式 GM、L1、L0C 不单独计入 UB |
| TTIR 评分参数串 | 140 | 流水关闭 1 种加三种槽数的 27 种组合，乘以自动 3 种和显式 GM 2 种。固定其他选项，外层循环、预取和 VF 未单独编码 |

上述数量不代表真实有效档位数、不同预测值数量或编译成功数。即使不同配置给出相同估计，也可能生成不同的二进制。

| 算子名 | tiling 参数配置 | multibuffer 配置 | cv_pipeline 配置 | VF 融合配置 |
|---|---|---|---|---|
| Top-K 示例 | BLOCK_SIZE_Q=64，BLOCK_SIZE_K=256 | gm=1，l1=1，l0c=1，ub=2，num_stages=None | dynamic=True，核内=2，跨核=1，GM=1，outer=False，preload=False | ub-aware-op |

示例只展示请求，实际流水是否生效由该次编译决定。

## 3.3.3 建模阶段与算法

### 3.3.3.1 两份 IR 各自负责什么

原始 A5 寻优启用 UB 时，[采集模块](../backend/ub_capture.py) 通过后端已有的帮助信息检查打印选项。在同次编译中临时打印 PlanMemory 输入，按模块、UB 分配、对应溢出诊断及重试迹象筛选。只接受同一输出流中紧接溢出证据的本地快照。编译器拒绝提供足够证据时保留未知。成功请求不将快照写入寻优结果。打印和关闭编译器内部并行可能增加原始候选开销，需在 A5 冷缓存对照测量。

[规划前解析](ub/preplan.py) 读取设备规格、显式 UB 分配、对齐、视图、循环携带关系、搬运和多缓冲标记。每个函数单独规划。混合核仅有一种有效 DynamicCV 状态时，每组 tiling 最多补转一次相反状态的 TTAdapter。关闭转开启固定为核内 2、跨核 2、GM 1、外循环关闭。开启转关闭使用静态路径。沿用原始后端选项，转换停在 TTAdapter，不补编 NPUIR。已有两种状态、非混合核、UB 关闭、缺失可用双 IR 时不补转。补转失败或实际回退不会重试。

### 3.3.3.2 组合模拟及边界

[联合模拟](ub/dual_ir.py) 先选同组中 CV 结构、VF、搬运设置最接近的可解析原始记录。同档基线给出的峰值不一致时返回未知。保留实际选中的基线编号，不拼接不同尝试。原始失败的 requires 仅供故障诊断，修改它不会改变预测。

| 特性 | 首版可模拟的变化 | 不能可靠推断的情况 |
|---|---|---|
| CV 流水 | 核内按两份 IR 的选择链和分配组匹配，重建槽数及存活区间。跨核以对应的紧耦合 ID 和已观测份数为依据。 | 相反流水状态的转换或对象映射失败、外循环重排、GM 槽改变、缺失选择链、紧耦合槽与实际份数不符。 |
| VF | 原档保留实际 VF 边界。max-parallel 切至 ub-aware-op 仅对来源唯一、单消费者、无写回且 VF 读写链可证的线性逐元素中间量做消除估计。 | all-op 在当前源码会跳过融合 Pass。切换到该档时，若需拆分现有 VF 且无法重建中间量则为未知。尚未复刻后端分组搜索。 |
| 多缓冲与预取 | 使用实际标记。未开多缓冲的原始记录对支持的循环 DMA 做副本推断。预取与普通复制共享同一目标时取两者需要的较大份数。已展开的流水槽不再翻倍。 | 非搬运对象标记来源不清、标记份数与原始档位冲突。GM/L1/L0C 不直接计入 UB，其间接影响还需验证。 |

跨路径结果用 `alternate_cv_projection` 标识。根据辅助 IR 的显式 UB 选择链和紧耦合标记模拟槽数，匹配的旧对象会被替换。新槽暂按整个原规划区间预留，找不到同源对象时可能高估。反向切换将已识别的槽收敛到一份载荷。只对支持的单规划范围估算，不把辅助 IR 当作另一份真实后端布局。

### 3.3.3.3 内存排布

同一份对象清单一次性应用组合参数，移除的对象不再参与后续模拟。按别名合并生命周期、取最大份数，使用设备对齐和显式对齐的公倍数。[PlanLite](ub/memory_planner.py) 先检查顺排，能放下时保留顺排，否则尝试不同顺序的冲突区间排布。最终取各函数最高结束偏移的最大值。等于容量仍为预算内。此排布仅为模型估计，无法证明实际地址复用。

```text
候选 UB 峰值 = max(各作用域内每个物理副本的模拟起始偏移 + 对齐后字节数)
预测超限 = 候选 UB 峰值 > available_B
```

### 3.3.3.4 性能评分与观察方式

每个 tiling 单独生成一次用于评分的 TTIR，按 [性能模型参数](../backend/runtime/costmodel_runtime.py) 复用相同输入的分数。当前 TTIR 评分没有单独编码 VF 档位、预取、外层主循环或显式 UB 份数。不同的编译请求可能获得相同分数。缺分记为未知，保留测速资格。

| 查看位置 | 观察内容 |
|---|---|
| `tuner.ub_rescue_stats` | 辅助前端调用 adapter_calls、补转失败 adapter_failures、实际路径不符 adapter_route_mismatch、跨路径预测 alternate_predictions、逻辑候选数 candidates、预测超限 predicted_over、未知 unknown、首轮保留 retained、评分请求 score_calls、有效分数覆盖 scored、有效测速 benchmarked |
| `tuner.ub_rescue_results[config]` | 候选和基线编号 candidate_id、baseline_id，原因 reason，绝对预测 predicted_bytes（兼容字段 direct_bytes 同值）、容量 capacity_bytes、预测超限 predicted_over、预测耗时 predicted_us 和尝试标记 attempted |
| `tuner.configs_timings` 与 `best_config` | 成功测速的实测结果与最终选中配置 |

默认每批最多 64 项，保持枚举顺序。调低比例时可用 `prune_configs_by={"costmodel": {"top_k": 0.5}}`。浮点数表示有效评分候选比例，整数表示数量。相同模型输入的候选成组保留，缺分候选也进入首轮。首轮没有有效测速时再尝试其他候选。

## 3.3.4 验收与交付边界

1. 用 A5 的 Q4 CV、VV、CC 检查正常成功、部分溢出、全溢出、混合错误、单配置、失败缓存、并行编译和两个寻优入口。正常输入只测快照采集开销，不应为救援重跑前端或后端。
2. 先冻结预测，再用独立编译缓存对同一 tiling 的候选取真值，包括预测超限的候选。保存请求、最终下发值、是否回退、模型各项、UB 需求量和容量。不得用目标候选的真实编译结果修正其预测。
3. 对正值真值 U，逐条计算 `abs(P-U)/U`。成功峰值与失败需求量分开报覆盖率、20% 达标率、最大误差和 P95。未知、无真值与基线自身不进入精度命中数。
4. 按算子、tiling 和每一档报告溢出召回率、误判数、漏判数、模拟剪枝是否会丢失最后一个可行配置、全量有解组的救援成功率。成功候选还要校验数值正确性。
5. 默认全量调优可能尝试每个 tiling 的 6,270 个请求。分别记录前端生成次数、后端调用数、有效测速数和墙钟，不能将评分复用当作后端编译节省。

代码导航见 [TA 寻优](../backend/runtime/autotuner.py)、[编译器](../backend/compiler.py)、[UB 诊断](../backend/ub_recovery.py) 和 [TTAdapter 模型](ub/adapter.py)。

### 3.3.4.1 黄区离线回放

从同一次原始编译中单独保存 TTAdapter 和本地 PlanMemory 输入模块。成功基线可用于离线建模验证，运行时救援仍只接受明确溢出。原始 IR、对象表和任何带地址的日志留黄区。使用新目录，不覆盖历史预测。

在 TA 根目录执行以下命令。对照组省略 alternate。补转组增加 alternate，字段为 ttadapter（辅助 IR 的相对路径）、options（原始后端档位及相反流水状态，开启态固定 221 且 outer=False）和 effective_dynamic（实际布尔值）。冻结时校验请求并记录辅助 IR 摘要。只读取原始配置对应的一份规划前模块。manifest.json 中的路径相对清单所在目录。配置以实际生效参数为准，示例只展示 CV1 B000。容量必须填本次诊断或目标硬件给出的可用字节数。

```json
{
  "id": "B000", "target": "Ascend950PR_9579", "capacity_B": 253952,
  "ttadapter": "original.ttadapter.mlir", "preplan": "original.local-before-plan.mlir",
  "options": {"num_stages": 1, "multibuffer": false, "enable_dynamic_cv_pipeline": false, "enable_preload": false}
}
```

```bash
SHA256=$(python -m third_party.ascend.costmodel.ub.replay freeze manifest.json requests.json out-new --trace)
echo "$SHA256"
# 留存上一步输出的 SHA256，在独立编译或打开真值表前冻结。
python -m third_party.ascend.costmodel.ub.replay evaluate out-new truth.csv "$SHA256"
```

- requests.json 为包含原始记录的数组，每行有 id 和 options，原始 ID 与参数须与清单一致。可沿用 CV1 joint72 的 73 行请求。单特性 133 行须把各档补齐成独立的完整请求，按 M、C、V 分组。不同原始方向分目录回放。
- truth.csv 每个 ID 一行，字段为 `id,status,fallback,effective_ok,effective_options,evidence_id,capacity_B,actual_or_required_B`。只有数值正确的 success 或明确的 overflow、有证据、无回退、有效配置与容量一致的结果参与配对。fallback 填 no，effective_ok 填 yes 才计入。错误、回退和未配对行保留。
- 输出 frozen.json、objects.private.json、comparison.csv 和 summary.json。基线单列，不进入汇总。溢出召回分母包含有真值但模型未知的配置。报告中另列未配对数量，不把成功真值与溢出需求混成一类。
- 对真实溢出路径还要从 tuner 日志确认采集成功，离线手工输入不能替代端到端验证。
