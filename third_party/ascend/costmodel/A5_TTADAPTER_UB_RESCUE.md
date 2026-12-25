# A5 UB 建模方案与自动寻优

Ascend 950PR · 运行时设计与离线验证

**原始配置有一条能够正常执行，就沿用原来的寻优流程。全部原始配置都因 UB 超限失败时，TA 才取原有 tiling 与三类编译特性的默认档位做笛卡尔积，用规划前 HIVM 和同一次编译的 TTAdapter 估算 UB，用 TTIR 预测耗时。默认只送编有明确预测且不超过容量的扩增候选，成功的候选由原有 do_bench 测速。** 不需要在算子中设置 costmodel 策略。20% 为离线精度目标。运行时可用同布局的 VF 重放结果筛选候选。VfSimulator 指令检查只用于离线分析。详见 [VF 融合建模原理与示例](A5_VF_UB_MODEL.md)。

## 1. 触发与数据流

```mermaid
flowchart TD
    A["原始配置，保留用户的常规寻优流程"] --> B{"是否全部确认 UB overflow"}
    B -->|否| C["正常执行或保留原始错误"]
    B -->|是| D["采集 TTAdapter、规划前 HIVM、容量及可用的 VF 前快照"]
    D --> P["按每组最小 requires − available 升序排列，取下一组 tiling"]
    P --> E["当前 tiling × MultiBuffer × CV Pipeline × VF Fusion"]
    E --> F["按 55 种 CV 请求复用或生成 TTAdapter，分别对照原始双 IR"]
    F --> G["模拟缓冲区、流水、多缓冲和融合变化"]
    G --> H["按作用域排布，对齐并取最高结束偏移"]
    H --> I["记录预测字节、硬件容量和超限标记"]
    I --> U{"存在预测值不超过容量的候选"}
    U -->|否| Q
    U -->|是| J["验证静态等价性，仅预算内的独立代表进入可选性能评分"]
    J --> K["继续限制 NPUIR 的 UB 回退，送编预算内候选"]
    K --> L["编译成功的候选交给 do_bench"]
    L -->|首轮无有效计时且有后备项| O["只尝试本组预算内的性能后备项"]
    O --> N
    L -->|首轮有结果或无后备项| N{"本组有有效计时"}
    N -->|是| M["缓存本组实测最优项，按胜出配置正式执行"]
    N -->|否| Q{"还有未尝试的 tiling"}
    Q -->|是| P
    Q -->|否| R["报告没有可用配置"]
```

- 仅 A5 的 `autotune` 和 `max_autotune` 启用这条路径。单配置直跑、多配置批量编译和失败缓存均按真实失败原因判定。普通编译错误和无有效计时不触发扩增。
- 原始池沿用已有的 `early_config_prune` 和 `perf_model`。仅在该池全员确认溢出后逐组扩增。原先显式设置的三类编译参数不限制扩增档位。首轮和性能后备项均无有效计时才尝试下一组，全部耗尽后报告失败，不递归扩增。
- 默认策略为 `{"enable_ub": True, "enable_perf": True, "top_k": 1.0}`。UB 先筛选，性能候选比例只作用于通过 UB 筛选的集合。显式关闭 UB 时跳过该筛选及两轮试编译的 tuning mode。两种模型的开关独立于触发判定。关闭 UB 后，原生回退可能掩盖原始溢出。若仍满足触发条件，`costmodel=False` 跳过两种预测。
- A5 以编译器报告的有效容量为准。历史样本 `requires 3167232 bits while 2031616 bits available` 对应需求量 395,904 B、容量 253,952 B。两者相差 141,952 B。失败需求和成功分配峰值分列。

### 1.1 与 NPUIR 回退机制的边界

| 阶段 | NPUIR 行为 | TA 行为 |
|---|---|---|
| 原始池试编译 | A5 的 bishengir-compile 支持时下发 `--enable-tuning-mode=true`，让原始 UB 溢出返回调优器 | 采集规划前 IR、可用的 VF 前快照和首次 UB 报错。单条、串行、多线程均以实际进入测试的原始配置为准。与常规编译隔离缓存 |
| 判定是否扩增 | 不再逐条关闭特性重试 | 只有全部记录都有明确的 UB 溢出字节诊断才扩增。混入普通错误、已有成功或仅测速失败均不触发 |
| 扩增建模 | 最多补至 TTAdapter，不调用候选 NPUIR | 记录全部预测。开启 UB 时，预测超限、容量冲突及未知均不送编。预算内为空就切换下一 tiling |
| 预算内候选试编译和测速 | 继续下发 `--enable-tuning-mode=true`，限制原生 UB 回退，不重复采集规划前 IR | 编译失败直接淘汰，不能换档后参加 do_bench。该组无有效计时时尝试下一 tiling，不递归扩增 |
| 最优配置执行及后续缓存命中 | 退出调优模式，按胜出配置执行。正常 JIT 缓存未命中时可能重新编译 | 不携带试编译标记。首轮只剩一个原始配置时，其首次直接执行也承担原始试编译 |

两轮试编译使用各自的内部标记 `ascend_ub_trial=original/expanded`，与正式执行的编译缓存隔离。调优结束或异常退出时清除上下文。

TA 的 autotune 和 max_autotune 共用 AutoTilingTuner。未发现名为 fine_tune 的单独入口。常规 JIT、非 A5 和不经过该调优器的调用不自动扩增。DynamicCV 的前端结构回退保持不变。预算内预测不是 PlanMemory 成功的保证，仍可能存在 VF 分组和内存排布误差。

**编译器依赖。** 本仓锁定的 AscendNPU-IR 4dae2d0 在 RegBase 的 `getEnableTuningMode()` 分支把尝试次数设为 1，但 max-parallel 溢出路径会在最后一次尝试清空诊断。若实测丢失 requires，请将[配套补丁](../patch/ascend-npu-ir-4dae2d0-a5-tuning-overflow.patch)应用到对应 NPUIR 源码并重建实际使用的 bishengir-compile。补丁只作用于 Triton 且开启 tuning mode 的 UB 错误，不改变正常模式。仅安装 TA wheel 不能修复外部编译器。若编译器帮助未提供该开关，原始配置阶段会告警并保留原生行为。扩增阶段拒绝按未隔离的编译结果测速。缺少诊断时不会把普通错误推断为 UB 溢出。

## 2. 调度结构与请求复用

**组合规则为每组原始 tiling 直接乘以下三类默认档位。** 不按原先的编译参数锁定、保留、排序、挑选或缩小档位，不按算子类型选取子集。相同 tiling 取各原始失败记录中最小的超限字节数排序，同值保持首次出现顺序。只对当前组建模和测速，首个有有效计时的组结束后不再扩增其他组，不保证跨 tiling 全局最快。输入、tiling、grid 和非本次搜索维度的调用语义保持一致。相同 tiling 仅因原三类选项不同而重复时共用同一个候选集合。

### 2.1 MultiBuffer 多缓冲

| 参数 | 默认档位 | 组合方式 |
|---|---|---|
| `num_stages` 与 `multibuffer` | (1, False)、(2, True)、(3, True) | 3 个自动请求。2、3 均为打开自动多缓冲，不能推断实际副本数为 2、3 |
| `multibuffer_mode` | gm、l1、l0c、ub 四层各 1 / 2 | 16 个显式请求。四层全部填写，multibuffer=True，num_stages=None |

自动和显式为互斥的两种接口形式，合计 19 档。旧版 limit 参数不单独展开。GM workspace 由编译器联动，GM、L1、L0C 的字节不能直接累加到 UB。

### 2.2 CV Pipeline 流水

| 参数 | 默认档位 | 影响位置 |
|---|---|---|
| `enable_dynamic_cv_pipeline` | False / True | TA，关闭时只有一种无槽位请求 |
| `buf_slot_num_of_veccore` | 1 / 2 / 3 | TA 核内 |
| `buf_slot_num_of_crosscore` | 1 / 2 / 3 | TA 跨核 |
| `buf_slot_num_of_gm` | 1 / 2 / 3 | TA GM 加载 |
| `enable_outer_main_loop` | False / True | TA 外层循环 |
| `enable_preload` | False / True | NPUIR 预取，两个流水分支均组合 |

TA 侧关闭 1 档，开启 3×3×3×2=54 档，合计 55 种结构。乘以预取后为 110 档。mixed、同步、balance、workspace 遵循 TA 与后端联动，不将未下发的 tile_mix 作为搜索维度。若 TA 回退，记录真实路径。不依据旧参数或 GM 请求值预删任何组合，候选数与实际生效的不同 IR 数分别统计。

### 2.3 VF Fusion 融合

| 参数 | 默认档位 | 说明 |
|---|---|---|
| `vf_fusion_mode` | max-parallel、ub-aware-op、all-op | 3 个明确请求。缺省不重复计入 |
| `vf_merge_level` | 沿用 TA 编译路径的有效值 | 历史公开接口 0/1 均被下发成 1，故不乘以 2。切换 fusion mode 与切换 merge level 独立记录 |

### 2.4 候选总数与示例

一组 tiling 产生 **19 × 110 × 3 = 6,270** 个逻辑请求。实际尝试 N 组 tiling 才会产生 6,270N 个请求。请求数不等于实际编译次数。既不按历史误差调权，也不预选某些“优先档”。同一 TA 结构下 19×2×3=114 个后端请求共用结构分析。

以固定 tiling 为例，直接枚举当前生成器并分别按两个模型的输入分组，得到下表。模型复用保留每个请求的记录。对于可证明静态等价的独立向量核，评分和试编译只执行代表项，其他项记录 `shared_with`。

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

## 3. 建模阶段与算法

### 3.1 两份 IR 各自负责什么

原始 A5 寻优启用 UB 时，[采集模块](../backend/ub_capture.py) 通过后端已有的帮助信息检查打印选项。在同次编译中临时打印 PlanMemory 输入及可用的 VF 融合前模块，按模块、UB 分配、对应溢出诊断及重试迹象筛选。优先关联同一输出流中紧接溢出证据的本地快照。若明确指向本地规划失败但缺少 UB 正文，满足诊断约束时可用配套工具单独重放原始失败的规划 Pass。编译器拒绝提供足够证据时保留未知。成功请求不将快照写入寻优结果。打印和关闭编译器内部并行可能增加原始候选开销，需在 A5 冷缓存对照测量。

[规划前解析](ub/preplan.py) 读取设备规格、显式 UB 分配、对齐、视图、循环携带关系、搬运和多缓冲标记。每个函数单独规划。对可解析的混合核，按流水开关、核内槽、跨核槽、GM 槽和外循环组成 55 个请求键，关闭流水时忽略槽和外循环。原始记录已提供的结构直接复用。缺失的每个请求仅生成一次 TTAdapter，复用给 114 个后端组合，转换失败同样缓存。单个标准混合核基线通常额外生成 54 份。独立向量核仅在满足静态布局核验条件时按需补转。UB 关闭或缺少可用双 IR 时跳过补转。若前端回退，需核对请求属性与实际静态结构。模型可另行重放 VF 相关的部分后端 Pass，无需逐候选执行到 PlanMemory。

### 3.2 三类特性如何共同改变缓冲区

[双 IR 模型](ub/dual_ir.py) 先按 CV 结构、VF 档位、UB 份数及预取状态选择匹配的基线。优先使用同一结构，记录基线编号，同级可用基线给出不同峰值时返回 `baseline_conflict`。同一候选的各项变化作用于同一张对象图，按每种布局重新排布。编译器报告的 `requires` 用于确认溢出、选择 tiling 和诊断，不参与绝对峰值计算。

| 特性 | 从哪里识别 | 如何估算 | 不能直接推断的情况 |
|---|---|---|---|
| MultiBuffer | 规划前 HIVM 的显式副本、搬运方向、循环及受保护对象 | 按对象确定份数。自动 2、3 档在当前模型中都按开启处理。显式模式取 UB 层份数。已展开的流水槽避免再次加倍 | 非搬运对象的复制来源不明，或者标记与原始份数冲突。GM、L1、L0C 的容量不直接计入 UB |
| CV Pipeline | TTAdapter 的选择链、紧耦合对象和循环结构，结合规划前的分核几何 | 按核内槽组、跨核耦合标记和对象形状匹配，重建槽位与存活区间。GM 槽、outer 通过生成的结构间接影响 UB | 请求的槽数可能与实际物化数不同。无法唯一匹配新增对象、跨核交换或函数时保留未知 |
| 预取及多缓冲联动 | 非动态流水路径上可预取的 DMA load、既有多缓冲标记 | 在模型支持的同一目标上取复制与预取所需份数的较大值。动态流水已实现的副本单独处理 | 不能假定每个 load 都预取，也不能对所有对象统一翻倍 |
| VF Fusion | 同布局 VF 前快照、规划前 VF 调用、读写及外部消费者 | 同档沿用基线。切换档位可重放融合与向量化，识别私有中间量、宽窄写回和临时量，再按生命周期重新排布。跨结构有临时空间依据时可给出 `alternate_cv_vf_estimate` | all-op 可能绕过早期融合。缺少可用映射时保留基础预测或未知。没有全局最省 UB 的固定档位 |

例如一个 32 KiB 的数据块已由流水生成两个槽，开启普通双缓冲并不自动把这两个槽变为四个。若同一缓冲还用于预取，应先判断请求是否复用同一目标。只有确定额外实体及存活范围后，模型才增加占用。此处的对象大小仅用于解释规则。

#### 两种回退分别判断

- **TA 侧 DynamicCV 回退**。请求动态流水，但实际元数据为关闭时，核对去掉指定流水请求属性后的 TTAdapter 是否与静态结构一致。只有一致时才复用静态预测，标记 `verified_static_revert`。其余不符的路径保留未知。
- **后端子块绑定回退**。[subblock.py](ub/subblock.py) 读取原始规划前 IR 的绑定结果，区分 `split`、`reverted`、`disabled` 和 `unknown`。基线发生回退且切换到静态 CV 路径时，分析矩阵运算、行切分、搬运和跨核对象。证据充分时按行块重建相关对象，标记 `subblock_row_projection`。不能直接把所有对象减半，也不能仅凭请求开关假定切分成功。

两种结构回退与试编译时限制的 NPUIR 自动换档是不同事件。运行时预测不读取目标候选的规划结果或诊断。独立编译后才核对实际路径是否与预测条件一致。

### 3.3 绝对峰值与预算判定

[对象解析](ub/preplan.py) 跟踪视图、循环携带值、VF 使用关系和 DMA 存活区间。把可证明的别名合并，处理对齐和副本数。对混合核，分别建立 AIC、AIV 的对象清单。模型按设备 UB 对齐规则模拟排布，[PlanLite](ub/memory_planner.py) 先检查顺排占用，需要复用时尝试按生命期排布。相邻的 GM 到 UB 再到 L1 搬运循环还要考虑跨循环的 DMA 冲突约束。

```text
作用域峰值 = max(每个模拟物理副本的起始偏移 + 对齐后大小)
候选预测峰值 = max(各作用域峰值)
默认放行条件 = 预测与容量均已知，且预测峰值 ≤ 可用容量
```

混合核取峰值较大的作用域，不能累加各核的独立地址空间。后端有多条 `Allocated UB size` 时，TA 同样记录最大值。超限项与未知项都不进入默认评分、正式试编译或性能后备集合。两者分开计数，未知不算溢出命中。模型仍可能低估，预算内项在实际编译时也可能失败。20% 为误差评价目标，不放宽硬件容量，也不作为修正系数。

### 3.4 性能评分与观察方式

对存在合格候选且开启性能评分的 tiling，单独生成一次用于评分的 TTIR，按 [性能模型参数](../backend/runtime/costmodel_runtime.py) 复用相同输入的分数。当前 TTIR 评分没有单独编码 VF 档位、预取、外层主循环或显式 UB 份数。不同的编译请求可能获得相同分数。缺分记为未知，保留测速资格。

| 查看位置 | 观察内容 |
|---|---|
| `tuner.ub_rescue_stats` | 原始 tilings、实际尝试 tilings_attempted、成功组 winning_group、结构请求 cv_requests、辅助前端调用 adapter_calls、补转失败 adapter_failures、实际路径不符 adapter_route_mismatch、跨路径预测 alternate_predictions、逻辑候选数 candidates、预测超限 predicted_over、未知 unknown、预算内 predicted_within、UB 放行 ub_eligible、过滤 ub_filtered、首轮保留 retained、评分请求 score_calls、有效分数覆盖 scored、有效测速 benchmarked。expansion_seconds 包含 adapter_seconds，score_seconds 和 bench_seconds 分开统计 |
| `tuner.ub_rescue_results[config]` | 候选和基线编号 candidate_id、baseline_id，子块绑定 subblock_binding，原因 reason，绝对预测 predicted_bytes（兼容字段 direct_bytes 同值）、容量 capacity_bytes、预测超限 predicted_over、放行 ub_eligible、预测耗时 predicted_us 和尝试标记 attempted |
| `tuner.configs_timings` 与 `best_config` | 成功测速的实测结果与最终选中配置 |

`reason` 和 `vf_status` 说明预测依据。`prediction_seconds` 包含按需补转的 `adapter_seconds`、VF 处理的 `vf_seconds` 和其余 `ub_seconds`。`model_total_seconds` 另含 TTIR 准备和评分。`vendor_seconds` 单列实际后端调用，未调用时为空。共享计算计在首次执行的候选上。原始试编译另看 `tuner.ub_original_costs`。离线为核对真值逐项运行到 PlanMemory 的耗时不计入建模。

默认每批最多 64 项，保持枚举顺序。调低比例时可用 `prune_configs_by={"costmodel": {"top_k": 0.5}}`。浮点数表示有效评分候选比例，整数表示数量。相同模型输入的候选成组保留，缺分候选也进入首轮。完成首轮所有批次仍无有效测速时才尝试同组剩余的 UB 合格项。`1.0` 保留全部，整数 `1` 的目标是一项，等价组可能使实际数量更多。

## 4. VF 运行时预测与离线验证

**运行时**在双 IR 基础上按需使用 VFFusion 前快照。[RescuePartitions](ub/vf_partition.py) 按布局选择匹配的 max-parallel 来源，调用配套 `bishengir-opt` 比较融合边界。必要时进一步重放到向量化或 VF 合并阶段。可解释的对象变化参与 `predicted_bytes` 和 `ub_eligible` 的计算。缓存、三档差异及失败行为详见 [VF 建模说明](A5_VF_UB_MODEL.md)。

**离线验证**可以独立重放、检查稳定性并核对 VfSimulator 指令目录。下图展示混合核宽读窄写的验证过程，预览文件不写回调优器。

```mermaid
flowchart LR
    A["固定 tiling 和 CV 的 max-parallel 基线"] --> B["VFFusion 前快照"]
    A --> C["TTAdapter 与规划前 HIVM"]
    B --> D["重放融合，按需继续向量化，比较输出是否稳定"]
    D --> E["识别跨 VF 的唯一宽读窄写链路"]
    C --> E
    E --> F["分别计算独立分配与共享分配的峰值"]
    G["可选的 VfSimulator 指令目录"] -.-> H["检查写宽、跨度与地址单位"]
    E --> H
    B --> I["独立的跨核双块风险提示"]
    F --> J["冻结预览结果"]
    J --> K["独立编译核对实际规划记录"]
```

### 4.1 TA 估算与 VfSimulator 各自负责什么

| 环节 | 实际处理 | 约束 |
|---|---|---|
| VF 边界重放 | 按模式缓存输出。`--repeat 6` 对每个需要的模式执行六次，若输出摘要不同则返回 `unstable_vf_replay` | 默认只执行一次。重复一致仍无法证明未来划分不变 |
| 混合核复用估算 | [vf_mixed.py](ub/vf_mixed.py) 识别唯一消费的 FP32 中间量被下一 VF 转为 BF16/FP16 并写出，映射唯一写回对象。比较保持原布局、额外分配、宽窄共享三种方案 | 仅对映射和生命周期有依据的链路给出预览。FP32 读和窄写尺寸比本身不能证明共享 |
| 流水和搬运修正 | 末端写回在内层流水之后时，检查是否误继承了内部 load 的副本。相邻搬运循环尝试单独保护入站 DMA 的存活区间 | 依赖可识别的循环、DMA 和写回对象 |
| VfSimulator 指令约束 | 可选读取 [指令目录](https://github.com/tilesim/VfSimulator/blob/338d888f0cef5d354d559363bfea6ea96ffb2277/configs/instruction_catalog.json)，以 `span × memory_address_unit_bytes` 核对一次写入的字节数及整行兼容性 | 该检查输出 `packed_compatible`，不改变预测字节、VF 分组或筛选结论 |
| 编译后核查 | 单独调用 `Handoff.audit_transfer` 核对同索引连续视图和先宽读后窄写，另对照规划偏移及副本数 | 实际地址共用由 PlanMemory 记录确认。写宽相符不能证明最终机器指令选型 |
| 双块压力提示 | 沿融合前 IR 追踪跨核输入与独立循环累加块，在同形 FP32 更新中估算两块合计字节数 | `pair_pressure_B`、`pair_alert` 仅用于诊断。触发不能代替峰值预测，未触发不能证明安全 |

在 [VfSimulator 338d888](https://github.com/tilesim/VfSimulator/tree/338d888f0cef5d354d559363bfea6ea96ffb2277) 自带样例中，`VSTS.PK_B32` 的跨度 128、地址单位 1 B 对应 128 B。把跨度改为 64、单位改为 2 B，乘积相同，原生校验仍拒绝该请求。传输约束需要结合具体指令形式。LSU 每周期可处理的流量不能替代 UB 分配容量。TA 调优无需安装 VfSimulator 或执行其 C++ runner。

### 4.2 如何运行预览

清单以同一次 max-parallel 编译为基线，保留 `id`、`target`、`capacity_B`、`options`、`ttadapter`、`preplan`，另加 `before_vf` 指向第三份独立快照。请求数组必须包含与基线 ID 和选项一致的一行。对照组保持 tiling 与 CV 结构不变。使用尚不存在的输出文件，从仓库根目录执行。

```bash
python -m third_party.ascend.costmodel.ub.vf_partition \
  manifest.json requests.json preview.json /path/to/bishengir-opt \
  --outline --repeat 6 --vf-catalog /path/to/VfSimulator/configs/instruction_catalog.json
```

省略 `--outline` 可仅重放早期划分。也可省略 `--vf-catalog`。`reference_bytes` 表示沿用原布局，`separate_bytes` 表示中间量额外分配，`projected_bytes` 表示预览估算。空值必须结合 `reason` 解读。`preview_only=true` 的文件不能当作产品筛选结果。

## 5. 离线进展与限制

以下为 Ascend 950PR 的离线编译对照，样本容量 253,952 B。成功编译取对齐后的规划分配峰值，溢出取编译器需求量或明确标注的规划回放证据。各轮有重复样本，不能相加统计。未在设备上执行内核或测量端到端耗时。

| 验证范围 | 观测结果 | 解读 |
|---|---|---|
| R5 固定 max-parallel，评估多缓冲与 CV | 1,237 条中 812 条可比，797 条误差 ≤20%，占可比样本 98.15%，MAPE 3.66%。压力组检出 16/16 条溢出 | 425 条因路径回退或仅见其他存储溢出未配对。16 条含失败快照回放证据。仍有 15 条字节超差 |
| R7 非默认 VF，混合核离线预览 | 192 条中 37 条有稳定峰值，均为编译成功样本，误差均 ≤20%，MAPE 1.255% | 155 条未知，其中 84 条 all-op 绕过划分、67 条缺少唯一窄写链路、4 条重放不稳定。不能外推到全部算子 |
| 同一批 37 条的对照 | 沿用原布局、独立分配、宽窄共享重排的 MAPE 分别为 15.549%、5.215%、1.255% | 37 条规划记录都能核对共享偏移。精度改善来自对象和生命周期推断。可选指令目录提供独立核查 |
| 双块风险提示 | 16 条溢出有提示，其中新增冻结对照 8 条溢出均触发、6 条成功均未触发 | 正例集中在两种算子。新增对照沿用原布局也分对，额外检出为零。16 条没有稳定 VF 峰值 |

后续优先验证 all-op 下的物化边界、接近容量时的低估，以及原始全溢出后能否找到数值正确的配置。离线成功不能证明真机救援成功或寻优耗时改善。

## 6. 验证流程与回放

1. 用 A5 的 Q4 CV、VV、CC 检查正常成功、部分溢出、全溢出、混合错误、单配置、失败缓存、并行编译和两个寻优入口。正常输入也需测量快照开销及隔离缓存引起的首次正常执行编译成本。
2. 先冻结预测，再用独立编译缓存对同一 tiling 的候选取真值，包括预测超限的候选。保存请求、最终下发值、是否回退、模型各项、UB 需求量和容量。不得用目标候选的真实编译结果修正其预测。
3. 对正值真值 U，逐条计算 `abs(P-U)/U`。成功峰值与失败需求量分开报覆盖率、20% 达标率、最大误差和 P95。未知、无真值与基线自身不进入精度命中数。
4. 按算子、tiling 和每一档报告溢出召回率、误判数、漏判数、模拟剪枝是否会丢失最后一个可行配置、全量有解组的救援成功率。成功候选还要校验数值正确性。
5. 每组完整建模 6,270 个逻辑请求，运行时默认仅尝试预算内候选。精度调试可预先固定每个 tiling 不超过 100 个代表组合，含超限和未知项，独立编译时不能按预测值挑样。分别记录前端生成次数、后端调用数、有效测速数和墙钟，不能将评分复用当作后端编译节省。

代码导航见 [TA 寻优](../backend/runtime/autotuner.py)、[编译器](../backend/compiler.py)、[UB 诊断](../backend/ub_recovery.py) 和 [TTAdapter 模型](ub/adapter.py)。

### 6.1 独立离线回放

从同一次原始编译中单独保存 TTAdapter 和本地 PlanMemory 输入模块。成功基线可用于离线建模验证，运行时救援仍只接受明确溢出。原始 IR、对象表和任何带地址的日志保留在受控环境中。使用新目录，不覆盖历史预测。

旧版单结构回放仍可在 TA 根目录执行以下命令。对照组省略 alternate。补转组增加 alternate，字段为 ttadapter（辅助 IR 的相对路径）、options（原始后端档位及相反流水状态，开启态固定 221 且 outer=False）和 effective_dynamic（实际布尔值）。冻结时校验请求并记录辅助 IR 摘要。只读取原始配置对应的一份规划前模块。manifest.json 中的路径相对清单所在目录。配置以实际生效参数为准，示例只展示 CV1 B000。容量必须填本次诊断或目标硬件给出的可用字节数。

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


### 6.2 单算子全量结构回放

给上述原始清单增加 `ttir` 指向同一次前端生成的 TTIR 文件。如需评分，增加 `arg_bindings`，使用真实的运行时标量和程序号。可用 `frontend_options` 补充相同的编译选项。已有候选前端归档可用 `layouts` 数组逐项提供 options、ttadapter、effective_dynamic，不要同时提供 alternate。每个请求只接受对应键的 IR。

```bash
python -m third_party.ascend.unittest.costmodel_ut.full_matrix manifest.json out-cv55 --score
```

冻结后的 UB 预测在 `out-cv55/ub/frozen.json`，另有 metrics.json、predictions.csv、requests.json。请求文件包含原始基线和 6,270 条组合。离线回放时间含文件读写，不含产品路径的 JIT 参数绑定、AST 到 TTIR、候选后端编译和测速。使用独立真值时，将 evaluate 的 output 指向 `out-cv55/ub`。没有独立证据的记录保留状态 unpaired，不能用同一份基线重复计分。
