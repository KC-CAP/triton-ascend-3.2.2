# 高优算子 UB 和 TTIR 模型真机比对交接

本轮的联合目标是在给定 UB 预算内选到真机耗时最低的编译组合，同时减少调优时间。UB 模型估算候选是否满足预算，TTIR 模型给可行候选排序，实际编译和 `do_bench` 决定最终选型。保留 UB 增量误差和单独性能排序作为诊断，联合策略以同一 UB 预算下的真机最优为比较基准。

## 1. 工作区与用例

TA 基线为 `ub_ljz_1202` 的 `c21d9a1`，其 AscendNPU-IR 子模块为 `4dae2d0b0a45fad8206dd27b35a6a1c62b27a9b5`。真机侧从含本交接和脚本的工作区运行，按实际 revision 记录 TA、AscendNPU-IR、CANN、驱动、固件、设备型号、核数及频率模式。TTIR 建模需匹配的 TA `libtriton` 并启用 `TRITON_ASCEND_ENABLE_COSTMODEL_INPROC=ON`。UB 增量只需要 Python 和已有的 PlanComputeBlock 快照。

下列 GitCode 路径以 `https://gitcode.com/TritonAscendTest/` 为前缀。用真机环境授权的 Git 凭据拉取并 checkout 对应 SHA。仓库认证在 Git 侧配置，日志和回传包只记干净的仓库名及 SHA。

| 用例组 | 仓库及本地核对版本 | 首轮切入点和应匹配的对象 |
| --- | --- | --- |
| `fla_opperf_cases` | `Q2TritonKernel` · `68207e7be408e6e005d05c28d7011deca6fa5a81` | `tests/fla/test_chunk_o.py` 对应 `src` 下实际发射的 chunk output kernel。先取 BF16 的 `(B,T,H,D,V)=(1,1024,32,128,128)`，把测试里提前算出的 `h` 固定为输入。 |
| `megablocks_operator_cases` | 同一个 `Q2TritonKernel` 版本 | `tests/megablocks/npu_padded_copy_gather_simd.py` 的 `_padded_copy_gather`。先保留 FP16 `(sl,hs,ne,top_k)=(1024,1536,64,4)`，固定 expert bins、padded bins、indices。原用例还包含 `(4,2,2,1)` 的小输入，是否单 program 以实际 grid 为准。 |
| `kimi_operator_cases` | `kda_kernel` / `main` · `b5ca973400b55d66d47ac5607df2b3ff778339dd` | `tests/attention/test_kda_chunk.py::test_megatron_forward`。从 BF16、`(B,T,D)=(1,512,32)` 的无 safe gate 点切入。完整 forward 有多个阶段，逐个找到实际发射的 Triton kernel 再取 TTIR 和计时。 |
| `zj_poc_highpriority_operator_cases` | `Customer_Kernels` / `zj_high_priority_test` · `e29afc4672fb746b72f41c003f947848d1160d58` | `_attn_fwd/minimal_case.py` 的 `make_step(config)` 和 `_attn_fwd/fixed_config.json`。固定原用例的 FP16、heads=8、head_dim=64、ragged 序列及 mask，再核对 `_attn_fwd` 的 DynamicCV 适用性。 |
| `Q3_triton_kernel` | `Q3TritonKernel` / `main` · `7bc34080d778b1df7227ee4958f388166672ca1a` | `tests/fbgemm_perf/test_jagged_dense_bmm_perf.py`。先取 BF16、`(B,D,N,T)=(32,128,512,64)`，钉住实际 offsets，沿用相应正确性用例的参考结果。 |
| `Q4_triton_kernel` | `Q4TritonKernel` / `main` · `18cb7e3d56a7bdaa0eb821ccdfd128a601c7b3cf` | `test__sparse_mla_decode_fused_kernel.py` 的 `_sparse_mla_decode_fused_kernel`。先取 BF16、aligned、原始 `bs=2,H=4,d_v=128,d_tail=64,topk=32`，固定索引与无效项分布，再覆盖 customer shape。 |

先走一遍主仓 Fused Attention 和 ZJ `_attn_fwd`，用它们联通两份 IR、PlanMemory 和 profiler。MegaBlocks 的 gather 可以作为搬运型性能对照，DynamicCV 是否适用以 IR 和日志为准。六组各完成一个实际 kernel 后，按原仓 pytest 参数、shape CSV 和优先级清单扩展。FLA 可查看同仓的 `tests/fla_perf/`，Q4 可查看 `gen_cases/gen_shape_csv/` 和 `customer_shape_autotune/`。每组留存用例数、已成功配对数及跳过原因。Q2 FLA 和 MegaBlocks 共用 checkout，仍分别统计。上表的 shape 是源码中的试点，全部业务覆盖以真机 agent 落的清单为准。

## 2. 对照对象和口径

### UB

1. 比对单位为 **每个 AIV/UB 地址空间的字节**。在固定输入、tile、布局、VF、CV 路径和缓存选项下，编译基线 `(d,m)=(1,1)` 与候选。模型读取基线的 PlanComputeBlock 快照，观察值来自相同 TA/BiShengIR 对每个候选执行的 PlanMemory。芯片的物理 UB 容量和运行时框架的 NPU 内存统计分别单独记录。
2. `d` 对应实际的 `buf_slot_num_of_veccore`。固定 `buf_slot_num_of_crosscore=1`、`buf_slot_num_of_gm=1`、`vf_merge_level=0`、`set_workspace_multibuffer=0`。`m` 是普通本地 UB 的实际份数。当前 TA 可尝试 `multibuffer_mode={"gm":1,"l1":1,"l0c":1,"ub":m}`，具体组合以当前编译器可接受的控制和模型 profile 为准。用 MultiBuffer 后的 IR 或分配条目验证受控 buffer 真有对应份数。用例原本固定了 `num_stages` 时，先在适配层调整，TA 对显式 `num_stages` 与 `multibuffer_mode` 有互斥检查。
3. 首个对照量是 `实测 ΔUB_peak = PlanMemoryPeak(d,m) - PlanMemoryPeak(1,1)`，以 B 记录正负。如果有分配复用，另采 `no_reuse_required_bytes`，计算 `ΔUB_no_reuse`。脚本输出两种差值和误差，按 no-reuse、reuse、reuse 状态变化、未知四组统计。优先在 no-reuse 子集验证模型结构的字节精度，再用不同复用子集诊断生命周期与地址规划误差。避免把两种口径混算。
4. 成功编译可用 `ENABLE_PRINT_UB_BITS=1` 打印 `[AscendNPU IR] Allocated UB size = N bits`。对已隔离到目标函数及成功尝试的一行日志可用脚本的 `parse_plan_memory_peak()` 转成 B。多函数、多 pass 或重试产生多行时，保存函数、内存空间和尝试序号，从相同函数的有效计划读取峰值。回退后成功的峰值归到实际配置。默认日志只给峰值，额外的 `no_reuse_required_bytes` 和 `reused` 需在对应版本的 PlanMemory 日志或临时 instrumentation 里从 `bufferScope2RequiredSize[UB]` 和选中的策略取证。缺字段时留空。
5. 如果原配置发生 UB overflow，保留失败日志中的空间、requested bits、capacity bits 和实际回退信息。成功峰值与失败需求量分别记录。模型输出 `unknown` 的点计入覆盖率。只在同身份且拿到真实 `(1,1)` peak 时用 `基线峰值 + 预测 ΔUB` 做绝对估算。脚本的 `estimated_peak_bytes` 是配对用的算术结果，模型自身更强的容量结论需要证书和已验证的 profile 来源。

分量诊断用三组先验配对。固定 `m=1` 扫 `d`，固定 `d=1` 扫 `m`，再扫交叉组合；实测交互项用 `UB(d,m)-UB(d,1)-UB(1,m)+UB(1,1)`。同时可报剩余空间 `capacity-peak`，以及从高占用点回退到可用档位节省的 B。若计划结构、tiles 或 VF 改变，将它归入新的 series 并记录原因。

### UB 预算内的联合选型

1. **先做同预算的全量基准。** 对原始候选全部尝试编译，按实际 PlanMemory 峰值 `peak_bytes ≤ UB 预算`、编译状态和数值正确性确认可行集，再用 `do_bench` 选出其中最快的配置 `T_best(B)`。多个预算各有自己的最优点。明确超预算的候选可省去设备计时。预算内候选缺失计时或 UB 证据时，标记全量基准不完整。回退到其他编译选项的结果须归入实际配置。
2. **给 UB 增量加上绝对基线。** 基线快照来自同一用例的 `(d,m,vf_merge_level)=(1,1,0)`，基准编译的 PlanMemory 峰值与模型输入的 PlanComputeBlock 快照用 SHA-256 对齐。筛选使用 `估计峰值 = 基线实际峰值 + 候选预测增量`。基线本身的实测峰值可直接使用。基线也要计入联合搜索的完整编译成本。用独立用例的峰值误差设置 `ub_margin_bytes`。估计值加裕量仍在预算内的优先排序，估计值减裕量仍超预算的在重放时跳过，边界和未知点进入真实编译确认池。该策略用于测量排序和筛选效果，UB 模型估值不足以当成硬性容量证明。候选的最终可行性仍由真实 PlanMemory 峰值和正确性确认。
3. **先筛 UB，再按性能取候选。** 在预测可行集内按 TTIR 分数升序排列。每个搜索预算取 `K=ceil(原始候选数×保留百分比/100)`。可用 `verify_candidates` 从同一个 `K` 中划出少量槽位，按性能分数尝试边界与未知点。评分缺失的候选顺序沿用冻结的 manifest。一次重放同时输出联合策略和只按性能取前 `K` 的对照，两边从实际验证通过且在预算内的候选中选最快。联合策略额外计入基线编译，候选本身与基线重合时只计一次。
4. **衡量联合收益。** 每个预算报告 UB 错放与错筛、未知/边界点及其验证结果、预算内最优命中和近优命中、选型损失 `100×(T_selected/T_best(B)−1)`。有可行且已实测的基线配置时，同时报告相对该基线的实际耗时收益。候选中没有合法配置时保留空结果。在全量基准完整的用例上报告命中率和损失分布，超预算或无合法配置的情况计入失败比例。与相同 `K` 的单独性能策略比较，另在板上实际执行两条路径测墙钟，记录所有完整编译、实测和回退。
5. **首轮覆盖与读数。** 先用同一 PlanComputeBlock 模型覆盖的 `(d,m)` 系列，在独立验证用例上扫多个贴近拐点的 UB 预算和候选比例。改变 workspace、tile、VF、跨核或 GM 槽位等会影响 UB 结构时，只有在另有匹配分析的情况下才沿用估计。可把这些候选设为 `ub_model_supported: false`，交给确认池。TTIR 模型缺少普通本地 `m` 的直接耗时模型，同分的档位用真实计时区分。最终要呈现预算收紧时可行选型如何变化、联合策略能否在同样的候选开销下更接近预算内最优，以及在线测得的调优加速。

### 单独性能排序对照

1. **真机全量基准。** 每个用例固定输入、设备、候选集和调优目标。对全部候选按同一规则尝试编译，再用 TA `do_bench_npu` 或 CANN profiler 测量通过正确性检查的配置。保存实际编译选项和目标 kernel 名称。以完整目标 launch 在设备端的耗时中位数选择全量最快配置 `T_best`。计时窗口排除编译、分配和输入构造。多任务 launch 保存原始 trace 并核对关联。编译器证实的 UB overflow 和正确性失败仍保留在原候选空间，占用尝试预算。编译回退、缺测、配置不符或 TTIR 身份不符必须解析到实际配置，无法解析时该用例的全量基准标记为不完整。
2. **模型给出固定顺序。** 用候选的 TTIR、设备 timing JSON、运行时绑定和编译选项生成分数，固定排序和工件 SHA 后再看真机标签。按分数从小到大排列，缺分数的项按原 manifest 顺序排在末尾。核对模型的 DynamicCV、workspace、TileMix 生效诊断。UB 的 A5 profile 和 TTIR 的设备 timing JSON 分别记录，使用匹配设备的 timing JSON 并冻结版本。这里考察排序对完整 launch 的选优效果，因此可以在多 program 用例上验证。模型与设备耗时的逐点绝对误差需有相同计时尺度，只用于诊断。
3. **扫候选保留比例。** 对原始 `N` 个候选，按 `K=ceil(N×p/100)` 保留模型排序前 `K` 名。用这 `K` 个配置的真机观测选最快的合法配置 `T_top`。统计真机最优在模型中的名次、精确命中率、容差内命中率和选型损失 `100×(T_top/T_best−1)`。没有合法候选的预算计为未命中，损失留空。首轮可扫 5%、10%、20%、30%、50%、100%，并报告实际 `K`。精确命中易受噪声影响，可按重复测量预先设一个近优容差，例如 1%，按用例报告中位、P95、最大损失和超阈值比例。汇总时注明全量基准完整的用例数以及缺测和模型无评分的数量。
4. **单独测调优墙钟。** 离线重放能验证命中、性能损失和候选数减少。另在真机上执行两条实际调优流程，A 用同样的全量候选，B 对所有候选只运行到 TTIR 并打分，仅对前 `K` 名执行完整后端编译和实测。两组隔离编译缓存并保持设备、warmup、运行顺序和正确性规则可比。记录从开始调优到产出最终配置的墙钟时间，并分项记录 TTIR、建模、完整编译、失败尝试、实测、回退。节省率 `100×(1−W_top/W_full)` 包含模型自身开销，冷缓存和热缓存分别报告。已有生产 tuner 作为额外的实际基线。若实际策略允许扩大候选范围或回退全量，它的额外时间和最终选型一起计入。
5. **选择和诊断。** 在调参集上选择满足性能损失门槛且墙钟最短的比例，在留出集上复测。可先用 5 轮，每轮预热 10 次、采样 30 次，接近噪声的点复测。DynamicCV 开关、核内槽位、workspace 槽位、TileMix 可单独建组定位排序偏差。在同等预算下还可与现有启发式排序做对照。当前本地 UB `m` 和 VF 模式可做实测消融，模型评分是否覆盖这些变化须记录。

采集依据见 [TA 设备计时说明](https://triton-ascend.readthedocs.io/en/v3.6.0/debug_guide/do_bench_npu_guide.html) 和 [TA profiling 文档](https://triton-ascend.readthedocs.io/en/v3.6.0/debug_guide/profiling.html)。

## 3. 跑测脚本和真机适配

`npu_compare.py` 的三条命令共用一个 manifest。一份 manifest 表示一组共享输入、编译器、设备和基线的候选。每次使用新的输出目录。以下是 UB 接入示例，示例中的版本和 grid 需由适配器填成实际值。

```json
{
  "schema_version": 1,
  "case": {
    "suite": "zj_poc_highpriority_operator_cases",
    "source_revision": "e29afc4672fb746b72f41c003f947848d1160d58",
    "case_id": "attn_fwd_fp16_original",
    "kernel": "_attn_fwd",
    "target": "Ascend950PR_9579",
    "inputs": {"dtype": "float16", "heads": 8, "head_dim": 64, "seed": 128},
    "grid": [1]
  },
  "build": {
    "ta_revision": "c21d9a1",
    "npu_ir_revision": "4dae2d0b0a45fad8206dd27b35a6a1c62b27a9b5",
    "cann": "REPLACE_WITH_ACTUAL_VERSION",
    "device": "REPLACE_WITH_ACTUAL_DEVICE"
  },
  "axis": "ub_grid",
  "baseline": "d1_m1",
  "timing_basis": "unmapped",
  "plan_ir": "ir/d1_m1.after-plan-compute-block.mlir",
  "configs": {
    "d1_m1": {"expected": {"d": 1, "m": 1, "vf_merge_level": 0}},
    "d3_m4": {"expected": {"d": 3, "m": 4, "vf_merge_level": 0}}
  }
}
```

在 `case.inputs` 加上实际 shape、stride、layout、seed 或索引样本指纹。在 `configs.*.expected` 补上需要逐点验真的生效选项。做性能系列时，增加 `hardware_config` 文件路径、`timing_target` 和 `model_switches`，按候选填 `ttir`、`arg_bindings`、`compile_params`。可用 `expected_diagnostics` 拒绝未生效的模型路径，例如 `{"ascend.dynamic_cv_eligible":"true","ascend.dynamic_cv_intra_cache_count":"3"}`。路径相对 manifest，传给当前 native bridge 的 timing JSON 绝对路径需无空格。DynamicCV 的环境开关为 `ASCEND_COSTMODEL_DYNAMIC_CV_SEGMENT_DAG_MODEL`，值为字符串 `"1"`。其余开关以 TA 文档为准。

性能排序时在 manifest 顶层加 `"ranking": {"budget_pcts": [5, 10, 20, 30, 50, 100], "tolerance_pct": 1}`。`compare` 会在 `ranking` 输出排名、全量最快配置、各前缀的命中和选型损失。可用 `timing_basis="unmapped"` 只做排序评估。调优墙钟需另跑实际全量流程和模型筛选流程采集，脚本的候选压缩率可用来选取值得实测的预算。

做联合选型时，同一份 manifest 填齐基线 `plan_ir` 和候选性能输入，在顶层添加例如 `"joint_ranking": {"ub_budgets_bytes": [163840, 196608], "budget_pcts": [10, 25, 50, 100], "tolerance_pct": 1, "ub_margin_bytes": 2048, "verify_candidates": 1}`。这些数值用来说明字段，正式实验按设备、用例和验证集误差设置。结果在 `joint_ranking.ub_budgets` 中按实际字节预算展开，对每个配置给出估计与观测的 UB 状态，对每个 `K` 给出联合及纯性能两组名单、命中和损失。缺失基线或基线 SHA 不匹配时返回 `anchor_unavailable`。

真机 agent 提供一个导入路径可见的 Python 适配器，例如 `priority_adapter:prepare`。一个适配器可按 suite 路由，契约为 `prepare(manifest, config_id, manifest_dir, run_dir) -> dict`。

- 固定一个 JIT 配置并编译，检查原用例 golden 的误差。分离数据准备、参考实现和计时。用例的 `@autotune` 需要锁定候选，否则模型配置和运行配置难以对应。
- 保存 `compiled_kernel.asm["ttir"]` 或 compile dump，定义 `ttir_sha256` 为该文件原始字节的 SHA-256。为 UB 基线用 `ttir_to_linalg(..., plan_compute_block_dump=path)` 取得准确边界，保存 `plan_ir_sha256`。在同一特化中先保存 TTIR，再运行会修改模块的 TTAdapter 路径。常规 JIT 路径拿不到该快照时，在适配器里复用仓内 smoke 脚本编译前半段，将 options 和编译输出与实测路径逐项核对。
- 每个点返回 `compile_status`，有效值为 `ok`、`ub_overflow`、`fallback`、`failed`、`unsupported`。同时返回从 IR/日志确认的 `effective`、布尔值 `correct`、与模型配对的 SHA、可获得的 `peak_bytes`、`no_reuse_bytes`、`reused`，以及指向原始日志或 IR 的 `artifacts`。已验证的被测参数必须覆盖 expected 字段，回退点单独记录原因和实际配置。
- 真机采集时再返回 `launches_per_call=1`、`profiler_name` 与无参数 `launch` 闭包，闭包只发射选定 kernel。脚本保留各轮原始 profiler 文件。若已有可信的 profiler 导出，适配器也可以直接提供 `round_us`，并附原始证据。若编译成功而数值错误，保留 UB 观测和错误详情，性能指标为空。

从 TA 仓根目录执行。适配器生成的工件需与 manifest 内声明的路径一致，建议优先保存原始编译和 profiler 文件。

```bash
export ENABLE_PRINT_UB_BITS=1
export TRITON_ALWAYS_COMPILE=1
export TRITON_KERNEL_DUMP=1
export TRITON_DUMP_DIR=/tmp/priority-ir-dump
run=/tmp/priority-attn-d1-d3
python -m third_party.ascend.costmodel.npu_compare collect "$run/manifest.json" \
  --adapter priority_adapter:prepare --output-dir "$run/board"
python -m third_party.ascend.costmodel.npu_compare predict "$run/manifest.json" \
  --output "$run/predictions.json"
python -m third_party.ascend.costmodel.npu_compare compare "$run/manifest.json" \
  --predictions "$run/predictions.json" --observations "$run/board/observations.json" \
  --output "$run/comparison.json"
```

三份 JSON 以原始 manifest SHA-256 绑定。比对会检查参考 PlanComputeBlock 快照和各候选 TTIR 的 SHA，并排除实测选项发生变化的点。已有合规的离线 artifacts 可单独运行 `predict` 与 `compare`。如果真机无法直接使用 Python 计时接口，先用原仓 NPU 用例或 `msprof op` 采集，再由适配器写入同一 JSON 契约。

真实联合搜索先用 `collect ... --config d1_m1` 采基线，候选独立运行到 TTIR 为止。用同一份 manifest、预测文件和仅含基线的观测文件执行 `compare`，读取选定预算的 `joint.attempted_configs`。此时全量最优标记为不完整，候选名单仍可使用。按名单执行完整编译与实测，可重复传 `collect --config` 指定候选。基线已采集时在同一轮调优里复用。最后另用独立的全量观测文件重放这份名单，出具命中和损失，并记录真实联合路径和全量路径的调优墙钟。

### 在算子内验证 TA 联合调优

在 A5 的 Fused Attention 或 ZJ `_attn_fwd` 上使用同一组展开后的 `Config`，每个受支持 tile 保留 `(d,m)=(1,1)`，并按 [TA 接入示例](README.md#autotune-within-a-ub-budget-on-a5) 设置 `prune_configs_by["costmodel"]`。保留用例的正确性检查和原有 benchmarker。全量组用 `top_k=1.0`，联合组用目标比例，两组固定 `ub_budget_bytes`、VF、输入、早期剪枝和其他编译条件。每组用独立进程和空的 `TRITON_CACHE_DIR` 采集冷启动墙钟，同一次搜索允许基线复用已编译产物。

从 `best_config` 记录最终组合，从返回 kernel 的 `metadata.autotune_ub_peak_bits` 记录最终编译峰值。回传两组的实际编译次数、`do_bench` 候选数、基线编译和回退次数、调优墙钟、实测最优命中及 `T_selected / T_best(B) - 1`。联合策略会在主候选全部失败时回退，因此实际尝试数可能超过初始 shortlist。离线重放用于诊断误筛，实际 `@triton.autotune` 跑测用于评估调优成本。

## 4. 验收回传和精度迭代

- **先打通**，在同一设备版本上每组至少选一个真实用例。通过原仓正确性检查后，按基线、一个单轴变化和一个组合配置跑，保留未支持及回退样本。确认算子源目录、脚本运行目录、环境变量、目标 kernel 名和版本可复现。
- **UB 覆盖**，在模型支持的 Ascend950 DynamicCV kernel 尽量跑完 `d=1..3,m=1..4`。出表给出预测/实际差值、带符号误差、绝对误差 B、reuse 分组和 overflow/fallback 占比。先核对 AIV 子块投影、alignment、GM load buffer 归属以及实际多缓冲份数，定位到 buffer 家族后再调规则。主仓上次 Fused Attention 的纯模型 `(3,4)` 参考增量是 +13,184 B，仍需要真机侧编译器观测复核。
- **联合收益**，报告表按设备、用例、UB 预算和 `K` 展开。列出全量预算内最优、联合策略选中项、同 `K` 纯性能选中项、实际 UB、实测耗时、选型损失、错放与错筛、完整编译次数和调优墙钟。在留出集画出预算与耗时、候选比例与选型损失、候选比例与墙钟三组曲线，呈现应选的搜索预算和边界探索量。逐点误差作为诊断附表。
- **校准验证**，按 kernel 或用例族分开用于调参和留出验证的数据；同一个 kernel 的相近 shapes 保持在同一侧。每次修改保留旧预测、同口径新预测和原始真值，分别展示覆盖率和误差变化。实际收益需超过噪声，改善应能在未参与拟合的用例上复现。
- **回传产物**，每组提供 manifest、预测/观测/比较 JSON、编译命令与日志、精度校验结果、目标 TTIR 和 PlanMemory 证据、原始 profiler 文件，以及按失败类型的汇总。若源代码或 profiling 文件有私有访问限制，放在授权的共享位置，并在报告中填写可取用的路径。记录第一次阻断的位置与最短复现命令。

本地已核对 5 个仓库和表中的用例入口，交接脚本的计算可离线验证。每个私有用例的真机适配、PlanMemory 的额外字段提取及实测结果由真机 agent 完成。
