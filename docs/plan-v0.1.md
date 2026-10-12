# 專題計畫 v0.1

**Date**: 2026-10-06 (updated from 2026-10-03)
**Status**: Draft — 給 Penny 自己 track 用 + 給教授 meeting 用

**v0.1 → v0.2 changes**: Devic 2021 全文讀完後重新定位 MAC 架構 (single D&C datapath, 不是 L / D 兩份獨立 RTL)。Phase 1 Week 3-6 任務重排。新增 Appendix C: File Architecture。

**v0.2 → v0.3 changes**: 依教授指示 scope ↑ — **Sparse CSC compression** 與 **Full HM-NoC 4 modes** 改回 in scope（依 Eyeriss v2）。Phase 2 (+1 wk), Phase 4 (+1 wk)，總週數 24 → 26。Spad table 加回 CSC addr spads。新增 Q5, Q6 待教授確認。

**v0.3 → v0.4 changes**: 教授給的題目是 **multi-precision**，INT4 + INT2 加入 in scope。MAC datapath 增加 `MODE_INT4` + `MODE_INT2`；naturally 得到 SIMD（INT4 = 4-wide, INT2 = 8-wide，依 Devic D&C 原則）。Phase 2 (+1 wk 處理 multi-precision spad packing)，總週數 26 → 27。Q6 (SIMD) 內涵改變；新增 Q7 (asymmetric)。

---

## 1. Problem & Contribution

### Target
設計 reconfigurable **multi-precision** PE microarchitecture，在 Eyeriss v2-based accelerator 上支援：

- Dynamic precision switching: **INT2 / INT4 / INT8 / FP16**
- Multi-level Register File (RF) hierarchy
- Row-Stationary (RS) dataflow

### Baseline
Eyeriss v2 (Chen et al., JETCAS 2019)。其 PE 只支援 8-bit fixed-point iact/weight 與 20-bit psum，**無 FP support、無 INT4/INT2 多精度支援**。

### Contribution
- **Primary**: 在 **完整 Eyeriss v2 架構**（sparse PE + HM-NoC 4 modes）上加入 multi-precision compute capability (INT2/4/8 + FP16)，同一 PE 動態切換，overhead 可量化
- **Secondary**: 將 Devic 2021 的 Divide-and-Conquer MAC 原則從 32-bit integer CPU MAC 擴展到 FPGA accelerator PE，加入 FP16 mantissa mode — Devic 原文無 FP 支援
- Multi-level RF hierarchy 延用 Eyeriss v2 兩層架構（PE spad + cluster GLB）+ off-chip DDR 作為第三層；本專題不新增 RF level
- 在 Xilinx FPGA 上實作、驗證、評估

### Note on L vs D
L version (LUT-only) 與 D version (DSP48 mixed) 是 **evaluation methodology**，不是 contribution 本身。**同一份 RTL (`mult_16x16_dnc.v`)**，只在 `(* use_dsp *)` attribute 切換 — 不是兩份獨立 datapath。L vs D 用來量化 reconfigurable multi-precision PE 在不同 FPGA mapping strategy 下的 resource / timing tradeoff。

---

## 2. Scope

### In scope
- Reconfigurable **multi-precision MAC**：INT2 / INT4 / INT8 / FP16，single D&C datapath，L / D 用 attribute toggle
  - 小精度 modes naturally 具有 SIMD（INT2 = 8-wide, INT4 = 4-wide, INT8 = 2-wide，依 Devic D&C 原則）
- **Sparse CSC compression** for iact + weight（依 Eyeriss v2 Section IV sparse PE 設計）
- Single PE with multi-level spad (weight / iact / psum + CSC addr spads)，支援 multi-precision packing
- PE cluster + cluster GLB (依 Eyeriss v2)
- Local NoC within cluster
- Multi-cluster + **full HM-NoC 4 modes**（unicast / broadcast / grouped-multicast / interleaved-multicast，依 Eyeriss v2 Section III）
- DRAM / DDR interface via Zynq PS DDR controller + AXI
- Target workloads: AlexNet, (GoogLeNet,) MobileNet — 匹配 Eyeriss v2 evaluation set（含 sparse 版本）
- FPGA bring-up（bitstream 燒進板子跑）

### Out of scope (v1)
- BF16（stretch goal）
- INT16 × INT16 mode of D&C MAC（v2 考慮，見 Appendix A）
- Asymmetric multi-precision operations（e.g. INT4 × INT8，Devic Table Ib 有，本專題看 Q7 教授裁定）
- DVFS

> ⚠️ **Workload 註**：Eyeriss v2 paper Section V 實際 benchmark 的是 dense + sparse AlexNet 與 MobileNet (width multiplier 0.5, input 128×128)。GoogLeNet 出現在 Fig. 2 的 data reuse analysis 但不在 Section V post-place-and-route benchmark。若教授要求 GoogLeNet，可視為 extended workload；若追求與 Eyeriss v2 直接可比，應以 AlexNet + MobileNet 為主。

### Eyeriss v2 Spad / Cluster Reference Table

**Source**: Eyeriss v2 (JETCAS 2019), Section II (Table II), Section IV-A (Fig. 17 PE architecture), Section V (Table IV specifications).

**PE spad sizes (Eyeriss v2 sparse PE, from Fig. 17 + Table IV)**:

| Spad | Size | Storage type | Bytes/PE | Purpose |
|---|---|---|---|---|
| iact addr | 9 × 4b | Register | 4.5 B | CSC address vector |
| iact data | 16 × 12b | Register | 24 B | iact data (8b) + count (4b) |
| weight addr | 16 × 7b | Register | 14 B | CSC address vector |
| weight data | 96 × 24b | SRAM | 288 B | 2 weights/word × SIMD-2 (= 192×12b 非 SIMD 等效) |
| psum | 32 × 20b | Register | 80 B | Partial sum (20b fixed) |

> Max iact window = 16, max weight matrix = 96 × (24b/12b) = 192, max M0 = 32.

**Cluster hierarchy (Eyeriss v2, from Table II + Table IV)**:

| Level | Composition |
|---|---|
| Cluster array | 8×2 PE clusters + 8×2 GLB clusters + 8×2 router clusters |
| PE cluster | 3×4 PEs = **12 PEs/cluster** |
| GLB cluster | **12 KB total**: iact 3×1.5 kB SRAM = 4.5 kB; psum 4×1.875 kB SRAM = 7.5 kB |
| Weight path | 不經 GLB；router → PE spad 直接寫入 |
| Total PEs | **192** (= 16 clusters × 12 PE) |
| Total GLB | **192 KB** |
| Total on-chip SRAM | 246 KB |
| Clock | 200 MHz (TSMC 65nm LP) |
| Peak throughput | 153.6 GOPS |
| Precision | iact/weight: 8b fixed; psum: 20b fixed |
| MAC per PE | 2 (SIMD-2) |

**Router port specs (from Table II)**:
- iact routers: 3 per cluster, 4 src/dst ports, 24b/port
- weight routers: 3 per cluster, 2 src/dst ports, 24b/port
- psum routers: 4 per cluster, 3 src/dst ports, 40b/port

**Eyeriss v1 spad sizes (dense, no CSC)** — 作為 non-sparse 設計對比：

| Spad | Size | Storage |
|---|---|---|
| Filter | 224 × 16b | SRAM |
| Ifmap | 12 × 16b | Register |
| Psum | 24 × 16b | Register |

Source: Eyeriss v1 (JSSC 2017), Section IV-C. Datapath = 16-bit multiplier, 32→16 truncation.

**RS spad sizing rule (Eyeriss v1, Section III)**:

> 最小 spad capacity 只取決於 filter row size S：
> - Weight spad: S entries（一個 filter row）
> - Ifmap spad: S entries（一個 sliding window）
> - Psum spad: 1 entry
>
> 加上 p/q 擴展（PE 內多 primitive）：
> - Weight spad: p × q × S
> - Ifmap spad: q × S
> - Psum spad: p
>
> AlexNet filter S values: **CONV1 S=11**, CONV2 S=5, CONV3-5 S=3

### 本專題初步 spad 選擇（**advice，不是 source**）

v1 **包含** sparse CSC → CSC addr spads 需實作（跟 Eyeriss v2 Fig. 17 一致）。
加入 multi-precision (INT2/4/8/FP16) → data spad 寬度需 ≥ 16b，每 entry 可裝不同數量的 operand（INT2 ×8, INT4 ×4, INT8 ×2, FP16 ×1）。

| Spad | 建議 size | 理由 |
|---|---|---|
| iact addr spad | 9 × 4b (register) | 跟 Eyeriss v2 一樣 |
| iact data spad | 16 × 16b (register) | Eyeriss v2 是 16×12b (8b data + 4b count)；本專題寬度升到 16b 容 FP16，每 entry 支援 packed multi-precision; count field 4b 另外 |
| weight addr spad | 16 × 7b (register) | 跟 Eyeriss v2 一樣 |
| weight data spad | 192 × 16b 或縮小後再定 | Eyeriss v2 非 SIMD 等效為 192×12b；本專題寬度 16b 容 FP16 + packed INT4/INT2 |
| psum spad | 32 × 32b (register) | Eyeriss v2 的 20b 不夠放 FP16/FP32 accumulator；32b 保留餘裕 |

> ⚠️ **PARKED (Phase 2 Week 7)**：以上是以 Eyeriss v2 為底 + multi-precision 需求推出來的 **建議**。Phase 2 寫 `pe_control.v` 前要定：
> - CSC count field 在 FP16 / INT4 / INT2 mode 下如何定義（packed element 之間的 position 需不需要 count）
> - 每 spad entry 的 element packing format per mode
> - Spad addressing per mode (INT2 mode 一個 entry = 8 operands，addressing 複雜度 ↑)

---

## 3. Architecture Overview

### Top-level block diagram
> ⚠️ **Day 4 要畫**：Architecture 草圖 v0.1 — cluster 數、PE 數、GLB / NoC 連接、DDR / AXI 接口。本專題規模可小於 Eyeriss v2 的 192 PEs（FPGA 容量限制），實際數字 Day 4 後決定。

### PE 內部組件
- MAC unit (reconfigurable multi-precision, INT2/4/8/FP16) — 詳見下方
- Weight spad / iact spad / psum spad + **CSC addr spads** (iact addr / weight addr)
- **CSC decode logic**: iact-first-then-weight read ordering + zero-skip (依 Eyeriss v2 Fig. 17 的 7-pipeline-stage sparse PE 設計)
- **Multi-precision packing/unpacking**: spad entry 跟 MAC operand 之間的 bit slicing
- Control logic（含 mode select）

### MAC datapath — single D&C design (`mult_16x16_dnc.v`)

採用 Devic 2021 的 Divide-and-Conquer 原則：**64 顆 2-bit × 2-bit unsigned multiplier (`mult_2x2`) 排成 8×8 grid + 2-input adder tree + mode mask + output selector**。所有 mode 共用同一份 RTL。

**v1 modes (Phase 1 Week 3-4 要完成)**:

| Mode | 用途 | 啟用 2×2 unit 數 | SIMD-ness | Output |
|---|---|---|---|---|
| `MODE_INT2` | 8× INT2 × INT2 parallel | 8 of 64 (對角 lane) | **8-wide** | 8 × 4b = 32b |
| `MODE_INT4` | 4× INT4 × INT4 parallel | 16 of 64 (4 個 2×2 block) | **4-wide** | 4 × 8b = 32b |
| `MODE_INT8` | 2× INT8 × INT8 parallel | 32 of 64 (2 個 4×4 block) | **2-wide** | 2 × 16b = 32b |
| `MODE_FP16_MANT` | 1× 11×11 mantissa (12×12 padded) | 36 of 64 (A[0..5] × B[0..5]) | 1 | 22 bits |

**為什麼小精度 naturally SIMD**：16-bit datapath 可以 pack 多個小 operand（INT8 ×2, INT4 ×4, INT2 ×8），Devic D&C 架構天然允許平行計算 — 這不是 add-on，是 Devic 原則的直接結果（Devic Table Ib 在 32-bit datapath 展示過）。本專題在 16-bit datapath 上得到減半的 SIMD 寬度。

**L vs D attribute toggle**:
- L version: 整個 `mult_16x16_dnc.v` module 加 `(* use_dsp = "no" *)`
- D version: 同一份 code，將 attribute 拿掉或設 `"yes"`，Vivado 自動 infer DSP48E2
- Synth report 驗證：L version DSP count = 0；D version DSP count > 0

### FP16 外圍 (Phase 1 Week 5)

FP16 mantissa 11×11 mode 之外，FP16 unit 還需要：
- `fp16_unpack.v`：extract sign / exp / mantissa，加 implicit leading 1，detect zero / inf / NaN
- `sign_xor.v`
- `exp_adder.v`：6-bit adder + bias (15) subtract
- `normalize.v`：priority encoder + 1-bit shift
- `round.v`：round-to-nearest-even (guard / round / sticky)
- `fp16_pack.v`：pack + overflow/underflow exception
- `fp16_mult_top.v`：串起上述，mantissa 部分 call `mult_16x16_dnc` with `MODE_FP16_MANT`

Scope 簡化：denormal input → flush to zero；NaN propagation → 做；RNE only。

> ⚠️ **PARKED (Phase 1 Week 5)**：FP16 mantissa 11×11 用 2×2 units 拼有兩種方案：
> - (a) padding 到 12×12（主選，v1 走這個，整合在 `mult_16x16_dnc` MODE_FP16_MANT）
> - (b) 11×11 edge-optimized（獨立對照 module，需不同寬度 primitive）
>
> v1 先走 (a)。(b) 若 Week 5 有時間再做對比 synth，當作 report 的 micro-benchmark。

> ⚠️ **需查 Xilinx UG579**：DSP48E2 multiplier 具體位寬，確認 D version 下 11×11 真的 fit single DSP。

### Precision switching mode

**預設 Option A: Static per-layer**（本專題 advice）
- Mode 由 Zynq PS 在每層開始前設定一次
- PE 內 mode signal 當 mux select
- Control simple, spad / NoC 不付切換代價, timing closure easier

**備選 Option B: Dynamic per-cycle**
- Mode signal 與 data 一起 pipeline
- Support fine-grained mixed precision（outlier-aware quantization 等）
- 代價：PE area ~2×, spad 寬度要用較大 mode (16b) 為基準, verification matrix 爆炸

> ⚠️ **要問教授**：確認 Option A 是否符合「reconfigurable」的預期 (Section 6, Q3)。

### Multi-level RF hierarchy
- **Level 0 (PE spad)**: weight / iact / psum spad + CSC addr spads — 詳見 Section 2 表
- **Level 1 (cluster GLB)**: 12 KB/cluster（參照 Eyeriss v2）
- **Level 2 (off-chip DDR via AXI)**: workload 資料來源

### HM-NoC 4 modes (Phase 4)

依 Eyeriss v2 Section III：

| Mode | 行為 | 典型 use case |
|---|---|---|
| Unicast (high bandwidth) | 每個 GLB bank 獨立送資料給 PE cluster | 無 reuse 的 layer (e.g. FC) |
| Broadcast (high reuse) | 同一 source 送給所有 cluster 的所有 PE | DW CONV 的 weight |
| Grouped-multicast | 一組 PE cluster 共享 source | 一般 CONV 的 iact 或 weight |
| Interleaved-multicast | 跨 cluster 交錯 multicast | 一般 CONV 的另一邊 |

三種 data type（iact / weight / psum）各有獨立 HM-NoC，但 psum NoC 簡化（只縱向 accumulate，見 Eyeriss v2 Section III-C-3）。每種 data type 的 mode 支援可能略有不同，Phase 4 設計時再細化。

---

## 4. Implementation Plan

Milestone 層級。詳細 day-by-day 由 task tracker 另管。

| Phase | 週數 | 累積 | 主要 deliverable | 關鍵決策點 |
|---|---|---|---|---|
| 0 Foundation | 2 | W2 | Design notes v0.1；architecture 草圖；spad 表；Devic 讀通 | PE/cluster 規模；OpenEye 使用程度 |
| 1 MAC | 4 | W6 | ⭐ Reconfigurable multi-precision MAC (INT2/4/8/FP16) L+D synth 完畢 | FP16 accumulator 精度；L vs D 比較欄位 |
| 2 Single PE (**含 sparse CSC + multi-precision packing**) | **4** | W10 | PE 通過 1D convolution testbench (4 precisions × dense/sparse) | Spad packing final；CSC decode pipeline 深度；dual-port 必要性 |
| 3 Cluster | 3 | W13 | 單一 cluster 通過一層 CONV | Local NoC topology |
| 4 Multi-cluster + **full HM-NoC 4 modes** | **4** | W17 | Multi-cluster 通過一層 CONV，4 modes 皆驗證過 | Cluster 數定稿；mode selector / arbitration 設計 |
| 5 Memory hierarchy | 2 | W19 | DDR + DMA + double-buffering | AXI config |
| 6 FPGA bring-up | 3 | W22 | 真實硬體通過測試 | Timing closure iteration |
| 7 Evaluation | 3 | W25 | Benchmark + 分析 | 對比對象敲定 |
| 8 Report | 2 | W27 | 報告定稿 | — |

**總計 27 週** ≈ 2 學期 剛好（1 學期不可能）

> ⚠️ **Scope creep 累計警告**：v0.1 (24 wk) → v0.3 (26 wk, +CSC +4 NoC modes) → v0.4 (27 wk, +INT4/INT2 multi-precision)。Phase 2 現在要 cover 4 precision × dense/sparse = 8 個 PE testbench 組合，+1 wk 是保守估計；若實作中發現 CSC × multi-precision 的 count/addressing 比預期複雜，可能再 +1-2 wk → 28-29 wk。**強烈建議第一次 meeting 跟教授 confirm 時程範圍，並決定 Q4 fallback trigger。**

### Phase 1 細排 (Week 3-6) — multi-precision modes 加進 Week 3-4

| Week | 目標 | 主要 deliverable |
|---|---|---|
| 3 | `mult_16x16_dnc.v` v1 骨架 (MODE_INT8 + mode mux 架構) + Python golden + unit testbench | INT8 mode 窮舉綠；mode selector 架構定下來 |
| 4 | 擴充 MODE_INT4 + MODE_INT2 + MODE_FP16_MANT；每個 mode 窮舉/大量 random testbench | 4 modes 全綠；第一次 Vivado synth (比較不同 mode 用的 LUT) |
| 5 | FP16 外圍 (unpack, sign_xor, exp_adder, normalize, round, pack, fp16_mult_top) + 完整 FP16 multiplier testbench 跟 `numpy.float16` 對 | FP16 乘法通過（RNE, 不含 denormal） |
| 6 | `mac_top.v`：multiplier + accumulator + L vs D attribute 切換 + synth 對比 | INT MAC + FP16 MAC 通過；L vs D area/fmax 對比表 |

---

## 5. Evaluation Plan

### Research claims → metrics → experiments

| Claim | Metric | Experiment | Baseline |
|---|---|---|---|
| C1: Reconfigurable PE 能正確執行所有 4 個 precision mode | Functional pass rate vs reference | Testbench + end-to-end CONV layer per precision | Python golden model (numpy per precision + numpy.float16) |
| C2: Multi-precision + FP16 overhead 可接受 | Area / fmax / power 相對於單一精度 PE | Vivado synth + implementation | 若 OpenEye 使用程度 OK，拿它 INT8-only 當對照 |
| C3: 不同 FPGA mapping strategy 影響可量化 | Area / fmax / power 差異 | L vs D 版本對比 (同 RTL, attribute 切換) | 彼此互為對照 |
| C4: Sparse PE 的 speedup | 相對 dense PE 的 cycle 數 / throughput | Sparse vs dense AlexNet CONV layer | Dense 版本本專題自己做對照 |
| C5: 低精度 mode 的 throughput scaling | GOPS at INT2 vs INT4 vs INT8 | 跑同一層 CONV with 4 precisions | 彼此互為對照（期待 INT2 = 4× INT8 throughput，Devic SIMD scaling） |
| C6: 整個 accelerator 可處理 Eyeriss v2 benchmark | Throughput (GOPS), latency, utilization | AlexNet / MobileNet CONV layers (含 sparse) | Eyeriss v2 paper 數字（註明 FPGA vs ASIC 差異） |

### L vs D fair comparison methodology

| 項目 | 控制方式 |
|---|---|
| Source RTL | **完全相同**，差別只在 top-level attribute |
| LUT / FF 數 | Vivado post-implementation report |
| DSP 數 | L: `(* use_dsp = "no" *)` + synth report 驗 DSP = 0；D: `use_dsp = "yes"` 或讓 Vivado auto-infer |
| BRAM 數 | 兩版本 spad 用相同 inference 策略 |
| fmax | 相同 clock constraint, 相同 implementation strategy |
| Dynamic power | Vivado power estimator, 相同 switching activity |
| 相對面積換算 | **PARKED (Phase 1 Week 6 前)** 要決定 LUT ↔ DSP 等值換算（例如全部 → slice，或分別列出不換算） |

### Platform fairness note
Devic 2021 與 Eyeriss v2 數字來自 ASIC (65nm)，本專題是 FPGA。對比時只比 **relative tradeoff**（例如 FP16/INT8 的 area ratio），不比絕對面積 / 功耗。此外 Devic 2021 是 32-bit CPU MAC，本專題是 16-bit accelerator PE MAC + FP16 extension — 跟 Devic 比時只比 D&C 原則的 scaling behavior，不比絕對數字。

---

## 6. Open Questions for Professor

按 priority 排序。

### Q1: OpenEye code 使用方式
Penny 已自行決定「不 fork code，但 architecture 可參考」— 跟教授原本「可參考但 RTL 自寫」一致。**此 Q 已自答，meeting 時口頭確認即可。**

> Note: `mult_16x16_dnc.v` 是遵循 Devic 2021 原則**自己寫**的，不涉及 OpenEye fork 問題。

### Q2: FP16 accumulator 精度
用 FP16（面積小、accumulation accuracy 損失）還是 FP32（面積大、保留 full precision）？影響 psum spad 寬度與 output 接到下一層的格式。

### Q3: Precision switching granularity
Static per-layer（本專題預設，Section 3）vs dynamic per-cycle？請確認教授對「reconfigurable」的預期與本專題一致。

### Q4: Scope fallback trigger
**v0.4 scope 累計 ↑ 後，fallback trigger 需重估**。若 Week 17 full multi-cluster + HM-NoC 4 modes + 4 precision 未全部通過 testbench，教授接受以下哪種縮法：
- (a) 跳過 DDR，workload 塞 on-chip BRAM
- (b) 跳過 real hardware bring-up，停在 post-impl simulation
- (c) HM-NoC mode 縮回 broadcast + unicast
- (d) Sparse CSC 保留但只做 iact，weight 保持 dense
- (e) Precision 縮：先放棄 INT2，保 INT4/INT8/FP16
- (f) 其他

### Q5 (**v0.3 新增**): CSC × multi-precision 的 count field 設計？
原 Eyeriss v2 sparse PE 的 CSC data spad 是 12b = 8b data + 4b count。本專題 multi-precision 下：
- INT8: 8b data + 4b count（原本）
- INT4: 4b data × 2 packed + count 怎麼算？
- INT2: 2b data × 4 packed + count 怎麼算？
- FP16: 16b data + 4b count（spad 升到 20b）

請教授裁定 count field 要跟 element 綁定還是跟 spad entry 綁定。

### Q6 (**v0.3，v0.4 更新**): SIMD per-mode width 的預期
Devic D&C 自然給出 small-precision SIMD（INT2 = 8-wide, INT4 = 4-wide, INT8 = 2-wide），這是 current plan 的設計。確認教授接受：
- INT8 mode = **2 MACs per cycle**（matches Eyeriss v2 原生 SIMD-2 的 throughput）
- INT4 mode = 4 MACs per cycle
- INT2 mode = 8 MACs per cycle
- FP16 mode = 1 MAC per cycle

**或**：教授希望所有精度都 1 MAC/cycle，SIMD 當另一個 orthogonal 選項？

### Q7 (**v0.4 新增**): Asymmetric multi-precision 要不要支援？
Devic Table Ib 支援 asymmetric (e.g. INT4 × INT8, INT2 × INT4) — 一邊 weight 一個精度，另一邊 iact 另一個精度。
- 做 → MAC datapath 多更多 mode；AdaBits (Jin et al. 2019) 等 mixed-precision quantization 可以用
- 不做 → symmetric only (INT2×INT2, INT4×INT4, INT8×INT8, FP16×FP16)，Phase 1 工作量 cap
- 影響 MAC 的 mode 數 + output selector 複雜度

---

## Appendix A: Parked Items

| Parked item | 觸發 phase | 要做什麼 |
|---|---|---|
| FP16 mantissa 11×11 的 (b) 11×11 edge-optimized 對照版 | Phase 1 Week 5 若時間足 | 寫獨立 module，跟 v1 (a) padded 版對比 PP 數 + LUT 數 |
| Asymmetric multi-precision modes (per Devic Table Ib) | Q7 教授答覆後決定 | 若 → 做，加入 `MODE_INT2_INT4` / `MODE_INT4_INT8` etc. 到 Week 4 |
| `MODE_INT16` of D&C MAC | Phase 1 Week 4+ 或 stretch goal | 擴充 `mult_16x16_dnc.v`，可能用於 psum accumulator |
| L vs D 公平比較的 methodology（area 換算法） | Phase 1 Week 6 前 | 定 evaluation table 欄位與 LUT↔DSP 換算 |
| Spad size + packing final tuning | Phase 2 Week 7 | 根據 target workload + precision switching mode + CSC/multi-precision interaction 決定；驗 dual-port 必要性 |
| DSP48E2 具體 multiplier 位寬確認 | Phase 1 Week 6 | 查 Xilinx UG579，確認 signed/unsigned 位寬差異 |
| Verilog → FPGA 工具流程細節（我能決定 vs 自動） | Phase 1 Week 3 Day 5 (第一次 synth) | 第一次 synth 時實際跑過一次，記下 flow |

---

## Appendix B: Key References

| Paper | 用途 | 與本專題關係 |
|---|---|---|
| Chen et al., Eyeriss, JSSC 2017 | Original RS dataflow + spad sizing rule | 架構根基 |
| Chen et al., Eyeriss v2, JETCAS 2019 | Primary architecture baseline (cluster, HM-NoC 4 modes, sparse PE) | 直接 baseline — Phase 2 (sparse PE) + Phase 4 (HM-NoC) 都照這篇做 |
| **Devic et al., NEWCAS 2021** | 2×2 D&C MAC for 32-bit integer CPU (2b-32b, SIMD, asymmetric) | **本專題 MAC 原則**；paper 無 FP，本專題 scale 到 16-bit + 加 FP16 mantissa mode + 保留 multi-precision + SIMD |
| Devic et al., JLPEA 2023 | Timeloop/Accelergy 評估方法學 | Phase 7 evaluation 參考 |
| OpenEye (arXiv 2606.01450) | Architecture reference（不 fork code） | PE / cluster / NoC 層架構參考 |
| HMSA, ACM TRETS 2025 | FPGA mixed-precision D-MAC/L-MAC 參考 | L vs D 比較的 related work |
| XtraMAC, arXiv 2605.06052 | Unified INT+FP MAC on DSP48E2 | FP16 on DSP 參考 |
| Xilinx UG579 | DSP48E2 datasheet (PARKED, Phase 1) | 查位寬 + attribute |

---

## Appendix C: File / Directory Architecture

```
reconfigurable-pe/
├── rtl/
│   ├── mac/
│   │   ├── mult_2x2.v              # Primitive 2b×2b unsigned multiplier
│   │   ├── mult_16x16_dnc.v        # Devic-style D&C multiplier
│   │   │                           # v1 modes: INT2, INT4, INT8, FP16_MANT
│   │   │                           # v2 modes: INT16, asymmetric (Q7)
│   │   ├── fp16/
│   │   │   ├── fp16_unpack.v
│   │   │   ├── sign_xor.v
│   │   │   ├── exp_adder.v
│   │   │   ├── normalize.v
│   │   │   ├── round.v
│   │   │   └── fp16_pack.v
│   │   ├── fp16_mult_top.v         # Wraps mult_16x16_dnc (FP16_MANT) + fp16/*
│   │   └── mac_top.v               # Multiplier (INT or FP) + accumulator
│   ├── pe/
│   │   ├── spad_weight_data.v
│   │   ├── spad_weight_addr.v      # CSC addr spad
│   │   ├── spad_iact_data.v
│   │   ├── spad_iact_addr.v        # CSC addr spad
│   │   ├── spad_psum.v
│   │   ├── precision_packer.v      # Multi-precision pack/unpack (v0.4 新增)
│   │   ├── csc_decode.v            # CSC decode + zero-skip FSM
│   │   ├── pe_control.v            # 7-pipeline-stage sparse PE control
│   │   └── pe_top.v
│   ├── cluster/
│   │   ├── glb.v
│   │   ├── glb_control.v
│   │   ├── noc_local.v             # all-to-all NoC between router cluster & PEs
│   │   └── cluster_top.v
│   ├── noc/
│   │   ├── noc_mesh_iact.v         # HM-NoC for iacts (4 modes)
│   │   ├── noc_mesh_weight.v       # HM-NoC for weights (4 modes)
│   │   ├── noc_mesh_psum.v         # HM-NoC for psums (vertical accumulate only)
│   │   └── noc_mode_control.v      # Mode selector & arbitration
│   ├── mem/
│   │   └── dma_engine.v            # Phase 5: DDR ↔ GLB
│   └── top/
│       └── accelerator_top.v
├── tb/
│   ├── unit/                       # 單一 module unit tests
│   │   ├── mult_2x2_tb.v
│   │   ├── mult_16x16_dnc_int2_tb.v    # v0.4 新增
│   │   ├── mult_16x16_dnc_int4_tb.v    # v0.4 新增
│   │   ├── mult_16x16_dnc_int8_tb.v
│   │   ├── mult_16x16_dnc_fp16mant_tb.v
│   │   ├── fp16_unpack_tb.v
│   │   ├── exp_adder_tb.v
│   │   ├── normalize_tb.v
│   │   ├── round_tb.v
│   │   ├── fp16_mult_top_tb.v
│   │   ├── mac_top_tb.v
│   │   ├── csc_decode_tb.v
│   │   ├── precision_packer_tb.v   # v0.4 新增
│   │   └── spad_*_tb.v
│   ├── pe/
│   │   ├── pe_dense_1d_conv_tb.v   # dense 版，先綠
│   │   └── pe_sparse_1d_conv_tb.v  # sparse CSC 版
│   ├── cluster/
│   │   └── cluster_conv_tb.v
│   └── top/
│       ├── top_conv_tb.v
│       └── noc_modes_tb.v          # 4 modes 各自 verify
├── golden/                         # Python reference models
│   ├── mult_2x2.py
│   ├── mult_16x16_dnc.py           # Covers INT2 + INT4 + INT8 + FP16_MANT (v0.4 擴充)
│   ├── fp16_mult.py                # Full FP16 multiply reference (RNE)
│   ├── csc_encode.py               # Encode dense tensor → CSC format
│   ├── csc_decode.py               # Decode CSC → dense (驗證用)
│   ├── precision_pack.py           # Multi-precision pack/unpack reference (v0.4 新增)
│   ├── conv.py                     # Conv-layer level reference (dense + sparse + per-precision)
│   └── requirements.txt            # numpy
├── sim/
│   ├── Makefile                    # iverilog targets per testbench
│   └── scripts/
│       └── run_all.sh
├── syn/
│   ├── vivado_scripts/
│   │   ├── synth_L.tcl             # L version: use_dsp=no
│   │   ├── synth_D.tcl             # D version: use_dsp=yes
│   │   └── impl.tcl
│   └── constraints/
│       └── timing.xdc
├── docs/
│   ├── plan-v0.1.md                # 本文件 (或 project doc 連結)
│   ├── devic-reading-notes.md      # Devic 2021 讀書筆記
│   ├── eyeriss-v2-reading-notes.md
│   └── notes/                      # 其他隨筆
└── .gitignore                      # 忽略 build/, Vivado 中間檔 (.jou, .log, .cache, etc.)
```

### 已刪除 / 併入的檔案

| 舊名 (plan v0.1) | 新位置 | 原因 |
|---|---|---|
| `rtl/mac/mult_int8.v` | `mult_16x16_dnc.v` MODE_INT8 | Devic D&C 統一 |
| `rtl/mac/mult_int16.v` | `mult_16x16_dnc.v` MODE_INT16 (v2) | 同上 |
| `rtl/mac/mant_mult_11x11.v` | `mult_16x16_dnc.v` MODE_FP16_MANT | 同上 |
| `tb/mult_int8_tb.v` | `tb/unit/mult_16x16_dnc_int8_tb.v` | 包 wrapper，塞 mode=INT8 |

### 命名約定
- Verilog module 名 = 檔名 (去 `.v`)
- Testbench suffix: `_tb.v`
- 一個檔案一個 top-level module
- `golden/` 的 Python module 跟對應的 Verilog module 同名（底線分隔，不加副檔名變成 `mult_2x2.py` ↔ `mult_2x2.v`）
