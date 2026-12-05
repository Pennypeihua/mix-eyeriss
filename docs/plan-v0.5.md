# 專題計畫 v0.5

**Date**: 2026-10-13 (updated from 2026-10-06)
**Status**: Draft — 給 Penny 自己 track 用 + 給教授 meeting 用

**v0.1 → v0.2 changes**: Devic 2021 全文讀完後重新定位 MAC 架構 (single D&C datapath, 不是 L / D 兩份獨立 RTL)。Phase 1 Week 3-6 任務重排。新增 Appendix C: File Architecture。

**v0.2 → v0.3 changes**: 依教授指示 scope ↑ — **Sparse CSC compression** 與 **Full HM-NoC 4 modes** 改回 in scope（依 Eyeriss v2）。Phase 2 (+1 wk), Phase 4 (+1 wk)，總週數 24 → 26。Spad table 加回 CSC addr spads。新增 Q5, Q6 待教授確認。

**v0.3 → v0.4 changes**: 教授給的題目是 **multi-precision**，INT4 + INT2 加入 in scope。MAC datapath 增加 `MODE_INT4` + `MODE_INT2`；naturally 得到 SIMD。Phase 2 (+1 wk)，總週數 26 → 27。Q6 內涵改變；新增 Q7。

**v0.4 → v0.5 changes**（本次，最大一次架構修正）:
1. **MAC datapath 從「mode mask」改為「fixed-wiring D&C tree + output selector tap」** —— 看過 Devic Fig. 3 後確認 mask 寫法是錯的。Section 3 整段改寫。
2. `MODE_FP16_MANT` **刪除**，改為 `MODE_W16`；FP16 mantissa 用 zero-padding 走同一個 tap。
3. `MODE_INT16` 從 Appendix A parked 移出 —— 它就是 `MODE_W16`，現在免費。
4. 新增 **signed 需求**（依 Eyeriss v2 Section II），確認 signed 必須做在 datapath 內。
5. Q2 內涵澄清、Q6 / Q7 改寫、**新增 Q8**（psum spad 的 SIMD scaling 成本）。
6. 新增 Section 3.1 **Interface freeze (`defines.vh`)**。
7. Architecture 草圖**已完成**（Figma）；**target FPGA part 列為未決阻塞項**。
8. Appendix A / B / C 更新。
9. **總週數不變（27 週）** —— FP16 mantissa 簡化省下的工時，被 signed 的額外工作抵銷，淨值未估。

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
- **Secondary**: 將 Devic 2021 的 Divide-and-Conquer MAC 原則從 32-bit integer CPU MAC 擴展到 FPGA accelerator PE，並加入 **FP16 支援與 signed 處理** — Devic 原文無 FP、**亦完全無 signed**
- Multi-level RF hierarchy 延用 Eyeriss v2 兩層架構（PE spad + cluster GLB）+ off-chip DDR 作為第三層；本專題不新增 RF level
- 在 Xilinx FPGA 上實作、驗證、評估

### Note on L vs D
L version (LUT-only) 與 D version (DSP48 mixed) 是 **evaluation methodology**，不是 contribution 本身。**同一份 RTL (`mult_16x16_dnc.v`)**，只在 `(* use_dsp *)` attribute 切換 — 不是兩份獨立 datapath。

---

## 2. Scope

### In scope
- Reconfigurable **multi-precision MAC**：INT2 / INT4 / INT8 / FP16，single fixed-wiring D&C tree，L / D 用 attribute toggle
  - 小精度 modes 的 SIMD 是**結構必然**（INT2 = 8-wide, INT4 = 4-wide, INT8 = 2-wide），不是可選項（見 Section 3）
  - **INT16 (`MODE_W16`) 免費包含** —— 它是樹頂 tap，FP16 mantissa 也走它
- **Signed multiplication**（v0.5 新增為明確 scope 項）：依 Eyeriss v2，iact 可設定 signed/unsigned
- **Sparse CSC compression** for iact + weight（依 Eyeriss v2 Section IV sparse PE 設計）
- Single PE with multi-level spad (weight / iact / psum + CSC addr spads)，支援 multi-precision packing
- PE cluster + cluster GLB (依 Eyeriss v2)
- Local NoC within cluster
- Multi-cluster + **full HM-NoC 4 modes**
- DRAM / DDR interface via Zynq PS DDR controller + AXI
- Target workloads: AlexNet, (GoogLeNet,) MobileNet
- FPGA bring-up（bitstream 燒進板子跑）

### Out of scope (v1)
- BF16（stretch goal）
- ~~INT16 × INT16 mode~~ → **已移入 in scope**（`MODE_W16`，v0.5）
- Asymmetric multi-precision operations → **結構上已免費存在**（奇數層 tap），接不接線看 Q7
- DVFS

> ⚠️ **Workload 註**：Eyeriss v2 paper Section V 實際 benchmark 的是 dense + sparse AlexNet 與 MobileNet (width multiplier 0.5, input 128×128)。GoogLeNet 出現在 Fig. 2 的 data reuse analysis 但不在 Section V post-place-and-route benchmark。若追求與 Eyeriss v2 直接可比，應以 AlexNet + MobileNet 為主。

> 🚫 **未決阻塞項（v0.5 新增）**：**target FPGA 板子 / part 尚未決定**。它卡住：所有 synth 與 implementation、BRAM inference 策略、DSP48E1 vs E2 的位寬確認（Appendix A）、cluster 數 / PE 數的容量上限。優先序高於多數 parked item。

### Eyeriss v2 Spad / Cluster Reference Table

**Source**: Eyeriss v2 (JETCAS 2019), Section II (Table II), Section IV-A (Fig. 17 PE architecture), Section V (Table IV specifications).

**PE spad sizes (Eyeriss v2 sparse PE, from Fig. 17 + Table IV)**:

| Spad | Size | Storage type | Bytes/PE | Purpose |
|---|---|---|---|---|
| iact addr | 9 × 4b | Register | 4.5 B | CSC address vector |
| iact data | 16 × 12b | Register | 24 B | iact data (8b) + count (4b) |
| weight addr | 16 × 7b | Register | 14 B | CSC address vector |
| weight data | 96 × 24b | SRAM | 288 B | 2 weights/entry × SIMD-2 |
| psum | 32 × 20b | Register | 80 B | Partial sum (20b fixed) |

> Max iact window = 16, max weight matrix = 96 × (24b/12b) = 192, max M0 = 32.
> **PE 面積分佈（Fig. 18）**：psum scratchpad 佔 **33.6%**，MAC unit < 5%。→ 這是 Q8 的根據。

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
| Precision | iact/weight: 8b fixed（**iact 可設定 signed/unsigned**）; psum: 20b fixed |
| MAC per PE | 2 (SIMD-2，實作為兩份實體 MAC，非 lane-splitting) |

**Router port specs (from Table II)**:
- iact routers: 3 per cluster, 4 src/dst ports, 24b/port
- weight routers: 3 per cluster, 2 src/dst ports, 24b/port
- psum routers: 4 per cluster, 3 src/dst ports, 40b/port

**Eyeriss v1 spad sizes (dense, no CSC)**:

| Spad | Size | Storage |
|---|---|---|
| Filter | 224 × 16b | SRAM |
| Ifmap | 12 × 16b | Register |
| Psum | 24 × 16b | Register |

Source: Eyeriss v1 (JSSC 2017), Section IV-C。Datapath = 16-bit multiplier, 32→16 truncation，**未提 signed/unsigned**。

**RS spad sizing rule (Eyeriss v1, Section III)**:

> 最小 spad capacity 只取決於 filter row size S：
> - Weight spad: S entries；Ifmap spad: S entries；Psum spad: 1 entry
> - 加上 p/q 擴展：Weight p×q×S；Ifmap q×S；Psum p
>
> AlexNet filter S values: **CONV1 S=11**, CONV2 S=5, CONV3-5 S=3

### 本專題初步 spad 選擇（**advice，不是 source**）

| Spad | 建議 size | 理由 |
|---|---|---|
| iact addr spad | 9 × 4b (register) | 跟 Eyeriss v2 一樣 |
| iact data spad | 16 × 16b (register) | 寬度升到 16b 容 FP16 + packed multi-precision；count field 4b 另外 |
| weight addr spad | 16 × 7b (register) | 跟 Eyeriss v2 一樣 |
| weight data spad | 192 × 16b 或縮小後再定 | 寬度 16b 容 FP16 + packed INT4/INT2 |
| psum spad | **PENDING (Q2)** | plan 建議 32 × 32b；`defines.vh` 暫用 Eyeriss v2 原值 **20b** 作 placeholder。兩者不一致是刻意的 —— Q2 答覆後統一 |

> ⚠️ **PARKED (Phase 2 Week 7)**：Phase 2 寫 `pe_control.v` 前要定：
> - CSC count field 在 FP16 / INT4 / INT2 mode 下如何定義（Q5）
> - 每 spad entry 的 element packing format per mode
> - Spad addressing per mode（INT2 一個 entry = 8 operands）
> - **psum spad 的 port 數 / 頻寬是否撐得住 SIMD-8（Q8）**

---

## 3. Architecture Overview

### Top-level block diagram
✅ **已完成（2026-10-13）**：Figma design file "Eyeriss v2 Top-Level Architecture"，含 off-chip DRAM、FPGA memory interface（DMA / AXI4 / DDR controller，標為 TBD）、top-level control、8×2 cluster array（GLB / Router / PE 三層 tile）、mesh 連線、單一 cluster 展開圖、Table IV 規格表、legend。

> ⚠️ **圖上仍為 TBD**：本專題自己的 cluster 數 / PE 數、FPGA 板子選擇、multi-precision 對 NoC 結構的影響。

### PE 內部組件
- MAC unit (reconfigurable multi-precision, INT2/4/8/W16，FP16 走 W16 tap)
- Weight spad / iact spad / psum spad + **CSC addr spads**
- **CSC decode logic**: iact-first-then-weight read ordering + zero-skip（依 Eyeriss v2 Fig. 17 的 7-pipeline-stage sparse PE）
- **Multi-precision packing/unpacking**
- Control logic（含 mode select）

> **依賴分析（Eyeriss v2 Section IV-A, Fig. 17）**：7 個 pipeline stage 中，前 2 stage 從 iact addr/data spad 抓非零 iact，接下來 3 stage 用 weight addr spad 定位並讀出 weight column，**最後 2 stage 才做 MAC**。read dependency 全部發生在前 5 stage。→ stage 1–5 的開發不依賴 MAC 定案。

---

### 3.1 Interface freeze — `rtl/include/defines.vh`（v0.5 新增）

開工前先凍結 MAC 與 PE control 之間的介面，讓 stage 1–5 對著介面寫，MAC 定案後直接插入。檔案以三種標記區分：

| 標記 | 意義 |
|---|---|
| `SETTLED` | 已定案，可直接依賴 |
| `PENDING` | 待教授裁定，留佔位，不得在其他 module 硬編 |
| `PROPOSAL` | 尚未討論過的設計（目前只有握手訊號），改動影響範圍限於該介面 |

目前 PENDING 的三項：signed 控制腳（卡 signed 決策）、`PSUM_W`（卡 Q2，暫用 20）、CSC 欄位寬度（卡 Q5，第一版 INT8-only 可避開）。

---

### 3.2 MAC datapath — fixed-wiring D&C tree (`mult_16x16_dnc.v`)

> **v0.5 重大修正**：v0.4 寫的「64 顆 2×2 + adder tree + **mode mask** + output selector」是錯的。Devic Fig. 3 的 OUTPUT SELECTOR 有 9 個 tap（`16×(2b×2b)` → `8×(4b×2b)` → `8×(4b×4b)` → … → `1×(32b×32b)` + accumulator 輸出），shift 值為 `<<2, <<2, <<4, <<4, <<8, <<8, <<16, <<16`。**沒有 mask，沒有任何 partial product 被遮掉。**

**正確結構**：一棵**固定接線**的二元樹。每層把兩個子結果相加（其中一邊先 shift），每加一層讓其中一邊的 operand 寬度加倍，**A 邊先加倍、再換 B 邊，交替進行**。偶數層 symmetric、奇數層 asymmetric。各精度的結果 = 樹上的**對角節點**；`mode` 只控制 output multiplexer 選哪一層 tap。

operand 切成 8 個 2-bit sub-lane：`A[i] = a[2i+1:2i]`，`B[j]` 同理。

| Level | 節點 | 節點數 | 寬度 | 遞迴式 |
|---|---|---|---|---|
| L0 | 2b × 2b | 8×8 = 64 | 4b | `L0[i][j] = A[i] * B[j]` |
| L1 | 4b × 2b | 4×8 = 32 | 6b | `L1[p][j] = (L0[2p+1][j] << 2) + L0[2p][j]` |
| L2 | 4b × 4b | 4×4 = 16 | 8b | `L2[p][q] = (L1[p][2q+1] << 2) + L1[p][2q]` |
| L3 | 8b × 4b | 2×4 = 8 | 12b | `L3[r][q] = (L2[2r+1][q] << 4) + L2[2r][q]` |
| L4 | 8b × 8b | 2×2 = 4 | 16b | `L4[r][s] = (L3[r][2s+1] << 4) + L3[r][2s]` |
| L5 | 16b × 8b | 1×2 = 2 | 24b | `L5[s] = (L4[1][s] << 8) + L4[0][s]` |
| L6 | 16b × 16b | 1 | 32b | `L6 = (L5[1] << 8) + L5[0]` |

shift 序列 `2,2,4,4,8,8` = Devic Fig. 3 的 `2,2,4,4,8,8,16,16` 砍掉最後一對。節點寬度按各層最大值算出（`15×3=45`→6b、`255×15=3825`→12b、`65535×255`→24b），非估計。

**Output selector**（輸出固定 32-bit，lane 0 在低位）：

| Mode | 編碼 | 取哪些節點 | 組法 | SIMD |
|---|---|---|---|---|
| `MODE_INT2` | 2'b00 | L0 的對角 8 個 | `{L0[7][7], …, L0[0][0]}` = 8×4b | 8-wide |
| `MODE_INT4` | 2'b01 | L2 的對角 4 個 | `{L2[3][3], …, L2[0][0]}` = 4×8b | 4-wide |
| `MODE_INT8` | 2'b10 | L4 的對角 2 個 | `{L4[1][1], L4[0][0]}` = 2×16b | 2-wide |
| `MODE_W16` | 2'b11 | L6 | 32b | 1 |

四個 mode 都剛好填滿 32-bit → **純 concatenation + 4-to-1 mux，不需要任何 shift / pack 邏輯**。這是 D&C 的結構性質，不是巧合。

**三個連帶結果**：
1. **`MODE_FP16_MANT` 消失**。12×12 mantissa 補成 `{4'b0, mant[11:0]}` 走 `MODE_W16`（`4095² < 2²⁴ < 2³²`），datapath 零改動。`fp16_mult_top.v` 只負責 padding + 設 `mode = 2'b11`。
2. **`MODE_INT16` 免費**。它就是 `MODE_W16` 本身，不再是 v2 stretch goal。
3. **Asymmetric 免費存在**。L1 / L3 / L5 就是 asymmetric tap，不做不省硬體，只是少接幾條線（→ Q7）。

**寫 code 的硬性約束**：
- 用 SystemVerilog 2D array（`logic [3:0] L0 [8][8];`），已在用 `iverilog -g2012`
- 每層一個 `generate` 迴圈，**不要寫成 flat 的 64 項加法式**
- **`mode` 不得出現在任何 adder 的邏輯裡**，只接到最後的 output mux。寫完檢查這點
- `(* use_dsp = "no" *)` 留著（L version）

**L vs D attribute toggle**:
- L version: 整個 module 加 `(* use_dsp = "no" *)`，synth report 驗 DSP = 0
- D version: 同一份 code，attribute 設 `"yes"` 或讓 Vivado auto-infer

---

### 3.3 Signed multiplication（v0.5 新增）

**Eyeriss v2 Section II 的三個事實**：
1. PE 的 MAC datapath 處理 8-bit fixed-point 的 iact 與 weight
2. **因為很多層的 iact 是 ReLU 之後的輸出，iact 可以被設定成 signed 或 unsigned**
3. psum 以 **20-bit** 累加，累加完轉回 8-bit output activation

**推論**：
- (a) signed 不是可選項，是 baseline 的一部分
- (b) signedness 是 runtime configurable 且**只在 iact 那一邊**；paper 單獨點名 iact，言下之意 weight 固定 signed —— **paper 未明寫；本專題決定 weight 固定 signed（Q2-b，2026-11-16）**
- (c) 20-bit psum 是二補數累加 → multiplier 輸出必須是二補數，**不能用 sign-magnitude**（否則每 cycle 在 critical path 上轉一次）→ signed 做在 datapath 內

**v1 策略：先寫 unsigned，不會返工。**

| 加 signed 時會改 | 不會改 |
|---|---|
| `mult_2x2` 加 `a_signed` / `b_signed` 兩根腳，輸出 4b unsigned → **5b signed**（5 bit 是 tight lower bound：signed×unsigned 最壞範圍 [-6, 9]） | 樹的連接方式 |
| 各層節點寬度 +1，adder 改有號加法 | 每層的 shift 值 |
| **shifted operand 的 zero-extension 改為 sign-extension**（與「寬度 +1」是兩件事） | output mux 的 tap 選擇 |
| 一組 8+8 bit 的 sign 控制（由 mode + sub-lane index 決定哪個 sub-lane 帶符號位） | |

> 架構定位：此做法 = **signed leaf cell**，與 BitFusion (ISCA 2018) 的 BitBrick 同路線（BitBrick 用 6-bit / 3×3，本專題 5-bit 更緊，代價是要用直接真值表而非通用乘法器）。另兩條路（unsigned + end correction、sign-magnitude）的修正成本隨 lane 數上升，而本專題最低精度有 8 lane，故不採。

> ⚠️ **待確認（Q6 延伸）**：
> - 哪些 sign 組合要支援？（s×s / s×u / u×s / u×u —— **u×u 為 FP16 mantissa 必需**）
> - 是否每一層都要 +1 寬度，還是只有餵 FP16 mantissa path 的部分需要
> - multi-lane 輸出如何抽取（獨立 tree node vs 共用寬字的 bit-field slicing）—— 後者有 lane 間 borrow 傳播風險

---

### 3.4 FP16 外圍 (Phase 1 Week 5)

mantissa 乘法已併入 `MODE_W16`，Week 5 只需外圍：
- `fp16_unpack.v`：extract sign / exp / mantissa，加 implicit leading 1，detect zero / inf / NaN
- `sign_xor.v`
- `exp_adder.v`：6-bit adder + bias (15) subtract
- `normalize.v`：priority encoder + 1-bit shift
- `round.v`：round-to-nearest-even (guard / round / sticky)
- `fp16_pack.v`：pack + overflow/underflow exception
- `fp16_mult_top.v`：串起上述；mantissa 部分做 `{4'b0, mant[11:0]}` padding 後 call `mult_16x16_dnc` with `MODE_W16`

Scope 簡化：denormal input → flush to zero；NaN propagation → 做；RNE only。

> ⚠️ **需查 Xilinx UG579**（卡 FPGA part 未定）：DSP48E2 multiplier 具體位寬，確認 D version 下 12×12 真的 fit single DSP。

### Precision switching mode

**預設 Option A: Static per-layer**（本專題 advice）
- Mode 由 Zynq PS 在每層開始前設定一次；PE 內 mode signal 當 mux select
- Control simple, spad / NoC 不付切換代價, timing closure easier

**備選 Option B: Dynamic per-cycle** —— mode 與 data 一起 pipeline，支援 fine-grained mixed precision，代價是 PE area ~2×、verification matrix 爆炸。

> ⚠️ **要問教授**：確認 Option A 是否符合「reconfigurable」的預期 (Q3)。

### Multi-level RF hierarchy
- **Level 0 (PE spad)**: weight / iact / psum spad + CSC addr spads
- **Level 1 (cluster GLB)**: 12 KB/cluster（參照 Eyeriss v2）
- **Level 2 (off-chip DDR via AXI)**: workload 資料來源

### HM-NoC 4 modes (Phase 4)

| Mode | 行為 | 典型 use case |
|---|---|---|
| Unicast (high bandwidth) | 每個 GLB bank 獨立送資料給 PE cluster | 無 reuse 的 layer (e.g. FC) |
| Broadcast (high reuse) | 同一 source 送給所有 cluster 的所有 PE | DW CONV 的 weight |
| Grouped-multicast | 一組 PE cluster 共享 source | 一般 CONV 的 iact 或 weight |
| Interleaved-multicast | 跨 cluster 交錯 multicast | 一般 CONV 的另一邊 |

三種 data type 各有獨立 HM-NoC，psum NoC 簡化（只縱向 accumulate，Eyeriss v2 Section III-C-3）。

---

## 4. Implementation Plan

| Phase | 週數 | 累積 | 主要 deliverable | 關鍵決策點 |
|---|---|---|---|---|
| 0 Foundation | 2 | W2 | Design notes；architecture 草圖 ✅；spad 表；Devic 讀通 ✅ | PE/cluster 規模；**FPGA part** |
| 1 MAC | 4 | W6 | ⭐ Reconfigurable multi-precision MAC (INT2/4/8/W16 + FP16) L+D synth 完畢 | signed 做法；FP16 accumulator 精度；L vs D 比較欄位 |
| 2 Single PE (含 sparse CSC + multi-precision packing) | 4 | W10 | PE 通過 1D convolution testbench | Spad packing final；CSC decode pipeline 深度；**psum spad port 數 (Q8)** |
| 3 Cluster | 3 | W13 | 單一 cluster 通過一層 CONV | Local NoC topology |
| 4 Multi-cluster + full HM-NoC 4 modes | 4 | W17 | Multi-cluster 通過一層 CONV，4 modes 皆驗證過 | Cluster 數定稿；mode selector / arbitration |
| 5 Memory hierarchy | 2 | W19 | DDR + DMA + double-buffering | AXI config |
| 6 FPGA bring-up | 3 | W22 | 真實硬體通過測試 | Timing closure iteration |
| 7 Evaluation | 3 | W25 | Benchmark + 分析 | 對比對象敲定 |
| 8 Report | 2 | W27 | 報告定稿 | — |

**總計 27 週** ≈ 2 學期

> ⚠️ **Scope creep 累計警告**：v0.1 (24 wk) → v0.3 (26 wk) → v0.4 (27 wk) → v0.5 (27 wk，FP16 簡化 vs signed 新增，淨值未估)。Phase 2 要 cover 4 precision × dense/sparse = 8 個 PE testbench 組合。**Q4 fallback trigger 必須在 meeting 定下來。**

### Phase 1 細排 (Week 3-6) — v0.5 重排

| Week | 目標 | 主要 deliverable |
|---|---|---|
| 3 | `mult_16x16_dnc.v` fixed tree 骨架（L0–L6 generate 迴圈 + output mux，**unsigned**）+ Python golden + unit testbench | INT8 lane-wise 窮舉綠；tree 結構定下來；確認 `mode` 沒進加法樹 |
| 4 | 四個 tap 全驗（INT2/INT4 lane-wise 窮舉、INT8 窮舉、W16 random）+ 第一次 Vivado synth | 4 modes 全綠；L vs D 的第一組數字 |
| 5 | FP16 外圍（unpack / sign_xor / exp_adder / normalize / round / pack / top）+ 對 `numpy.float16` | FP16 乘法通過（RNE, 不含 denormal） |
| 6 | signed 擴充（教授答覆後）+ `mac_top.v` + L vs D attribute 切換 + synth 對比 | signed MAC 通過；L vs D area/fmax 對比表 |

> Week 6 的 signed 擴充假設 meeting 已給出答案。若未給，Week 6 退回做 `mac_top.v` 的 unsigned 版 + L/D 對比，signed 往後移。

### 本週（2026-10-13 起）

| 項目 | 狀態 |
|---|---|
| `rtl/include/defines.vh` interface freeze | 已產出，PENDING 欄位待 meeting |
| 教授 meeting | **2026-10-14** |
| `mult_16x16_dnc.v` unsigned 骨架 | 可立即開工，不卡任何未決問題 |
| CSC golden model 繞道 | **取消** —— meeting 在明天，原本 1 週繞道的理由（等教授答覆）消失 |

---

## 5. Evaluation Plan

| Claim | Metric | Experiment | Baseline |
|---|---|---|---|
| C1: Reconfigurable PE 能正確執行所有 precision mode | Functional pass rate vs reference | Testbench + end-to-end CONV layer per precision | Python golden model (numpy per precision + numpy.float16) |
| C2: Multi-precision + FP16 overhead 可接受 | Area / fmax / power 相對於單一精度 PE | Vivado synth + implementation | OpenEye INT8-only（若使用程度 OK） |
| C3: 不同 FPGA mapping strategy 影響可量化 | Area / fmax / power 差異 | L vs D 版本對比（同 RTL, attribute 切換） | 彼此互為對照 |
| C4: Sparse PE 的 speedup | 相對 dense PE 的 cycle 數 / throughput | Sparse vs dense AlexNet CONV layer | Dense 版本本專題自己做對照 |
| C5: 低精度 mode 的 throughput scaling | GOPS at INT2 vs INT4 vs INT8 | 跑同一層 CONV with 4 precisions | 彼此互為對照（期待 INT2 = 4× INT8） |
| C6: 整個 accelerator 可處理 Eyeriss v2 benchmark | Throughput (GOPS), latency, utilization | AlexNet / MobileNet CONV layers（含 sparse） | Eyeriss v2 paper 數字（註明 FPGA vs ASIC 差異） |
| **C7 (v0.5)**: signed 支援的 overhead | Area / fmax 相對 unsigned 版 | unsigned 骨架 vs signed 擴充版 synth 對比 | 自己的 unsigned 版 |

### L vs D fair comparison methodology

| 項目 | 控制方式 |
|---|---|
| Source RTL | **完全相同**，差別只在 top-level attribute |
| LUT / FF 數 | Vivado post-implementation report |
| DSP 數 | L: `use_dsp = "no"` + synth report 驗 DSP = 0；D: `"yes"` 或 auto-infer |
| BRAM 數 | 兩版本 spad 用相同 inference 策略 |
| fmax | 相同 clock constraint, 相同 implementation strategy |
| Dynamic power | Vivado power estimator, 相同 switching activity |
| 相對面積換算 | **PARKED (Phase 1 Week 6 前)** LUT ↔ DSP 等值換算 |

### Platform fairness note
Devic 2021 與 Eyeriss v2 數字來自 ASIC (65nm)，本專題是 FPGA。對比時只比 **relative tradeoff**，不比絕對面積 / 功耗。Devic 2021 是 32-bit CPU MAC，本專題是 16-bit accelerator PE MAC + FP16 + signed extension —— 跟 Devic 比時只比 D&C 原則的 scaling behavior。

---

## 6. Open Questions for Professor

### Q1: OpenEye code 使用方式 — **已自答**
不 fork code，architecture 可參考，RTL 自寫。meeting 口頭確認即可。

### Q2: signed 處理（v0.5 大幅改寫）
**Q2-a**：signed 做在 datapath 內還是外面包一層？
→ 已定 2026-11-16：**datapath 內**，`a_signed` / `b_signed` 兩根獨立腳。根據 Eyeriss v2 §II 的 20-bit psum，及本文 §3.3 (c) 的推論（二補數是推論，paper 未寫）。

**Q2-b**：weight 是否恆為 signed？
→ paper 只點名 iact 可設定 signed/unsigned，未提 weight。本專題解讀為 weight 固定 signed，但此為推論，已定 2026-11-16：weight 固定 signed（本專題決定）。

**Q2-c（原 Q2）**：FP16 accumulator 用 FP16 還是 FP32？
→ 卡 `PSUM_W`、`spad_psum.v`、psum NoC port 寬度、output 格式。

### Q3: Precision switching granularity
Static per-layer（本專題預設）vs dynamic per-cycle？確認教授對「reconfigurable」的預期。

### Q4: Scope fallback trigger
若 Week 17 未全部通過 testbench，接受哪種縮法：
(a) 跳過 DDR，workload 塞 on-chip BRAM
(b) 停在 post-impl simulation，不上板
(c) HM-NoC 縮回 broadcast + unicast
(d) sparse CSC 只做 iact，weight 保持 dense
(f) 其他

### Q5: CSC × multi-precision 的 count field 設計
Eyeriss v2 的 CSC data spad = 12b (8b data + 4b count)。multi-precision 下 INT4 / INT2 一個 entry 裝多個 element 時，count 跟 element 綁還是跟 entry 綁？
> 第一版實作 INT8-only 可完全避開此題。

### Q6: SIMD per-mode width（v0.5 改寫）
**在 multiplier 層已無選擇**：fixed tree 的對角節點每層本來就全部存在，只取一個 lane 等於剪線卻不省硬體。故 INT8 = SIMD-2、INT4 = SIMD-4、INT2 = SIMD-8 是結構必然。
→ 請確認教授接受此結論。真正的爭點移到 Q8。

### Q7: Asymmetric multi-precision（v0.5 改寫）
**新事實**：asymmetric 在 fixed tree 裡就是奇數層 tap（L1 = 4b×2b、L3 = 8b×4b、L5 = 16b×8b），**本來就存在**。不做不省硬體，只是少接幾條 tap 線與少幾個 output mux 分支。
→ 建議直接接出來。請確認。

### Q8 (**v0.5 新增**): psum spad 撐不撐得住 SIMD-8？
Eyeriss v2 Fig. 18：psum scratchpad 佔 PE 面積 **33.6%**，MAC unit < 5%。SIMD 擴到 8 lane（INT2 mode）時，psum spad 的 port 數 / 頻寬是真實成本，且它放大的是 PE 裡最大的那塊面積。
→ INT2 的 8-wide 要全部接出來，還是在 PE 層限制併發 lane 數？

### Q9 (**v0.5 新增**): target FPGA 板子 / part
尚未決定。卡住所有 synth、BRAM inference 策略、DSP48E1 vs E2 位寬確認、cluster/PE 數上限。實驗室有哪些板子可用？

---

## Appendix A: Parked Items

| Parked item | 觸發 phase | 要做什麼 |
|---|---|---|
| **FP16 mantissa padding 的 power 代價** | Phase 1 Week 4-5 | (a) 補到 16×16 走 W16 tap → 64 顆全 toggle；(b) 只算 36 顆 → 需額外 tap 破壞結構。**兩次討論結論有張力**：一次說 constant propagation 會讓兩者 post-synth 等價，一次說 (a) 有 dynamic power 代價。**改為實測**：跑一次 synth + power 比對，不要再手推 |
| Asymmetric tap 接線 | Q7 答覆後 | 若接，加 `MODE_A4B2` / `MODE_A8B4` / `MODE_A16B8` 到 output mux（tap 本身已存在） |
| ~~`MODE_INT16`~~ | — | **已解決**：它就是 `MODE_W16`，v0.5 已納入 in scope |
| signed 的三個細節 | Phase 1 Week 6 | ① 支援哪些 sign 組合（u×u 為 FP16 必需）② 是否每層都要 +1 寬度 ③ multi-lane 輸出抽取方式（獨立 node vs bit-field slicing，後者有 borrow 傳播風險） |
| L vs D 公平比較的 area 換算法 | Phase 1 Week 6 前 | 定 evaluation table 欄位與 LUT ↔ DSP 換算 |
| Spad size + packing final tuning | Phase 2 Week 7 | 依 target workload + Q2-c + Q5 + Q8 決定；驗 dual-port 必要性 |
| DSP48E2 具體 multiplier 位寬 | **卡 Q9（FPGA part 未定）** | 查 Xilinx UG579，確認 signed/unsigned 位寬差異與 12×12 是否 fit |
| `mult_2x2` signed 版的 LUT 成本 | Phase 1 Week 6 | unsigned (4-in/4-out, ~2 LUT6) vs signed (6-in/5-out, ~5 LUT6) —— **此為估計，須以實際 synth 驗證** |

---

## Appendix B: Key References

| Paper | 用途 | 與本專題關係 |
|---|---|---|
| Chen et al., Eyeriss, JSSC 2017 | Original RS dataflow + spad sizing rule | 架構根基。Section IV-C 未提 signed |
| Chen et al., Eyeriss v2, JETCAS 2019 | Primary architecture baseline | 直接 baseline。Section II 給 signed 需求；Fig. 17 給 7-stage sparse PE；Fig. 18 給面積分佈 |
| **Devic et al., NEWCAS 2021** | D&C MAC for 32-bit integer CPU | **本專題 MAC 原則**。Fig. 3 = fixed tree + 9 tap + shift 序列。**paper 完全無 FP、無 signed** |
| **BitFusion, ISCA 2018**（v0.5 新增） | 可變精度 bit-level 分解；BitBrick signed 2-bit 單元 | **signed leaf cell 的最接近前例**。BitBrick 用 6-bit / 3×3，本專題 5-bit 更緊 |
| Devic et al., JLPEA 2023 | Timeloop/Accelergy 評估方法學 | Phase 7 evaluation 參考 |
| OpenEye (arXiv 2606.01450) | Architecture reference（不 fork code） | PE / cluster / NoC 層架構參考 |
| HMSA, ACM TRETS 2025 | FPGA mixed-precision D-MAC/L-MAC | L vs D 比較的 related work |
| XtraMAC, arXiv 2605.06052 | Unified INT+FP MAC on DSP48E2 | FP16 on DSP 參考 |
| Politecnico di Torino thesis（v0.5 新增） | Precision-scalable Baugh-Wooley，Sum-Separate / Sum-Together 輸出模式 | multi-lane 輸出抽取方式的參考 |
| Urbinati & Casu（v0.5 新增） | Reconfigurable Sum-Together multiplier | 同上，次要參考 |
| Xilinx UG579 | DSP48E2 datasheet | 查位寬 + attribute（卡 Q9） |

---

## Appendix C: File / Directory Architecture

```
reconfigurable-pe/
├── rtl/
│   ├── include/
│   │   └── defines.vh              # v0.5 新增：interface freeze
│   │                               # SETTLED / PENDING / PROPOSAL 三種標記
│   ├── mac/
│   │   ├── mult_2x2.v              # Primitive 2b×2b (v1 unsigned; signed 版 5b)
│   │   ├── mult_16x16_dnc.v        # Fixed-wiring D&C tree, L0–L6
│   │   │                           # modes: INT2 / INT4 / INT8 / W16
│   │   ├── fp16_round.v            # normalize + round
│   │   ├── fp16_mult_top.v         # fp16_unpack + sign_xor + exp_adder mantissa padding → mult_16x16_dnc (W16)
│   │   └── mac_top.v               # Multiplier + accumulator
│   ├── pe/
│   │   ├── spad_weight_data.v
│   │   ├── spad_weight_addr.v
│   │   ├── spad_iact_data.v
│   │   ├── spad_iact_addr.v
│   │   ├── spad_psum.v             # 卡 Q2-c (PSUM_W)
│   │   ├── precision_packer.v
│   │   ├── csc_decode.v
│   │   ├── pe_control.v            # 7-stage sparse PE control
│   │   └── pe_top.v
│   ├── cluster/
│   │   ├── glb.v
│   │   ├── glb_control.v
│   │   ├── noc_local.v
│   │   └── cluster_top.v
│   ├── noc/
│   │   ├── noc_mesh_iact.v
│   │   ├── noc_mesh_weight.v
│   │   ├── noc_mesh_psum.v
│   │   └── noc_mode_control.v
│   ├── mem/
│   │   └── dma_engine.v
│   └── top/
│       └── accelerator_top.v
├── tb/
│   ├── unit/
│   │   ├── mult_2x2_tb.v
│   │   ├── mult_16x16_dnc_int2_tb.v
│   │   ├── mult_16x16_dnc_int4_tb.v
│   │   ├── mult_16x16_dnc_int8_tb.v
│   │   ├── mult_16x16_dnc_w16_tb.v     # v0.5：原 fp16mant_tb 改名
│   │   ├── fp16_round_tb.v
│   │   ├── fp16_mult_top_tb.v
│   │   ├── mac_top_tb.v
│   │   ├── csc_decode_tb.v
│   │   ├── precision_packer_tb.v
│   │   └── spad_*_tb.v
│   ├── pe/
│   │   ├── pe_dense_1d_conv_tb.v
│   │   └── pe_sparse_1d_conv_tb.v
│   ├── cluster/
│   │   └── cluster_conv_tb.v
│   └── top/
│       ├── top_conv_tb.v
│       └── noc_modes_tb.v
├── golden/
│   ├── mult_2x2.py
│   ├── mult_16x16_dnc.py           # INT2 / INT4 / INT8 / W16 (v0.5 更新)
│   ├── fp16_mult.py
│   ├── csc_encode.py
│   ├── csc_decode.py
│   ├── precision_pack.py
│   ├── conv.py
│   └── requirements.txt
├── sim/
│   ├── Makefile
│   └── scripts/run_all.sh
├── syn/
│   ├── vivado_scripts/{synth_L.tcl, synth_D.tcl, impl.tcl}
│   └── constraints/timing.xdc
├── docs/
│   ├── plan-v0.5.md                # 本文件
│   ├── meeting-2026-10-14.md
│   ├── devic-reading-notes.md
│   └── eyeriss-v2-reading-notes.md
├── CLAUDE.md
└── .gitignore
```

### 命名約定
- Verilog module 名 = 檔名（去 `.v`）；testbench suffix `_tb.v`；一檔一 top-level module
- `golden/` 的 Python module 跟對應 Verilog module 同名

### 測試策略（v0.5）
- INT2 / INT4：lane-wise 窮舉
- INT8：窮舉
- W16 / FP16 mantissa：random（2³² 無法窮舉）
- 檢查項：`mode` 不得出現在任何 adder 邏輯裡
