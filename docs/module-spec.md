# Module Spec — 功能 / 接線 / Eyeriss v2 對應

**Date**: 2026-10-13（2026-10-14 更新：psum 輸出時才加 psum_in；stage 6–7 拆成 `pe_psum` + `mac_top`）　**配合**: plan v0.5

**標記說明**
- 🟢 **來自 paper**：Eyeriss v2 (JETCAS 2019) 或 Eyeriss v1 (JSSC 2017) 明寫
- 🔵 **來自 Devic 2021**：D&C MAC 架構
- 🟡 **本專題新增**：paper 沒有的部分（multi-precision、FP16、FPGA 周邊）
- ⚪ **未確定**：我手上的資料無法判定，需查 paper 原文或自行決定

---

## 0. 全域

### `rtl/include/defines.vh` 🟡
無邏輯。所有 module `include` 它，取得 operand 寬度、mode 編碼、lane 配置、節點寬度、spad 深度、CSC 欄位寬度。

> **規則**：任何 module 不得自己硬編這些常數。改這個檔 = 改全專案。

---

## 1. `rtl/mac/` — MAC datapath

對應 Eyeriss v2 Fig. 17 的 **pipeline stage 6–7**（PE 7 個 stage 中的最後 2 個）。

### `mult_2x2.v` 🔵
| | |
|---|---|
| 功能 | 2-bit × 2-bit → 4-bit unsigned 乘法。v1 unsigned；signed 版加 `a_signed`/`b_signed`、輸出擴成 5-bit signed |
| 上游 | `mult_16x16_dnc` 把 16-bit operand 切成 8 個 2-bit sub-lane 後餵進來 |
| 下游 | 輸出成為樹的 L0 節點 |
| 實例數 | **64**（8×8 全組合，不是只有對角） |
| Eyeriss v2 對應 | **無**。v2 的 PE 用的是整顆 8-bit 乘法器，沒有 bit-level 分解 |

### `mult_16x16_dnc.v` 🔵🟡
| | |
|---|---|
| 功能 | 固定接線的 D&C 二元樹（L0–L6）+ output multiplexer。64 顆 `mult_2x2` + 6 層 adder |
| 上游 | `mac_top` 餵 `a[15:0]`、`b[15:0]`、`mode[1:0]` |
| 下游 | `mac_top` 的 accumulator（整數路徑）；`fp16_mult_top`（FP 路徑，走 `MODE_W16`） |
| 內部接線 | L0 → L1 → … → L6，每層 generate 迴圈。各精度結果 = 對角節點。**`mode` 只接 output mux，不得進任何 adder** |
| 輸出 | 固定 32-bit，lane 0 在低位，純 concatenation |
| Eyeriss v2 對應 | Fig. 17 stage 6 的 multiplier。**但實作方式不同**：v2 的 SIMD-2 是兩份實體 MAC 並排，本專題是一份 datapath 切 lane 🟡 |

### `fp16_mult_top.v` 🟡（合併後）
| | |
|---|---|
| 功能 | 吸收原本的 unpack / sign_xor / exp_adder / pack：① 拆 sign/exp/mantissa、補 implicit leading 1 ② 偵測 zero / inf / NaN、denormal flush to zero ③ sign = XOR ④ exp = 加法 + 減 bias(15) ⑤ mantissa 補成 `{4'b0, mant[11:0]}` 呼叫 `mult_16x16_dnc` with `MODE_W16` ⑥ 收 `fp16_round` 的結果打包回 FP16 ⑦ overflow / underflow 例外 |
| 上游 | `mac_top` 在 FP mode 下把 operand 轉給它 |
| 下游 | `fp16_round`（送 22-bit mantissa product + exp）；結果回 `mac_top` |
| Eyeriss v2 對應 | **無**。v2 全程 8-bit fixed-point |
| Devic 對應 | **無**。Devic 2021 是純整數，無 FP |

### `fp16_round.v` 🟡（normalize + round 合併）
| | |
|---|---|
| 功能 | mantissa product 正規化（11b×11b 的 1.xxx 格式乘積落在 [1,4)，最多 1-bit 右移 + exp +1）+ round-to-nearest-even（guard / round / sticky） |
| 上游 | `fp16_mult_top` |
| 下游 | `fp16_mult_top`（打包）。**若 Q2-c 裁定 accumulator 用 FP，FP 加法器也會 instantiate 這個 module** |
| 為什麼獨立 | 這是 FP 路徑唯一值得單獨對 `numpy.float16` 窮舉的部分；且 Q2-c 答覆後可能被複用 |

### `mac_top.v` 🟡
| | |
|---|---|
| 功能 | **只做跟精度有關的算術**（2026-10-14 定）：stage 6 乘法（INT 走 `mult_16x16_dnc`，FP16 走 `fp16_mult_top`），乘積在 module 內暫存一拍；stage 7 加法 `acc_out = acc_in + 乘積`（INT = 20b 二補數，FP16 = FP16 加法，Q2-c）。同一顆加法器也做 psum 輸出時的 `本地 + 下面 PE 傳來的 psum`（`add_sel=1`，跟計算期間不會同時用） |
| 上游 | `pe_psum` 給 operand（a = iact container、b = weight container）、`mode`、`iact_signed`，以及已經做完 forwarding 的 `acc_in` |
| 下游 | `pe_psum`（寫回 `spad_psum`，或送 `psum_out`） |
| 不負責 | psum spad 位址、讀寫、forwarding、每列 valid bit、輸出流程 —— 都在 `pe_psum`（跟精度無關） |
| L vs D 切換點 | `(* use_dsp *)` attribute 掛在這一層或 `mult_16x16_dnc` 上 |
| Eyeriss v2 對應 | Fig. 17 **stage 6–7** 的算術部分 🟢 |
| 目前狀態 | 介面已凍結；實作是 INT8 placeholder（行為級 `*`），其他 mode 等 Q2-a/b（signed）、Q6（SIMD） |

---

## 2. `rtl/pe/` — Single PE

🟢 整個 PE 對應 Eyeriss v2 **Section IV-A / Fig. 17**：7 個 pipeline stage + 5 個 spad。

**Pipeline stage 分工（paper 明寫）**：

| Stage | 做什麼 | 牽涉的檔案 |
|---|---|---|
| 1–2 | 從 iact addr spad / iact data spad 抓出非零 iact | `spad_iact_addr`, `spad_iact_data`, `pe_control`（iact CSC column read） |
| 3–5 | 用 weight addr spad 定位、從 weight data spad 讀出對應的 weight column | `spad_weight_addr`, `spad_weight_data`, `pe_control`（weight CSC column read） |
| 6–7 | MAC + psum 更新 | `pe_psum`（psum 讀寫、forwarding）、`mac_top`（乘法 + 加法）、`spad_psum` |

> **read dependency 全部發生在 stage 1–5**（addr 先於 data、iact 先於 weight）。→ stage 1–5 的開發不依賴 MAC 定案。

### 五個 spad

| 檔案 | 深度×寬度 (Eyeriss v2) | 儲存型態 | 功能 | 上游 | 下游 |
|---|---|---|---|---|---|
| `spad_iact_addr.v` 🟢 | 9 × 4b | Register | CSC 的 address vector（指出每個 column 的起點） | iact local NoC | `pe_control` |
| `spad_iact_data.v` 🟢 | 16 × 12b | Register | CSC 的 data(8b) + count(4b) | iact local NoC | `pe_control` → `precision_packer` |
| `spad_weight_addr.v` 🟢 | 16 × 7b | Register | weight 的 CSC address vector | weight router（**不經 GLB**）| `pe_control` |
| `spad_weight_data.v` 🟢 | 96 × 24b | **SRAM** | weight data + count；24b = 2 weights/entry × SIMD-2 | weight router | `pe_control` → `precision_packer` |
| `spad_psum.v` 🟢 | 32 × 20b (v2) | Register | partial sum 累加暫存（每個 window 從 0 開始） | `pe_psum` 寫回（值由 `mac_top` 算） | `pe_psum` 讀；輸出時加上下面 PE 傳來的 psum 再送出 |

> 🟡 本專題改動：iact/weight data spad 寬度升到 16b 以容 FP16 + packed INT4/INT2。`spad_psum` 維持 20b（2026-10-13 定：INT 20b、FP16 16b 都放得下）。
> ⚠️ **Q8 的所在**：psum spad 佔 PE 面積 33.6%（Fig. 18）。SIMD-8 時它的 port 數是真實成本。

### CSC column read（原 `csc_decode.v`，2026-12-01 併入 `pe_control.v`）🟢
| | |
|---|---|
| 功能 | 讀 addr vector + data vector，還原出「這個 column 有哪幾個非零、各自的 row index 與值」，並做 zero-skip（跳過全零）。含「整行全零時 address 重複上一個值」的 corner case |
| 上游 | 四個 CSC spad（iact addr/data、weight addr/data） |
| 下游 | `pe_control`（告知有幾筆有效資料）、`precision_packer`（送 raw data SPad entry） |
| Eyeriss v2 對應 | Fig. 16 給了 data / count / address 三個 vector 的完整範例，可直接當第一個 unit test 的期望值 |
| 第一版策略 | **INT8-only**，完全避開 Q5 |

### `precision_packer.v` 🟡
| | |
|---|---|
| 功能 | spad entry ↔ MAC operand 之間的 bit slicing：INT8 一個 entry 拆 2 個、INT4 拆 4 個、INT2 拆 8 個、FP16 不拆 |
| 上游 | `pe_control` 的 CSC column read 給 raw SPad entry 和 `mode` |
| 下游 | `mac_top` 的 `a` / `b` operand bus |
| Eyeriss v2 對應 | **無**。v2 單一精度，不需要 |
| ⚠️ 卡住 | Q5（count field 在 multi-precision 下怎麼定義） |

### `pe_control.v` 🟢🟡
| | |
|---|---|
| 功能 | 7-stage pipeline 的 FSM：spad 讀寫順序、zero-skip 的 stall、mode 分發、與 MAC 的握手 |
| 上游 | cluster 層的 control / configuration（含 `mode` 設定） |
| 下游 | 所有 spad 的 addr/en、`precision_packer`、`mac_top` |
| Eyeriss v2 對應 | Fig. 17 的 control path 🟢，但 multi-precision 的 mode 分發是 🟡 |

### `pe_psum.v` 🟢🟡
| | |
|---|---|
| 功能 | stage 6–7 中**跟精度無關**的部分：讀 psum spad、把前一拍的寫入 forwarding 給下一拍（同 lane + 跨 lane）、每列 valid bit（新 window 不用清 spad）、寫回；window 結束後的 psum 輸出流程 |
| psum_in 何時加 | **輸出時才加**（2026-10-14 定）：計算期間從 0 累加，輸出時每個 psum = 本地 + 下面 PE 傳來的值，兩個一組送出。理由：若先把 psum_in 載進 spad，column 上面的 PE 要等下面的算完才能開始，R 個 PE 變成串行；輸出時才加則全部可同時算。paper 只寫縱向累加（§III-C-3）沒寫時機，OpenEye 也是輸出時才加 |
| 上游 | `pe_control`（stage 5 的 MAC beat）、psum NoC（下面 PE 或 GLB 傳來的 psum） |
| 下游 | `spad_psum`、`mac_top`、psum NoC（往上送） |

### `pe_top.v`
包上述全部，對外只露：iact in、weight in、psum in/out、config/mode、clk/rst。
> 目前狀態（2026-10-14）：iact in / weight in 已做，見 `pe_load.v`。

### `pe_load.v` 🟢🟡
| | |
|---|---|
| 功能 | 一個 PE 輸入 port（iact in 或 weight in）→ 對應的 addr / data spad。內含 2 格 FIFO（`sync_fifo.v`，深度參數） |
| 來自 paper 🟢 | port 24b、enable/ready；一個 beat = 3 個 8b 未壓縮 iact 或 2 個 12b 壓縮 pair（§III-C、Table II）；PE 有 I/O FIFO（Fig. 18b，深度未給） |
| 本專題 🟡 | 封包格式：header `{pkt_n_segment, pkt_n_entry}`（iact 另有 `reset` 位元）+ address beats（iact 6×4b、weight 3×7b，dense 不送）+ data beats（iact 2×12b / dense 3×8b、weight 1×24b / dense 3×8b，每個 column 從新的一拍開始，B1）。**paper 沒寫 address vector 怎麼送進 PE，這是暫定格式，之後可能改** |
| Window 滑動 🟢🟡 | paper：滑動時把最前面的 C0U 段換成新的（§IV-A）🟢。做法 🟡（2026-10-14）：iact 兩個 spad 當 sliding-window buffer（9 個 address / 16 word；新段覆蓋已算完的段，head / tail 指標，不搬資料，信號 `sw_*`；比較見 baseline-deviations B47）；每列第一個 window 一個封包送全部段（reset），之後每個 window 一個封包只送新的一段；window 算完就 drop 最舊段；live + 新段數 ≤ ⌈S/U⌉ 才收 header；16 word 的段用 `sw_full` 旗標 |
| 上游 | iact：local NoC；weight：weight router（不經 GLB） |
| 下游 | addr / data spad；header 的 pkt_n_segment / pkt_n_entry 給 `pe_control` 的 CSC column read |

---

## 3. `rtl/cluster/` — PE cluster + GLB cluster

🟢 Eyeriss v2 **Table II / Table IV**：一個 PE cluster = **3×4 = 12 PEs**；一個 GLB cluster = **12 KB**。

### `glb.v` 🟢
| | |
|---|---|
| 功能 | cluster 級 SRAM。**iact 3 banks × 1.5 kB = 4.5 kB**；**psum 4 banks × 1.875 kB = 7.5 kB** |
| 關鍵 | **weight 不經 GLB** —— router 直接寫進 PE 的 weight spad。這是 Eyeriss v2 的明確設計 |
| 上游 | iact NoC / psum NoC；（Phase 5 起）`dma_engine` |
| 下游 | `noc_local` → PE spad |

### `glb_control.v` 🟢⚪
bank 分配、讀寫仲裁、double-buffering。
> ⚪ paper 給了 bank 數與容量，**未給內部 arbitration 的細節**，這部分要自己設計。

### `noc_local.v` 🟢
| | |
|---|---|
| 功能 | router cluster 與該 cluster 內 12 個 PE 之間的 all-to-all 連接 |
| 上游 | router cluster（iact / weight / psum 三種） |
| 下游 | 12 個 `pe_top` |

### `cluster_top.v`
PE cluster + GLB cluster + router cluster 的組裝單位。

---

## 4. `rtl/noc/` — Hierarchical Mesh NoC

🟢 Eyeriss v2 **Section III**。三種 data type **各有獨立的 NoC**。

**Port 規格（Table II，每個 cluster）**：

| NoC | router 數 | src/dst ports | 寬度 |
|---|---|---|---|
| iact | 3 | 4 | 24b |
| weight | 3 | 2 | 24b |
| psum | 4 | 3 | **40b** |

> psum 的 40b = 20b × 2（SIMD-2）。`PSUM_W` 已定 20b（Q2-c 定為 FP16 累加，16b 放得進 20b），port 寬度不用改。

### `noc_mesh_iact.v` / `noc_mesh_weight.v` 🟢
支援 4 個 mode：

| Mode | 行為 | 典型 use case |
|---|---|---|
| Unicast | 每個 GLB bank 獨立送給一個 PE cluster | 無 reuse 的 layer（FC） |
| Broadcast | 同一 source 送給所有 cluster 的所有 PE | DW CONV 的 weight |
| Grouped-multicast | 一組 cluster 共享 source | 一般 CONV |
| Interleaved-multicast | 跨 cluster 交錯 | 一般 CONV 的另一邊 |

### `noc_mesh_psum.v` 🟢
**簡化版**：只做縱向 accumulate（Section III-C-3），不需要 4 modes。

### `noc_mode_control.v` 🟢⚪
mode selector + arbitration。
> ⚪ paper 說明了 4 種 mode 的行為與 removable link 的概念，但 **router 內部的 arbitration 實作細節未給**。

---

## 5. `rtl/mem/` + `rtl/top/`

### `dma_engine.v` 🟡
| | |
|---|---|
| 功能 | DDR ↔ GLB 搬資料、double-buffering |
| 上游 | Zynq PS DDR controller via AXI |
| 下游 | `glb` |
| Eyeriss v2 對應 | **無**。v2 是 ASIC，paper 不含 DRAM controller。這是本專題為了 FPGA 實作新增的 |

### `accelerator_top.v`
cluster array + 三個 NoC + dma_engine + top control 的最外層。對應 Figma 架構圖。

---

## 6. 完整資料路徑（一次看完）

```
DDR
 └─ AXI ─ dma_engine ─┬─ iact  → iact NoC  → GLB(iact banks) → noc_local → spad_iact_addr/data
                      ├─ weight→ weight NoC ──────────────────→ noc_local → spad_weight_addr/data
                      │                         ↑ 不經 GLB
                      └─ psum  → psum NoC  → GLB(psum banks) → noc_local → 最下面 PE 的 psum_in
                                                                    （column 內：下面 PE 的 psum_out → 上面 PE 的 psum_in）

PE 內部:
  spad_iact_addr ─┐
  spad_iact_data ─┤
  spad_wgt_addr  ─┼→ pe_control (CSC read) → precision_packer → pe_psum ⇄ mac_top ─┬→ mult_16x16_dnc (INT)
  spad_wgt_data  ─┘             (stage 1-5)                   (stage 6-7)          └→ fp16_mult_top → fp16_round (FP)
                                                                   ↕
                                                               spad_psum
  window 結束：pe_psum 讀 spad_psum，經 mac_top 加上 psum_in → psum_out → psum NoC（往上送）
```

---

## 7. 我無法從手上資料確定的（⚪）

| 項目 | 狀況 |
|---|---|
| Router cluster 的內部結構 | paper 給 port 數與寬度，未給 arbitration / buffering 實作 |
| GLB bank 的讀寫仲裁 | 同上 |
| `noc_local` 的 all-to-all 具體實作（crossbar? bus?） | paper 描述連接關係，未描述實作 |
| Eyeriss v2 的 weight 是否恆為 signed | paper 只點名 iact 可設定 → Q2-b |
| CSC count field 在非 INT8 下的定義 | paper 只有 INT8 → Q5 |

---

## 8. 檔案清單變更（相對 plan v0.5 Appendix C）

| 動作 | 檔案 |
|---|---|
| 刪除 | `fp16/fp16_unpack.v`、`fp16/sign_xor.v`、`fp16/exp_adder.v`、`fp16/fp16_pack.v`（併入 `fp16_mult_top.v`） |
| 合併 | `fp16/normalize.v` + `fp16/round.v` → `mac/fp16_round.v` |
| 結果 | `rtl/mac/fp16/` 這層目錄可以整個拿掉，FP 只剩 `fp16_mult_top.v` + `fp16_round.v` 兩個檔案放在 `rtl/mac/` 下 |
| testbench 同步 | 刪 `fp16_unpack_tb.v`、`exp_adder_tb.v`、`normalize_tb.v`、`round_tb.v`；新增 `fp16_round_tb.v`；保留 `fp16_mult_top_tb.v` |
