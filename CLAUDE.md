# CLAUDE.md — 邱瀝毅專題 / Reconfigurable Multi-Precision PE

這個檔案是 Claude Code 每次 session 的常駐 context。修改前請先看 `docs/plan-v0.5.md`。

---

## 0. Eyeriss v2 baseline 工作規則（之後每個任務都要遵守）

1. **目標**：2026-11-16 起，Eyeriss v2 INT8 baseline（192 PE、8×2 cluster，每個 cluster 有 3×4 PE）暫停，開始做多精度 MAC。
   baseline 剩下的項目（20b→8b 轉換、U12、workload、板上 MMCM 失鎖）延後到多精度 MAC 之後。
   這一輪先做 INT8 mode 的 signed `mult_16x16_dnc`，並換掉 `mac_top` 的 INT8 placeholder；
   INT4 / INT2（卡 Q6、Q8）、FP16 不在這一輪。
2. **依據**：Eyeriss v2（Chen et al., JETCAS 2019, arXiv:1807.07928）。
   凡是規格數字，都要註明出自論文哪一節或哪個表。
3. **不准猜**：論文沒寫的設計細節（例如 command 格式、GLB entry width、20b→8b 轉換方法），
   一律先列成「未定義項目」並停下來問使用者，不要自己決定後直接實作。
4. **每個 step 做完就停**，回報三件事：改了哪些檔、測試結果、未定義項目清單。
   沒有使用者確認，不要開始下一個 step。
5. **不 fork OpenEye**，所有 RTL 都自己寫。
6. **每個新 module 都要有 testbench**，結果要跟 golden model（沿用現有的 `golden/`）比對。
7. **沿用專案現有的檔案結構**（`rtl/`、`syn/`、`docs/`）和 simulator flow。
   開始之前先查清楚現有 TB 放在哪裡、用什麼方式跑。

---

## 1. 這個專案在做什麼

NCKU 電機系大學部專題（senior project）。目標：

> 在一個**完整的 Eyeriss v2 加速器**上，把 PE 的 MAC 換成**可重配置的多精度 MAC**（INT2 / INT4 / INT8 / FP16 動態切換），在 Xilinx FPGA 上實作、驗證、評估。

三個技術支柱：

| 支柱 | 來源 | 本專題怎麼用 |
|---|---|---|
| Row-Stationary dataflow + PE/spad 架構 | Eyeriss v1 (JSSC 2017) | 直接沿用 |
| Cluster + HM-NoC + sparse CSC PE | Eyeriss v2 (JETCAS 2019) | 直接沿用，當 baseline |
| Divide-and-Conquer 多精度 MAC（2b×2b 為 building block） | Devic et al. (NEWCAS 2021) | 採用原則，但 **scale 到 16-bit datapath + 自己擴展 FP16** |

**Contribution** = 把 Devic 的 integer multi-precision MAC 擴展支援 FP16，並整合進完整 Eyeriss v2 架構（sparse PE + HM-NoC 4 modes），在 FPGA 上量化 overhead。

---

## 2. 最容易搞錯的七件事

寫 code 或回答問題前先確認這幾點，**這些都踩過**：

1. **`mult_16x16_dnc.v` 的「16×16」是 operand bus 寬度，不是 INT16 乘法。**
   INT8 / INT4 / INT2 / FP16 mantissa 都是這一個 16-bit datapath 的 mode。
   選 16-bit 的理由：FP16 mantissa 是 11-bit（padding 到 12-bit）→ 容器至少要 12-bit；
   往上取 2 的冪次得 16-bit = 8 個 2-bit lane，SIMD packing 整齊。

2. **Devic 2021 原文是純整數、32-bit CPU MAC，完全沒有 FP。**
   不要說「依照 Devic 的 FP16 設計」——那是本專題自己加的。
   Devic 原文 = 256 個 2×2 units（32-bit）、8 層 adder tree、28nm ASIC、RISC-V RI5CY 用。
   本專題 = 64 個 2×2 units（16-bit）、FPGA、accelerator PE 用。

3. **OpenEye 只能當架構參考，絕對不 fork code。**
   所有 RTL 自己寫。這是教授的指示，也是 contribution 的前提。

4. **L version 和 D version 是同一份 RTL。**
   差別只在 `(* use_dsp = "no" *)` 這個 attribute 有沒有加。
   不要寫成兩份獨立的 multiplier。

5. **小精度 mode 天生就是 SIMD。**
   16-bit container 可 pack：1× FP16 / 2× INT8 / 4× INT4 / 8× INT2。
   這是 D&C 的直接結果，不是額外功能。
   （但 SIMD 的輸出組裝方式還沒定案，見 §7 Q6。）

6. **不要編造論文數字。**
   任何 spad 大小、area、power、throughput 數字都要標出處（論文 + section/table/figure）。
   沒有來源就明說「這是推論 / 這是建議」，不要混在一起講。

7. **Golden model 先寫，RTL 後寫。**
   每個 module 都要有對應的 Python reference 在 `golden/`，testbench 跟它對答案。

---

## 3. 目前進度

**目前目標：Eyeriss v2 INT8 baseline**（192 PE、8×2 cluster、每 cluster 3×4 PE，見 §0）。

- 已完成（PE 級，testbench 全 PASS）：
  - 5 個 spad（`spad_1r1w` / `spad_2r1w` / `spad_psum`，Fig. 17 大小）
  - `pe_load`（iact sliding-window buffer）、`pe_control`（stage 1–5，7 級 pipeline，含 iact / weight 的 CSC column read；
    原本的 `csc_decode` 2026-12-01 併入 `pe_control`）
  - `pe_psum`（stage 6–7 + psum in/out）、`mac_top`（介面已凍結，INT8 placeholder）
  - `pe_top`：整個 PE 只靠 port 跑 1D conv，window 滑動一次換一段（§IV-A），對 `golden/conv.py`
- 已完成（NoC，testbench 全 PASS）：三種 mesh router（`noc_mesh_iact` / `weight` / `psum`，§III-C、Table II），單顆 router，還沒接成 mesh
- 已完成（GLB，testbench 全 PASS）：`glb_cluster`（Table II，一個 cluster 合成過）
- 已完成（cluster，testbench 全 PASS）：`noc_local`、`cluster_top`，單一 cluster 由 TB 當 controller 跑整層 CONV
- 已完成（Step 5，testbench 全 PASS）：mesh_top 在 2×1、1×2、8×2（只做模擬）上跑 Fig. 8 / Fig. 9 的各種模式。
- 已完成（Step 6，testbench 全 PASS）：controller + scan chain 載入的 command（B42–B46），Step 4、5 全部 scenario
  改由 controller 跑、加上 T ≥ 2（依 M 切）。20b→8b 轉換、U12 和 workload 仍延後。
- 已確認（2026-11-15，Vivado 2024.2，xc7z020clg400-1，OOC 合成）：U7/U10 的 SPad 上限 assertion（`ifndef SYNTHESIS`）
  沒有進硬體：`pe_top`、`cluster_top` 的 netlist 裡 `sim_*` cell / net 都是 0（`syn/vivado_scripts/sim_check.tcl`），
  合成 log 也沒有任何 `sim_`。`pe_top` 2,237 → 2,246 LUT、1,169 → 1,172 FF：weight 的 `pe_load` +10 LUT（c0904fc），
  `pe_top` +1 FF（d6feadb `wght_done`）；`pe_psum` 原始碼只多了 `ifndef SYNTHESIS` 區塊，FF 卻 112 → 114，原因沒查（推測是合成浮動，
  要確定就合成 c0904fc 對照）。
- 單一 cluster（`cluster_top`，RAM_STYLE = block、LEN_HDR = 1、WGT_REQ = 1，OOC 合成）：LUT 29,301（55.1%）、FF 14,718（13.8%）、
  BRAM 11.5 tile、DSP 0，放得進 z020；不含 controller 和上板的資料來源，只到合成。
- 板上（2026-11-15，PYNQ-Z2，50 MHz，`syn/pe_board` + `pe_board_ila.xdc`，PE 在 d6feadb）：單顆 PE self-test
  無 gap 25033 cycles、有 gap 29307 cycles、3619 筆 psum 全對，跟模擬一致；錯誤注入顯示 FAIL。
  WNS +7.309 ns、WHS +0.022 ns（含 ILA）。ROM 測資（`pe_board_rom.v`）跟現在的 golden 重新產生的結果相同，沒改。
- 板上（2026-11-16，PYNQ-Z2，50 MHz，`syn/top_board` + `top_board_ila.xdc`，RTL 在 f39829c）：`eyeriss_top` 1×1
  （controller + 一個 cluster）跑 `top_1x1` 的 5 層（Step 4 三層 + T=2、T=3），512 筆輸出全對；
  無 gap 3902 cycles、有 gap 4265 cycles，跟 `top_board_selftest_tb` 模擬一致；錯誤注入顯示 FAIL。
  WNS +1.079 ns（最慢路徑經過 self-test 自己的狀態機，不是 eyeriss_top 的 fmax）；LUT 30,271、FF 17,917、BRAM 13.5（含 ILA）。
  板上測試檔：`golden/top_board_rom.py` → `rtl/board/top_board_rom.v`，`top_board_selftest.v`、`top_board_top.v`，
  `tb/board/top_board_selftest_tb.v`（PASS 3/3）。
- 板上自己重跑的原因（2026-11-16 用 ILA 抓到）：沒碰板子時，`lock_ok`（MMCM locked）先掉到 0，兩拍後 `rst_n` 掉，
  `btn_sync` 一直是 0 → 是 MMCM 失鎖，不是按鈕。125 MHz sysclk（H16）來自 Ethernet PHY；還沒試插網路線或改用 PS 的 clock。
  每次重跑都是完整的 self-test，板上結果不受影響，但長時間的測試要先處理。
- 進行中（2026-11-16 起）：多精度 MAC。`mult_2x2.v` 已完成；`mult_16x16_dnc.v` 是 unsigned v1；
  `mult_int8.v` 是 legacy，不動；`mac_top` 目前還是 INT8 placeholder，之後會換成 signed `mult_16x16_dnc`。
- baseline 延後項目（多精度 MAC 之後再做）：20b→8b 轉換、U12、workload、板上 MMCM 失鎖。

完整 phase 表在 `docs/plan-v0.5.md` §4。

---

## 4. Repo 架構與每個檔案的職責

```
rtl/
  include/
    defines.vh              共用常數：MAC mode 編碼、COUNT_W/DATA_W/PAIR_W、SIMD、PSUM_W、ROW_W
  mac/
    mult_2x2.v              2b×2b unsigned multiplier，4-bit 輸出。整個設計的 primitive。
                            帶 (* use_dsp="no" *)。已完成。
    mult_16x16_dnc.v        核心。16-bit operand bus，內含 64 個 mult_2x2（8×8 grid）。
                            mode 訊號選哪些 partial product 進加總。
                            v1 modes: INT2(0), INT4(1), INT8(2), W16(3)；FP16 mantissa 走 W16
                            v2 modes: INT16、asymmetric（看 Q7）
    fp16/
      fp16_unpack.v         拆 sign / exp / mantissa，補 implicit leading 1，偵測 zero/inf/NaN
      sign_xor.v            sign_out = sign_a ^ sign_b
      exp_adder.v           6-bit adder + bias(15) 相減，含 overflow/underflow flag
      normalize.v           priority encoder + 1-bit 左移，調整 exponent
      round.v               round-to-nearest-even（guard / round / sticky）
      fp16_pack.v           組回 FP16，處理 overflow→inf / underflow→0
    fp16_mult_top.v         串起 fp16/*，mantissa 部分呼叫 mult_16x16_dnc(MODE_W16)
    mac_top.v               stage 6–7 中跟精度有關的算術（介面 2026-10-14 凍結）：
                            stage 6 乘積暫存、stage 7 acc_out = acc_in + (add_sel ? addend : 乘積)。
                            INT 20b 二補數，FP16 用 FP16 累加（Q2-c）。目前只有 INT8 placeholder（行為級 *）。
                            實際檔案在 rtl/MAC/（大寫）
  pe/
    spad_1r1w.v             通用 1R1W spad（同步讀 1 cycle、read-first、re=0 hold）。
                            iact_data / weight_data 是它的薄 wrapper，只定 DEPTH/WIDTH。
    spad_2r1w.v             通用 2R1W spad，給兩個 CSC addr spad 用：同一拍讀 addr[c]、addr[c+1]。
    spad_iact_data.v        input activation data spad
    spad_iact_addr.v        CSC address vector spad（sparse 用），spad_2r1w wrapper
    spad_weight_data.v      weight data spad
    spad_weight_addr.v      CSC address vector spad（sparse 用），spad_2r1w wrapper
    spad_psum.v             partial sum spad，2R2W（SIMD=2，Eyeriss v2 §IV-B）
    precision_packer.v      spad entry ↔ MAC operand 的 bit slicing（多精度 pack/unpack）
    pe_control.v            PE 主控。Eyeriss v2 sparse PE 是 7 級 pipeline。
                            內含兩段 CSC column read（2026-12-01 由 csc_decode.v 併入）：
                            iact 段（1 lane、sliding window）、weight 段（2 lane）；一個 request 讀一個 column，
                            每拍吐一個 data SPad entry（row/data/gated）；空 column 不出 beat；含 dense mode。
                            做 stage 1–5，一級一拍（2026-10-14）：1 iact addr、2 iact data、
                            3 window 位置 p=k·C0U+r + weight addr、4 weight data、
                            5 psum 位址（count 累加）進 s5 暫存器 → mac_*。stage 6–7 在 pe_psum。
                            window 滑動（2026-10-14，照 paper §IV-A 只換一段）：iact spad 是 sliding-window buffer（`sw_*`，B47），
                            第 k 段在 address[(head+k) mod 9]，k 當 sideband 算 window 位置。
    pe_psum.v               stage 6–7 中跟精度無關的部分：psum 讀寫（前一拍 forwarding、每列 valid bit
                            代替清零），算術全交給 mac_top（a = {iact, iact}, b = {w1, w0}）。
                            輸出：M0 個 psum 兩個一組，out = 本地 + 下面 PE 傳來的 psum（輸出時才加）。
    pe_load.v               PE 輸入 port（iact in / weight in，24b enable/ready，Table II）+ 2 格 FIFO。
                            封包 = header {pkt_n_segment, pkt_n_entry[, reset]}（entry = data SPad 一格：iact 12b、weight 24b = 論文的 2 個 word） + address beats + data beats（格式是本專題暫定，
                            2026-10-14，之後可能改）；一拍寫一個 spad entry。
                            iact = sliding-window buffer（9 個 address / 16 word，新段覆蓋已算完的段，不搬資料）：封包寫在 tail、drop 把 head 移過最舊一段、
                            live + 新段數 ≤ n_segment 才收 header、`sw_full` 標 16 word 的段
    sync_fifo.v             小型同步 FIFO（PE I/O FIFO，深度參數）
    pe_top.v                整合 5 spad + 2 個 pe_load + pe_control + pe_psum；window FSM：RUN → DRAIN → OUT。
                            window 啟動 = buffer 有 n_segment 段 + 上次啟動後收過 iact 封包（fresh）+ weight 已載；
                            算完就 drop 最舊段，OUT 期間載入下一段
  cluster/
    noc_local.v             router → PE 的 local NoC：每顆 PE 靜態聽一個 router，封包前的 routing beat
                            {[23:12] beat 數, mask} 決定送到哪些 PE（B29），所有目標 PE ready 才送
    cluster_top.v           一個 cluster：GLB cluster + 3/3/4 個 router + 2 種 local NoC + 3×4 PE；
                            psum column 鏈長 L（B30）、每顆 PE 一組 cfg（B31）、mesh port 拉出來（B28）
  glb/
    glb_mem.v               一個 SRAM bank，1R1W、同步讀 1 拍，RAM_STYLE 參數選 block / distributed。
                            同一拍讀寫同一位址禁止，模擬時讀到 X
    glb_agen.v              address generator：{base, len, stride, repeat}，欄位寬度是參數
    glb_bank.v              bank + 讀寫 agen + 靜態 bypass（iact: off-chip → router；psum: router → off-chip，40b 原樣）。
                            psum 趟數計數器（cfg_passes = P ≥ 1）：每個 tile 第 0 個寫入 run 寫 bias（off-chip）或 0，
                            第 1..P−1 個寫 router 的 psum，之後 router → off-chip（最後一趟）。
                            LEN_HDR = 1（iact，controller 用）：寫入 run 先收一拍長度，讀取用同一個長度（B44）
    glb_cluster.v           GLB cluster，12 KB：iact 3×(512×24b)、psum 4×(384×40b)、3 條 weight 純接線（Table II）；
                            WGT_REQ = 1：weight 線只在 weight_req 期間打開（B45）
  noc/
    noc_router.v            通用 router（Fig. 11，純組合）：N_SRC/N_DST/WIDTH + route table。
                            src ready = 所有 routed dst 的 AND；multicast 所有 dst 同一拍一起收；無 route 的 src 被擋住
    noc_mesh_iact.v         iact router（4 src/dst，24b，4 modes），noc_router 的 wrapper
    noc_mesh_weight.v       weight router（2 src/dst，24b，unicast / H multicast）
    noc_mesh_psum.v         psum router（3 src/dst，40b，mode = {out_sel, in_sel}）
    noc_mode_control.v      mode selector + arbitration
  mem/
    dma_engine.v            DDR ↔ GLB 搬運（Phase 5）
  top/
    mesh_top.v              ROWS×COLS 個 cluster 接成 mesh（N/S/H，psum 只有北到南），邊界 ready 接 1（B35）
    controller.v            Step 6 controller：scan chain 載入 command（整層 52b（P 9b，B53）+ 每個 cluster 37b，B42），
                            固定順序 FSM：每個 tile bias run，每趟 weight（weight_req 向 off-chip 要一趟，B45）→ iact 寫入 → 計算；
                            由鏈上角色（B43）推 psum mode / bias / 讀 psum / 輸出數，數每個 bank 的輸出
    eyeriss_top.v           controller + mesh_top（LEN_HDR = 1、WGT_REQ = 1），off-chip 資料流由外面送
    accelerator_top.v       頂層整合

tb/
  unit/                     單一 module 測試，檔名對應 rtl 的 module + _tb
                            glb_tb.v：-DBANK_IACT / -DBANK_PSUM / -DCLUSTER，可加 -DRAM_LUT；遇到第一個錯誤就結束；
                            -DBANK_IACT -DLEN_HDR：iact bank 的長度 beat（B44）
                            spad_limit_tb.v：五個 SPad 上限的模擬 assertion，各測剛好等於和超過 1（要加 -DSPAD_LIMIT_TEST）
                            noc_router_tb.v：-DIACT / -DWEIGHT / -DPSUM，逐拍窮舉 + 資料流 scoreboard（back-pressure）
                            noc_local_tb.v：-DIACT（3→12，隨機 listen / mask）/ -DWEIGHT（1→4）
  pe/                       PE 級：1D convolution（dense 版 + sparse 版）
                            pe_conv1d_tb.v：stage 1–5 + 行為 MAC，整列 conv1d 對 golden/conv.py（整批 image）
                            pe_top_conv1d_tb.v：整個 PE 只靠 port 餵資料（滑動 iact 封包、psum_in/out），對 conv1d + psum_in
                            pe_top_simd_pad_tb.v：每個 weight column 非零數為奇數（§IV-B 補零），監看 pad lane 不讀寫 psum port 1
  cluster/                  cluster 級：一層 CONV
                            cluster_conv_tb.v：TB 當 controller 跑整層 CONV（dense / sparse、P=2、bias、R=2），對 conv2d + bias
                            +vec= 換測資：build/cluster_conv_*_vectors.hex（bad_mask / bad_count / r2_bad_chain / deadlock 要 FAIL）；
                            +in_pct / +out_pct 控制 off-chip 速度；每層印 STATS（PE 的計算 / 輸出 / 等 iact 拍數）
  mesh/                     mesh_conv_tb.v：mesh_top（預設 2×1，-DROWS=1 -DCOLS=2 為 1×2）；
                            2×1：Fig. 8 四種模式 + 跨 cluster psum 鏈；1×2：8c / 8e 走 H、DW（weight H）、FC（weight unicast）；
                            8×2（-DROWS=8 -DCOLS=2）：Fig. 9a/9b/9c + 跨 4 個 cluster 的 R=11 psum 鏈，每個約 10–30 s；
                            build/mesh_2x1_bad_{mode,mask}、mesh_1x2_bad_wmode、mesh_8x2_bad_{bcast,chain} 要 FAIL；
                            +no_stats 關 PE 拍數統計，+timeout=N 改等待上限（8×2 的錯誤測資用 2000）
                            （TB 當 controller 的舊版，留作對照；regression 的 8×2 只跑 tb/top 的 controller 版）
  top/                      top_conv_tb.v：eyeriss_top（-DROWS -DCOLS，預設 1×1）。scan 進 command、pulse start，
                            之後 TB 只當 off-chip：iact / bias 把整層資料流一路送，weight 是 DMA 模型（每次 weight_req 上升送一趟），
                            controller 決定何時動。
                            build/top_{1x1,2x1,1x2,8x2}_vectors.hex（1×1 = Step 4 三層 + T=2、T=3）；
                            top_1x1_bad_{T,len}、top_2x1_bad_role、top_8x2_bad_{bcast,chain} 要 FAIL（+timeout=2000 / 5000）；
                            top_{1x1,2x1}_noreset：層與層之間不 reset；+bad_scan_busy / +bad_no_scan / +bad_dma_overrun 要 FAIL

golden/                     Python reference models，跟 rtl 的 module 一一對應
  mult_2x2.py               2×2 + INT8 分解參考
  mult_16x16_dnc.py         各 mode 的參考實作
  fp16_mult.py              完整 FP16 乘法（RNE），對照 numpy.float16
  csc_encode.py             dense tensor → CSC 格式
  csc_decode.py             CSC → dense；column_beats() 是 pe_control 的 CSC column read 參考
  precision_pack.py         多精度 pack/unpack 參考
  spad.py                   5 個 spad 的行為模型 + 產生 testbench 向量
  pe_control.py             stage 1–5 的 MAC op 序列；自我檢查 = 累加結果等於 dense window psum
  pe_psum.py                stage 6–7 + psum 輸出（local + psum_in）
  mac_top.py                mac_top 介面參考（INT8 每 lane 窮舉，signed/unsigned iact）
  pe_load.py                PE 輸入封包的編碼 / 解析
  conv.py                   conv layer 級參考：CONV / depth-wise / FC，iact signed 或 unsigned、weight signed、20b 累加
  glb.py                    GLB：address generator、bank 模型、config 範圍檢查
  noc_local.py              routing beat、local NoC 遞送模型、規則 (a)(b) 檢查
  cluster.py                一個 cluster 跑一層 CONV：RS mapping、iact / weight / bias 資料流、期望輸出
  mesh.py                   Fig. 8 對應表（B34）在 2×1 / 8×2 的 router 檢查；psum 不走水平（B38）；
                            2×1 的 8b/8c/8d/8e + 跨 cluster psum 鏈；1×2 的 8c/8e（H）、DW、FC；
                            8×2 的 Fig. 9a/9b/9c 和 R=11、U=4 的鏈（縱向 stride，B41）
  command.py                Step 6：command 欄位 / 編碼、檢查（角色、P、W ≤ 384、M % T、m0 ≤ 32）、
                            off-chip 資料流（iact 長度 beat）、T ≥ 2 的 tile（依 M 切），寫 top_conv_tb 測資
  noc_router.py             router 逐拍模型 + route table；檢查 8×2 mesh 上每顆 PE 剛好收到一次
  pe_mapping.py             PE 級 mapping：給定 M0/C0/S/U 產生 SPad 內容 + 期望 psum，檢查上限
                            （M0≤32、C0·S≤16、壓縮後 weight≤192 pair），寫 pe_conv1d / pe_top TB 格式
  test_golden.py            unittest：Fig. 16 CSC、SIMD 補零、conv、mapping 上限（python -m unittest test_golden）

sim/Makefile                各 testbench 的 iverilog target
syn/vivado_scripts/         synth_pe / synth_mac / synth_glb / synth_router_chain（U6：16 個 router 的組合路徑）/
                            synth_cluster（一個 cluster_top）；sim_check.tcl：合成後列出 netlist 裡的 sim_*（預期 0）
syn/bench/                  只給合成量測用的 wrapper（router_chain.v），不是設計的一部分
syn/constraints/timing.xdc  clock constraint
docs/plan.md                完整專題計畫（scope / phase / open questions / 參考文獻）
docs/*-reading-notes.md     論文筆記
```

---

## 5. 工作規則

**寫 module 的順序**：Python golden → testbench → RTL → 跑綠 → commit。
不要先寫 RTL 再補 golden，會變成拿 RTL 的 bug 當答案。

**Testbench 策略**：
- 輸入空間小就窮舉（INT2: 16 case、INT4: 256 case、INT8: 65536 case、FP16 mantissa: 4096×4096）
- 空間太大就 random + corner cases（全 0、全 1、只設 MSB、臨界值）
- 一定要印 `PASS (n/n)` 或 `FAIL (n errors)`，方便 grep

**用詞**（B50、B52）：word 只指論文的 12b count-data pair；SPad / GLB bank 的一格叫 entry；port 上一次傳輸叫 beat；一個 20b 值叫 psum（psum bank 一個 entry 放 2 個）。

**改動原則**：增量修改，不要整份重寫。
使用者偏好「在現有結構上擴充」而不是「我幫你重寫一版更好的」。
如果覺得既有設計有問題，先說明問題再問要不要改，不要直接重寫。

**不確定就說**：
scope 上的決定（要不要做某功能、哪個精度優先）要問，不要自己假設。
§7 的 open questions 都還沒有答案，碰到就停下來問。

**Commit 粒度**：一個 testbench 轉綠就 commit 一次。

---

## 6. 建置與測試

```bash
# 單一 testbench
iverilog -g2012 -o build/<name>_tb <需要的 rtl 檔案...> tb/unit/<name>_tb.v
vvp build/<name>_tb

# Python golden
cd golden && python <module>.py
```

有 `` `include "defines.vh" `` 的檔案要加 `-I rtl/include`。

**必須加 `-g2012`** —— 用到 SystemVerilog 的 unpacked array of nets（`wire [3:0] pp [0:7][0:7]`）。

**Vivado**：評估用 part 是 `xc7z020clg400-1`；192 PE 全規模用哪塊板子待教授決定。
腳本在 `syn/vivado_scripts/`，從 PowerShell 或 cmd 跑（從 Git Bash 跑 synth_design 會失敗）。

---

## 7. 尚未決定的事（碰到請停下來問，不要自己假設）

| # | 問題 | 影響 |
|---|---|---|
| ~~Q2-a~~ | ~~signed 做在 datapath 內還是外面包一層？~~ **已定 2026-11-16：signed 做在 datapath 內**，`mult_2x2` 加 `a_signed` / `b_signed`。依據：Eyeriss v2 §II 只寫「psum 以 20-bit 累加」，沒寫二補數；「20b 二補數 → signed 做在 datapath 內」是本專題推論（`docs/plan-v0.5.md` §3.3 (c)） | `mult_2x2.v`、`mult_16x16_dnc.v` |
| ~~Q2-b~~ | ~~weight 是否恆為 signed？~~ **已定 2026-11-16：iact 可設 signed / unsigned**（Eyeriss v2 §II 原文）；**weight 固定 signed 是本專題決定**，paper 沒寫 weight 的 signedness | `mac_top.v`、`mult_16x16_dnc.v` |
| ~~Q2-c~~ | ~~FP16 accumulator 用 FP16 還是 FP32？~~ **已定：FP16**（2026-10-13）。INT 也定為 20b。psum 16b/20b 都放得進 spad 20b | psum spad 寬度、`mac_top.v` |
| Q3 | Precision switching 是 static per-layer 還是 dynamic per-cycle？ | PE control 複雜度、spad 寬度 |
| Q4 | Scope fallback trigger（做不完時砍哪個） | 排程 |
| Q5 | CSC 的 count field 在多精度下怎麼定義？ | `pe_control.v`（CSC column read）、spad 格式 |
| Q6 | 各精度的 SIMD 寬度（INT8=2、INT4=4、INT2=8）教授是否認可？ | `mult_16x16_dnc.v` 的輸出組裝結構 |
| Q7 | 要不要支援 asymmetric（INT4×INT8 之類）？ | MAC mode 數量 |
| Q8 | psum spad 撐不撐得住 SIMD-8？INT2 的 8 lane 全接，還是在 PE 層限制併發 lane 數（出處：`docs/plan-v0.5.md` §6 Q8；Eyeriss v2 Fig. 18 psum SPad 佔 PE 面積 33.6%） | `spad_psum.v` port 數、`pe_psum.v` |
| Q9 | 192 PE 全規模用哪塊板子（評估用 part 是 `xc7z020clg400-1`，待教授決定） | Vivado 全規模設定 |

**Q6 特別重要**：還沒答覆前不要實作 INT4 / INT2 的 SIMD 輸出邏輯。
如果是 1×（非 SIMD），那兩個 mode 跟 INT8 一樣簡單；
如果是 SIMD，輸出要改成多 lane 組裝，結構不同。

---

## 8. 參考文獻

| 文獻 | 用途 |
|---|---|
| Chen et al., *Eyeriss*, JSSC 2017 | RS dataflow、spad sizing rule（§III）、PE 架構（Fig. 12） |
| Chen et al., *Eyeriss v2*, JETCAS 2019 | Cluster 階層（Table II）、HM-NoC（§III）、sparse PE（Fig. 17）、規格（Table IV） |
| Devic et al., NEWCAS 2021 | D&C 多精度 MAC 原則（Fig. 2、Fig. 3、Table I） |
| Devic et al., JLPEA 2023 | Timeloop/Accelergy 評估方法 |
| OpenEye (arXiv) | 架構參考，**不 fork** |
| HMSA, ACM TRETS 2025 | FPGA 混精度 D-MAC/L-MAC，L vs D 的 related work |
| Xilinx UG579 | DSP48E2 規格（位寬待查證） |

### 已確認的論文數字（可直接引用）

**Eyeriss v2 PE spad**（Fig. 17 + Table IV）：
iact addr 9×4b、iact data 16×12b、weight addr 16×7b、weight data 96×24b (SRAM)、psum 32×20b

**Eyeriss v2 cluster**（Table II）：
8×2 cluster array、每 PE cluster 3×4 = 12 PEs、共 192 PEs、GLB cluster 12 KB
（iact 3×1.5 kB + psum 4×1.875 kB）、總 GLB 192 KB、200 MHz、153.6 GOPS

**Eyeriss v1 RS spad sizing rule**（§III）：
weight spad = p×q×S、ifmap spad = q×S、psum spad = p
AlexNet filter row size S：CONV1=11、CONV2=5、CONV3–5=3

**Devic 2021**：
32-bit 需 (32/2)² = 256 個 2×2 units、最多 8 層 adder tree、28nm FD-SOI @ 200MHz、
面積 9930 µm²（比 RI5CY 少 10%）、dynamic power 少 25%、energy efficiency 高 50%
