# Eyeriss v2 INT8 baseline：和論文不同的地方

依據：Eyeriss v2（Chen et al., JETCAS 2019, arXiv:1807.07928）。
這份只記「論文有寫、但 baseline 刻意做得不一樣」的地方，以及論文沒寫、由使用者拍板的決定。
每一條附決定日期和對應的 RTL / testbench。

## 1. 和論文不同

| # | 論文 | baseline 的做法 | 原因 | 決定日期 | 證據 |
|---|---|---|---|---|---|
| D1 | 遇到全零的 count-data pair（SIMD 補零）時，**同時 gate 第二個 MAC 和 psum 的第二組 port**（§IV-B） | **只 gate psum 第二組 port**：讀（stage 6）和寫回（stage 7）都關掉。`mac_top` 的 lane-1 乘積暫存器照樣每拍更新，算出的值不會被使用 | 加 per-lane gating 要改 `mac_top` 介面（2026-10-14 凍結）。乘積暫存器的 CE 延到多精度階段再做 | 2026-10-27 | `pe_psum.v` `rd_c` / `s7_live`；`tb/pe/pe_top_simd_pad_tb.v` |
| D2 | Fig. 11 / §III-C：每個 src 的 enable 只由「自己的 enable + routing mode」產生 | 送到 dst 的 enable 再多 AND 上「這個 src 要送的所有 dst 都 ready」，multicast 同一拍一起收 | 照圖做的話，有一個 dst 沒 ready 時其他 dst 已經收下，src 重送就重複 | 2026-11-07 | `noc_router.v`；`noc_router_tb`（拿掉這個條件會 FAIL） |
| D3 | §II：psum 累加完轉回 8b output activation 才送 off-chip | Step 3 的 psum bypass 把 **40b 原樣**送到 off-chip port，沒有 20b→8b 轉換 | 論文沒寫轉換方法，先不做 | 2026-11-07 | `glb_bank.v`、`glb_tb` |

D1 的影響只在功耗，不影響結果：被 gate 的 lane 不讀也不寫 psum SPad。
另外，pad pair 的乘積本來就是 0，所以就算 psum port 沒有 gate，psum 的值也不會變。
因此 `pe_top_simd_pad_tb` 直接監看 psum port 1 的讀寫，不只比對輸出值。

## 2. 論文沒寫、已拍板的決定

| # | 問題 | 決定 | 依據 | 決定日期 | 證據 |
|---|---|---|---|---|---|
| B1 | weight port 在未壓縮時要不要吃 3×8b | **不要**。weight 不管壓不壓縮都是一拍一個 24b word（2×12b pair），不做 3→2 重新打包 | §III-C 的「3×8b 未壓縮或 2×12b pair」只舉 iact 為例；Table II 只寫 weight router 24b/port | 2026-10-27 | `pe_load.v`、`golden/pe_load.py` |
| B2 | 未壓縮 weight 的 count 由誰保證是 0 | **PE 自己清**：`pe_load` 在 `!sparse_en` 時把兩個 lane 的 count 欄位寫成 0，不管 beat 帶什麼 | §IV-A：未壓縮模式 count 固定為 0 | 2026-10-27 | `pe_load_tb`（`-DWEIGHT`，一半的 dense 封包故意在 count 欄位塞垃圾） |
| B4 | weight 是 signed 還是 unsigned | **signed**（8b 二補數）。iact 照論文可設定 signed / unsigned | §II 只說 iact 可設定 signed / unsigned，沒提 weight（原 Q2-b） | 2026-10-28 | `golden/conv.py` `check_operands` |
| B5 | PE mapping 的上限 | M0 ≤ 32、C0·S ≤ 16（iact window）、壓縮後 weight ≤ 192 個 12b pair（含 count overflow 佔位與 SIMD 補零）。另外檢查本專題 SPad 排法需要的：⌈S/U⌉ ≤ 9 段、每個 window 實際存的 iact word ≤ 16。mapping / tiling 不做搜尋，只接受給定的 M0/C0/S/U | §IV-A（SPad 大小 → 上限）；論文沒公開 mapper | 2026-10-28 | `golden/pe_mapping.py`、`golden/test_golden.py` |
| B6 | router port 編號 | iact：0 local（src GLB、dst PE cluster）、1 N、2 S、3 H。weight：0 local（src GLB、dst 一列 PE）、1 H。psum：0 GLB、1 PE column（src 最上面的 PE、dst 最下面的 PE）、2 垂直（src 來自北、dst 往南） | §III-C 只描述連到哪裡，沒給編號 | 2026-11-07 | `noc_mesh_*.v`、`golden/noc_router.py` |
| B7 | routing mode 編碼與支援範圍 | 每個 router 各一個 m。iact 2b：0 unicast、1 H multicast、2 V multicast、3 broadcast。weight 1b：0 unicast、1 H multicast（§III-C-2 沒有垂直連線；Fig. 9b 的 broadcast = 每列 cluster 各做 H multicast）。psum 2b {out_sel, in_sel}，不用 4 modes | §III-C 只列 mode 名稱 | 2026-11-07 | `defines.vh`、`noc_mesh_*.v` |
| B8 | 每個 mode 的 src→dst 表 | 見 `noc_mesh_iact.v` 表頭。broadcast 時垂直進來的資料不往橫向轉，否則另一個 column 收到兩次。dst 依 enable 選 data，router 不仲裁，兩個 src 同時送到同一個 dst 是非法設定 | §III-C 只舉 horizontal 的例子 | 2026-11-07 | `golden/noc_router.py` `mesh_delivery`（96 種 mode × 起點，每顆目標 PE 剛好一次）、`mesh_walk` |
| B9 | router 的時序 | 純組合邏輯、無 pipeline register；沒有 src 時 data 輸出 0 | §III-C：「mainly consists of muxes」 | 2026-11-07 | `noc_router.v` |
| B10 | 目前 mode 沒有 route 的 src | ready = 0，資料被擋住，不丟棄（使用者確認） | 論文沒寫 | 2026-11-07 | `noc_router_tb` |
| B11 | mesh 設定的合法性 | 兩條規則，違反就報錯：(a) 同一個 router 同一拍有兩個以上的 src 要送到同一個 dst；(b) ready / enable 的依賴圖有環（真正的組合迴圈）。單純的雙向流動不算錯。Step 5 的 Fig. 8 模式對應表要用 (a) 驗證 | 使用者決定；router 不仲裁（B8） | 2026-11-07 | `golden/noc_router.py` `mesh_walk`、`check_no_comb_loop` |
| B15 | GLB bank 的 word width 和深度 | iact 512×24b、psum 384×40b，一個 word 一個 router port beat。容量以 1 kB = 1024 B 算，等於 Table II 的 1.5 kB、1.875 kB | Table II 只給容量和 port 寬度 | 2026-11-07 | `golden/glb.py`、`glb_cluster.v` |
| B16 | GLB address generator | `{base, len, stride, repeat}`：repeat 趟，每趟連續 len 個位址，第 k 趟從 base + k·stride 開始。欄位寬度是參數，config 先用靜態 `cfg_*` port | §II 只提每層一個 2134-bit command，內容沒公開 | 2026-11-07 | `glb_agen.v`、`glb_agen_tb` |
| B17 | GLB 同一拍讀寫同一位址 | 禁止，由 config 保證。TB 用 assertion 檢查。RTL 不依賴讀到的值：模擬時 `glb_mem` 回 X | 論文沒寫；BRAM 的 write mode 未定（Vivado 報告：寫 port READ_FIRST、讀 port WRITE_FIRST） | 2026-11-07 | `glb_mem.v`、`glb_tb`、`glb_mem_tb` |
| B18 | GLB 的記憶體實作 | 同一份 RTL，`RAM_STYLE` 參數切換，預設 block。一個 cluster 的合成結果見下面 | 論文是 ASIC SRAM | 2026-11-07 | `syn/vivado_scripts/synth_glb.tcl` |
| B19 | GLB bypass 與 off-chip 路徑 | 每個 bank 一個靜態 bit。iact：off-chip → router，bank 不動作。psum：router → off-chip，寫入不動作，讀取照常（最後一趟要讀回存的 psum）。沒有地方去的資料 ready = 0，不丟棄。**2026-11-14 修改（因為 B25 選了 A）**：psum bank 新增 off-chip → bank 的寫入路徑，只用來在每個 tile 開始前寫入 bias；bank → off-chip 的讀出路徑仍然不開，所以 B23 不變 | §II、§III-C 只說可接 off-chip。off-chip → psum bank 這條路論文沒寫：§II 只寫 iact 可以從 off-chip 存進 GLB，psum 只寫離開 PE cluster 後存進 GLB | 2026-11-07，2026-11-14 修改 | `glb_bank.v`、`glb_tb`（寫入路徑待實作） |
| B20 | weight 通道 | `rtl/glb/` 留 3 條純接線，off-chip → weight router，不存（§II、§III-C-2） | 接線位置跟論文一致 | 2026-11-07 | `glb_cluster.v` |
| B21 | SPad 上限的檢查 | 五個 SPad 都只在模擬檢查（`ifndef SYNTHESIS`，超過就 `$fatal`），硬體不檢查：iact addr 9 段、iact data 16 word（含 ring 裡已有的）、weight addr 16 行（sparse）、weight data 96 word（`pe_load`），psum M0 ≤ 32（`pe_psum`）。硬體真的收到會蓋掉舊資料，由 golden 擋（B5、B12） | 使用者決定；上限出自 §IV-A、Fig. 17 | 2026-11-11 | `pe_load.v`、`pe_psum.v`、`spad_limit_tb`（每個上限各測剛好等於、超過 1） |
| B22 | psum 何時存 GLB、何時送 off-chip（原 U8） | config 每層只下一次，但要能寫明「前面幾趟的 psum 存 GLB，最後一趟改送 off-chip」，由硬體的趟數計數器自動切換。欄位怎麼排在 Step 5 定。目前 `glb_bank` 的 bypass 還是靜態 bit，Step 5 改 | §II：psum 一律存 GLB，只有最終 output 跳過 GLB；§II 的 command 整層靜態不變 | 2026-11-11 | （Step 5） |
| B23 | 一個 tile 的 psum 放不放得下 GLB | 每個 psum bank 在趟與趟之間存的 psum ≤ 384 word × 2 = 768 個，最多 4 個 bank；放不下就報錯。因為 psum bank 沒有通往 off-chip 的路（B19），中途不能搬出去 | 使用者決定 | 2026-11-11 | `golden/glb.py` `check_psum_tile` |
| B24 | address generator 欄位寬度（原 U9） | 預設 ADDR 9b、LEN 10b、STRIDE 9b、REPEAT 8b，趟數 PASS 4b（2026-11-14 加），**暫定**。超出欄位範圍時 golden 報錯，不截斷 | 使用者同意暫定值；論文沒寫 | 2026-11-11 | `golden/glb.py` `check_agen`、`glb_agen.v` |
| B25 | bias（原 U11） | bias 當作 psum 初始值：只在 psum 鏈起點的 cluster、每個 output tile 的第一趟送入，條件跟 U4 相同。沒有 bias 的層送 0，0 或 bias 由每層靜態的 config bit 選；**2026-11-14（原 U14）：送 0 = bank 自己在 bias run 寫 0**，不需要 off-chip 送資料。理由：有沒有 bias 走同一條路，只要測一套。代價：沒有 bias 的層每個 tile 也多花 W 拍（每個 bank），之後評估時再看要不要改成在讀取端送 0。**bias 從哪裡來：A**（2026-11-14）：每個 tile 開始前，從 off-chip 把 bias 寫進 psum bank（B19 的新路徑），只有 psum 鏈起點的 cluster 寫 | 論文沒提 bias。參考 OpenEye（arXiv:2606.01450 §2.4；commit 31ec523 的 `OpenEye_FPGA.v` GET_BIAS 和 psum buffer），只作參考，RTL 自己寫 | 2026-11-11，2026-11-14 選 A | `golden/conv.py`（`bias=`，bias 和累加超出 20b 會 warning 並記下 layer / 位置） |
| B26 | column 最下面那顆 PE 第一趟的 psum 初始值（原 U4） | **GLB 先寫 0**（2026-11-14）：跟 bias 同一個寫入 run（B25），bias_en = 0 時寫 0。U4 選項 B 的「讀取時第一趟送 0」不做（之前沒有實作，所以沒有要拿掉的 RTL） | 跟 B25 同一個理由：只有一條路徑；代價同 B25 | 2026-11-14 | `glb_bank.v`、`glb_tb`（`bias_en = 0` 的 tile） |
| B27 | psum bank 的寫入來源怎麼切換（原 U13） | **趟數計數器**，跟 B22 共用。每層靜態設定 P（`cfg_passes`，P = 0 表示不用計數器）。每個 tile 有 P 個寫入 run：第 0 個寫 bias（或 0），第 1..P−1 個寫 router 回來的 psum；P 個做完 tile 就結束，router 回來的資料改送 off-chip（最後一趟）；下一個寫入 start 開始新的 tile。P = 1 時只有寫 bias。controller 要等最後一趟送完，才能開始下一個 tile。另外只在模擬加一條檢查：tile 裡第 r 個讀取 run 只能讀第 r 個寫入 run 寫過的位址（B17 只抓得到同一拍，抓不到讀得比寫快） | B22、B19（最後一趟 bank 只讀不寫）；論文只寫每層 command 靜態不變（§II） | 2026-11-14 | `glb_bank.v`（`sim_stale`）、`glb_tb`（P = 1、2、3、4、5，含 bias 和 0，每種 2–3 個 tile） |
| B28 | cluster 的 mesh port | `cluster_top` 把 router 的 N / S / H port 拉出來，單一 cluster 時接閒置（Step 4 只用 unicast） | 為之後的 8×2 mesh 留介面 | 2026-11-14 | `cluster_top.v`、`cluster_conv_tb` |
| B29 | local NoC 怎麼選 PE | 每顆 PE 靜態聽一個 router（`cfg_iact_listen`）；每個封包前加一個 routing beat `{[23:12] 封包 beat 數, [11:0] 目標 PE mask}`（weight 用 4b mask），由送資料的一方算好。local NoC 只鎖 mask、倒數 beat 數，不解析封包；routing beat 不送進 PE。封包 beat 要等 mask 內所有 PE 都 ready 才送，同一拍一起收。格式跟封包格式一樣是本專題暫定。golden 檢查：(a) 每顆 PE 整層的 iact 都來自它聽的 router；(b) mask ⊆ 聽這個 router 的 PE | §III-C-1 只說 all-to-all；v1（JSSC 2017 §V-B）的 GIN 是 tag 多播、所有目的地 PE 都 ready 才送，跟 D2 一致。比較過「mask 放 header + NoC 解析長度」：header 有空位（iact [23:10]、weight [23:12]），但 NoC 要依 sparse / dense 和封包種類重算 address beat 和 data beat 數，等於重做 `pe_load` 的解碼；routing beat 只要一個計數器 | 2026-11-14 | `noc_local.v`、`golden/noc_local.py`、`noc_local_tb`、`cluster_conv_tb` |
| B30 | psum column 的鏈長 | 每個 column 一個靜態鏈長 L ∈ {1, 2, 3}（`cfg_chain_len`）：psum router 的 src 接第 L−1 列 PE 的輸出，上面的 PE 不接 psum。這是 v1 §V-B 每顆 PE 靜態選 psum 來源（GIN 或 LN）的簡化，v2 論文沒寫 | v1 JSSC 2017 §V-B；每個 column 只有 1 個 psum router（§III-C-3），一條鏈就夠 | 2026-11-14 | `cluster_top.v`、`cluster_conv_tb`（R = 2 用 L = 2） |
| B31 | PE config | 每顆 PE 一組靜態 cfg | §II：每層的 command 含每顆 PE 的 workload distribution | 2026-11-14 | `cluster_top.v` |
| B32 | Step 4 的 controller | TB 當 controller：靜態 config、GLB start pulse、off-chip 資料流。真正的 controller 和 command 格式留到 Step 5 / 6 | §II 的 2134-bit command 沒公開 | 2026-11-14 | `cluster_conv_tb` |
| B33 | cluster TB 的 mapping 和 iact 順序 | v1 的 RS mapping：PE(i, j) 拿 filter 第 i 列、ifmap 第 i+j 列，第 j 個 column 輸出第 j 列；ifmap 第 h 列放在 iact bank / router h mod 3。每個 router 依 window 交錯送：每個 window e，依序送它負責的每一列的第 e 個封包。**2026-11-14 更正**：之前寫「整列送完才換下一列會 deadlock」是推論，沒有驗證過，而且不對。照列號由小到大整列送，這個 mapping 不會卡住，因為每個 column 的 3 列分屬 3 個不同的 router，PE 也能先緩衝一個小封包。router 1 先送完第 4 列才送第 1 列，就會卡住。這兩個結果 golden（U17 的檢查）和 RTL 一致 | Step 4 決定 7；mapping 不做搜尋 | 2026-11-14 | `golden/cluster.py`、`cluster_conv_tb` |
| B34 | Fig. 8 四種模式怎麼對應到設定 | router mode 決定送到哪些 cluster，local NoC 的 mask（B29）決定 cluster 裡哪些 PE 收。8b = unicast + 一顆 PE；8d = unicast + 多顆 PE；8c = 經 mesh 送到所有目標 cluster（broadcast）+ 全部 PE；8e = 同一個 cluster 的幾個來源，各自經 mesh 送到所有目標 cluster + 部分 PE。不需要「經過但不收下」的 mode | 依據 Fig. 8（PDF 第 6 頁，2×1、每個 cluster 2 個 router / 2 顆 PE）；正文只寫 8b、8c（§III-B） | 2026-11-14 | `golden/mesh.py`（2×1 和 8×2 都用 B11 (a)、dead end、`check_no_comb_loop` 驗證）、`mesh_conv_tb`（2×1，四種各跑一次） |
| B35 | mesh 邊界（原 U5） | 選 (a)：沒有鄰居的 dst 把 ready 接 1，資料送出去就沒了；沒有鄰居的 src 不會收到資料。golden 先擋掉依賴邊界的錯誤設定：B11 加一條 dead end 檢查，資料進到一個沒有 route 的 router（會被 B10 擋住、整個 multicast 卡死）就報錯。例：V multicast 一定會走到 column 的盡頭，旁邊的 router 如果是 H mode 就是 dead end | 使用者決定 | 2026-11-14 | `mesh_top.v`、`golden/noc_router.py` `MeshDeadEndError` |
| B36 | psum 鏈跨 cluster（原 U15） | 只允許 P = 1：鏈起點的 cluster 讀 bias，中間的 cluster 往下傳，終點的 cluster 寫進自己的 GLB、送 off-chip。psum router 的 mode：起點 {out_sel=1, in_sel=0}、中間 {1, 1}、終點 {0, 1} | psum NoC 只有北到南（§III-C-3），多趟時讀寫端對不上 | 2026-11-14 | `golden/mesh.py` `psum_chain_modes` / `check_psum_chain`（2×1 和 8×2）、`mesh_conv_tb`（8d + 跨 cluster 鏈） |
| B37 | 送資料的順序（原 U17） | 固定依 window 交錯送；每一層的 config 都要先過 `check_deadlock`（跨 cluster 的鏈也算） | 使用者決定 | 2026-11-14 | `golden/cluster.py`、`golden/mesh.py` |
| B38 | psum 不走水平方向 | golden 的 `check_psum_layout` 擋下任何有水平（或斜向、往上）一步的 psum 鏈；psum router 本來就沒有 H port | §III-C-3：psum 只在垂直方向累加，mesh 的水平連線拿掉了 | 2026-11-14 | `golden/mesh.py`（水平、斜向、往上各一個反例） |
| B39 | 1×2 上 Fig. 9 的 weight 傳法 | DW 層（Fig. 9b）：weight 從 cluster 0 經 H 送到兩個 cluster（weight router 都設 H multicast），iact 各 cluster 自己 unicast。FC 層（Fig. 9c）：weight 各 cluster 自己 unicast、一個封包送一顆 PE；iact 從 cluster 0 經 H 送到兩個 cluster | Fig. 9b / 9c、§III-B | 2026-11-14 | `golden/mesh.py` `scen_dw` / `scen_fc`、`mesh_conv_tb`（1×2） |
| B40 | Fig. 9 在 8×2 上的對應 | 9a CONV：iact interleaved，(0,0) 的 3 個 bank 各送 ifmap 第 h 列（broadcast mode，一定先經 H 到 (0,1)，再往南走兩個 column），mask 是 RS 對角線、16 個 cluster 都一樣；weight grouped，各 cluster 從自己的來源送給自己的 PE，不同 cluster 算不同的 output channel。9b DW：weight broadcast（weight 沒有垂直連線，所以是每一列 column 0 的 cluster 經 H 送給同一列兩個 cluster，B7），iact 各 cluster unicast。9c FC：iact 從 (0,0) broadcast 到 16 個 cluster、mask 全開，weight 各 cluster unicast、一個封包一顆 PE；因為所有 PE 收同一份 iact，一個 column 的 3 顆 PE 各拿 weight 的一部分，column 算的是 weight 為總和的 FC（合成的 layer，跟 8c 一樣） | Fig. 9（PDF 第 7 頁）；§III-B：CONV 的 iact 和 weight 一個 grouped、一個 interleaved | 2026-11-14 | `golden/mesh.py` `scen_9a` / `scen_9b` / `scen_9c`、`mesh_conv_tb`（8×2） |
| B41 | 縱向 stride 和跨 4 個 cluster 的 psum 鏈 | mapping 加縱向 stride：PE(i, j) 拿 ifmap 第 i + U·j 列（橫向 stride 由 PE 處理）。驗收用 R = S = 11、U = 4、P = 1，跟 AlexNet CONV1 一致（Table III：M0 = 12、C0 = 1、S = 11）；4 條鏈各跨 4 個 cluster，每個 cluster 接 3 / 3 / 3 / 2 列 PE（L = 3/3/3/2），psum mode 由上到下 10 / 11 / 11 / 01。**U ≥ 2 是本專題的限制**：B5 的 iact ring 最多 9 段，⌈S/U⌉ ≤ 9，S = 11 時 U = 1 會要 11 段 | Table III、B5、B36 | 2026-11-14 | `golden/mesh.py` `scen_chain11` |
| B12 | iact 實際要存的 word 超過 16 | 報錯，不自動截斷。C0·S ≤ 16 是 window 大小（§IV-A），另外實際存的 word 也要 ≤ 16（SPad 16×12b，Fig. 17）。因為整段存（下面的算式），實際存的可能比 C0·S 多 | SPad 只有 16 格 | 2026-11-07 | `golden/pe_mapping.py`、`test_golden.py` `test_iact_window_stored_words` |
| B13 | 20b 累加溢位 | RTL wrap（二補數）。golden 的 conv 參考遇到溢位印 warning，並在 `OVERFLOW_LOG` 記下 layer 和位置（m、f、e、c、r、s） | §II 只說 20b 累加，沒寫溢位 | 2026-11-07 | `golden/conv.py`、`test_golden.py` |
| B14 | depth-wise 的 channel multiplier | 假設為 1（每個 channel 一個 filter） | §III 只說 DW 層沒有 input / output channel 可以 tiling，沒寫更一般的情況 | 2026-11-07 | `golden/conv.py` `conv2d_dw` |
| B3 | FPGA 上的 clock gating 怎麼做 | 用**暫存器的 CE**，不用 BUFGCE / BUFHCE | 7 系列的 BUFG 只有 32 個，數量不夠 | 2026-10-27 | （尚未用到；D1 的 CE 延到多精度階段） |

B18 的合成結果（`xc7z020clg400-1`，一個 `glb_cluster`，OOC，只到 synth）：

| RAM_STYLE | Block RAM Tile | RAMB36 | RAMB18 | LUT as Memory | Slice LUTs | Registers |
|---|---|---|---|---|---|---|
| block | 5.5 / 140 | 4 | 3 | 0 | 1191 | 791 |
| distributed | 0 | 0 | 0 | 2064 / 17400 | 3763 | 1023 |

只合成了一個 cluster。16 個 cluster 是 5.5×16 = 88 / 140、2064×16 = 33024 / 17400，這是**乘出來的推估**，不是 16 個一起合成的結果。

## 3. 未定義項目（還沒決定）

| # | 問題 | 何時決定 |
|---|---|---|
| U6 | router 之間要不要加 pipeline 暫存器。**目前維持純組合，不加**（2026-11-14）。量測：16 個 iact router 串成一條（`syn/bench/router_chain.v`，暫存器到暫存器，mode 也從暫存器來），`xc7z020clg400-1` 合成後（沒有 place & route）最差路徑 10.435 ns、14 級 logic；2 個 router 時只有 1 級。單顆 PE 合成的 data path 是 9.129 ns（`syn/reports/pe_top_xc7z020clg400-1/timing.rpt`，5 ns 時 WNS −4.136 ns），router 鏈比它慢約 1.3 ns，所以**全規模時 router 鏈會略超過 PE，成為最慢的路徑**。因為 8×2 只做模擬、FPGA 的目標頻率還沒定，所以先不加 pipeline | 板子和目標頻率確定後再決定 |
| U12 | bias 的位寬和格式（論文沒寫）。golden 目前接受任何整數，超出 20b 就 warning | 等 workload 決定 |
| U18 | 8e 在 8×2 上是否需要只送給一部分 cluster：Fig. 8 只畫 2×1。如果需要，要回頭討論「經過但不收下」的 mode | 8×2 時 |
| U19 | routing beat 跟著資料走過 mesh，每個收到的 cluster 都用同一個 mask；不同 cluster 要不同 mask 的情況論文沒討論。目前的做法：每個 cluster 的 GLB 各存一份需要的 ifmap 列，各自 unicast（2×1 的 8d + 鏈、8×2 的 R = 11 鏈都這樣做）。**代價**：同一列 ifmap 在幾個 GLB 裡重複存，off-chip 傳輸也重複一次。R = 11 鏈的例子：ifmap 第 h 列給所有 i + 4j = h 的 PE，這些 PE 分散在鏈上不同的 cluster、不同的位置，所以一列可能存在 2 到 3 個 GLB 裡。**Step 8 跑真正的 AlexNet CONV1 mapping 時一定要回來處理** | 延後；Step 8 前要決定 |
| U20 | controller 和 command 格式（Step 6）。照目前的 cfg port 估算，每個 cluster 約 1,000 bit、16 個 cluster 約 16,000 bit；論文整顆晶片只用 2134 bit（§II），代表很多欄位共用。這是估算，還沒逐欄位算 | Step 6 |
| U16 | routing beat 的額外 beat 和 iact NoC 是不是瓶頸。每個封包多一拍：dense layer 每趟 78 拍 iact 裡有 24 拍是 routing beat（31%），sparse 約 26%。在 `cluster_conv_tb` 量每顆 PE 的拍數（量的範圍是每一趟讀 iact 到算完；off-chip 全速，`+in_pct=100 +out_pct=100`；12 顆 PE 平均，兩趟加總）：dense 324 拍裡計算（RUN + DRAIN）200、輸出（OUT）69、等 iact 46、其他 8；sparse 245 拍裡計算 114、輸出 79、等 iact 43、其他 8。等 iact 的拍數中，dense 28、sparse 27 拍發生在每趟第一個 window 之前（啟動延遲），之後平均每個 window 約 3 拍。每個 router 每趟只送約 26 拍，約佔一趟的 16%。**判斷：iact NoC 不是瓶頸**，比較大的額外成本是輸出（column 一起往上送）。設計不改 | Step 5 評估效能時再看 |

## 附註

`docs/pe-progress-2026-10-15.md` 第 1 節寫「iact / weight port 一拍 3 個 8b 未壓縮值」，其中 weight 的部分不對（RTL 從來沒有 3×8b 的 weight beat），以 B1 為準。
那份是 2026-10-15 meeting 的紀錄，所以沒有改原文。
