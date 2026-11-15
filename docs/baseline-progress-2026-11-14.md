# Eyeriss v2 INT8 baseline：Step 0–4 進度整理（2026-11-14）

這份整理一個 Claude Code session 做完的事，時間是 2026-10-28 到 2026-11-14。
所有決定的細節（日期、依據、對應檔案）都記在 [baseline-deviations.md](baseline-deviations.md)，這裡只寫重點，用那份文件的編號（D / B / U）互相對照。

---

## 總覽

| Step | 內容 | 狀態 | Commit |
|---|---|---|---|
| 0 | 檢查 `pe_top`，修 dense weight 的 count，測 SIMD 補零 | 完成 | `c0904fc` |
| 1 | Python golden：conv 參考、CSC、PE mapping | 完成 | `fb63752` |
| — | CLAUDE.md 加上 §0 baseline 工作規則、更新進度 | 完成 | `c3e49fc` |
| 2 | 三種 mesh router（iact / weight / psum） | 完成 | `1709486` |
| 3 | GLB cluster（`rtl/glb/`），合成一個 cluster | 完成 | `02f327d` |
| — | Step 3 審查：五個 SPad 上限檢查、psum tile 檢查、收進合成腳本和設計文件 | 完成 | `3676a7e` |
| 4 | bias（golden）| 完成 | `28b156b` |
| 4 | psum bank 的 bias 寫入路徑和趟數計數器 | 完成 | `42633c2` |
| 4 | cluster 整合：`noc_local`、`cluster_top`、整層 CONV | 完成 | `a55b7ae` |
| — | Step 4 審查：deadlock 檢查、mutation 測資、PE 拍數 | 完成 | `c3df7bc` |
| 5 | 2×1 垂直 mesh | 完成 | `8c34d03` |
| 5 | 1×2 水平 mesh | 完成 | `68f2dd3` |
| — | `.gitattributes`（LF） | 完成 | `0bf1b03` |
| 5 | 8×2 mesh（只做模擬） | 完成 | `6d0a924` |
| — | `noc_router` 的改名（使用者修改）和 TB 跟著改 | 完成 | `40f186b` |
| 6 | controller 和 command 格式 | 完成 | 未 commit |

更早（這個 session 之前）：單顆 PE 板上驗證，見最後一節。

最後一次全部回歸：36 次 TB 執行全部 PASS，`test_golden` 21/21 OK。

---

## Step 0：檢查 pe_top，補兩處

- **dense weight 的 count（B2）：** `pe_load` 在 `!sparse_en` 時，把兩個 lane 的 count 都寫成 0（§IV-A：未壓縮時 count 固定為 0）。
- **weight port 格式（B1）：** weight 不管壓不壓縮都是一拍一個 24b word（2×12b），不做 3×8b。
- **clock gating（B3）：** 用暫存器的 CE，不用 BUFGCE。
- **SIMD 補零（§IV-B）：** 新的 `pe_top_simd_pad_tb`，每個 weight column 的非零數都是奇數。monitor 直接看 psum port 1，確認補零那一拍不讀也不寫。
- **跟論文的差異（D1）：** 只關掉 psum 第二組 port，沒有關第二個 MAC，因為 `mac_top` 介面已凍結。
- **Mutation test：** 舊版 `pe_load` 跑新向量會 FAIL。拿掉 gating 時 psum 輸出值仍然正確，只有 monitor 抓得到，所以 monitor 是必要的。

## Step 1：Python golden model

- **`golden/conv.py`**
  - 支援 CONV、depth-wise（B14：channel multiplier = 1）、FC。
  - iact 可設 signed / unsigned，weight 是 signed（B4）。
  - 20b 累加用 wrap（B13）。溢位時印 warning，並記到 `OVERFLOW_LOG`，內容是 layer 和位置。
- **`golden/csc_encode.py`：** SPad 放不下時丟 `SpadLimitError`，另有 `padded_pairs` 計算存進 SPad 的 pair 數，含 SIMD 補零。
- **`golden/pe_mapping.py`：** 給定 M0/C0/S/U，產生 SPad 內容和期望 psum；不做 mapping 搜尋。
  - 論文的上限（§IV-A）：M0 ≤ 32、C0·S ≤ 16、壓縮後 weight ≤ 192 pair。
  - 我們排法要的上限：⌈S/U⌉ ≤ 9 段、每個 window 實際存的 iact word ≤ 16（B12）。
  - 超過就報錯，不截斷。
- **`golden/test_golden.py`：** unittest，含 Fig. 16 CSC、SIMD 補零、conv、mapping 上限。
- **Table III 檢查：** 稀疏 AlexNet 的 8 種 (M0, C0, S) 都放得進一顆 PE，也拿這組測資跑過現有的 PE TB。
- **單顆 PE 不會溢位：** 一個 window 最多 16 個 MAC，16×255×128 = 522240，小於 2¹⁹−1。
- **既有測資沒變：** 重新產生的 PE 測資跟改之前逐位元組相同。

**window 超過 16 的例子（C0=3、S=5、U=4）：**
- window 只有 C0·S = 15 個 iact。
- 但 iact 是整段存的，要 ⌈5/4⌉ = 2 段 × 12 = 24 個 word。
- 多出的 9 個是下一個 window 的資料，所以要報錯。

## Step 2：三種 mesh router（`rtl/noc/`）

**規格（Table II、§III-C、Fig. 11）：**
- iact：4 src/dst，24b。
- weight：2 src/dst，24b。
- psum：3 src/dst，40b。
- 純組合邏輯（B9），由通用的 `noc_router.v` 加三個 wrapper 組成。

**跟論文不同的地方（D2）：** dst 收到的 enable 再加一個條件：這個 src 要送的所有 dst 都 ready，所以 multicast 一定是所有 dst 同一拍一起收。如果照 Fig. 11 原樣做，有一個 dst 卡住時，其他 dst 會重複收到同一筆。

**自己定的規則：**
- port 編號、mode 編碼、每個 mode 的 route 表（B6–B8）。
  - weight 只支援 unicast 和 H multicast。
  - psum 的 mode 是 `{out_sel, in_sel}`。
- 目前 mode 沒有 route 的 src，ready = 0，資料被擋住不丟棄（B10）。

**golden 的 mesh 檢查（B11）：**
- (a) 同一個 router 同一拍有兩個 src 要送到同一個 dst，就報錯。
- (b) ready / enable 的依賴圖不能有環；單純的雙向流動不算錯。
- 在 8×2 mesh 上，所有 mode × 所有起點，每顆目標 PE 都剛好收到一次。

**TB：** 逐拍窮舉，加上資料流 scoreboard，測 back-pressure。遇到第一個錯誤就結束。4 種故意改壞的 RTL 都抓得到。

## Step 3：GLB cluster（`rtl/glb/`）

**結構：**
- 每個 bank 的大小（B15）：iact 3 × 512×24b、psum 4 × 384×40b，合計 12 KB（Table II）。
- weight 不存，留 3 條純接線（B20）。

**address generator（B16、B24）：**
- 參數是 `{base, len, stride, repeat}`：跑 repeat 趟，每趟連續 len 個位址，每趟起點加 stride。
- 欄位寬度是參數，預設值是暫定的。超出範圍時 golden 報錯。

**讀寫衝突（B17）：** 同一拍讀寫同一位址禁止。模擬時讀到 X，TB 用 assertion 檢查。

**bypass（B19）：**
- iact：off-chip 直接送 router。
- psum：router 直接送 off-chip，40b 原樣，還沒做 20b→8b 轉換（D3）。
- psum bank 不能直接讀到 off-chip。

**psum 何時存、何時送出（B22）：** 前面幾趟存 GLB，最後一趟送 off-chip，由硬體的趟數計數器切換。欄位怎麼排留到 Step 5。

**psum tile 檢查（B23）：** 每個 bank 存的 psum 不能超過 768 個（384 word × 2），超過就報錯。

**合成結果（B18）：** `xc7z020clg400-1`，一個 cluster，只跑 OOC synth。

| RAM_STYLE | Block RAM Tile | LUT as Memory | Slice LUTs |
|---|---|---|---|
| block | 5.5 / 140 | 0 | 1191 |
| distributed | 0 | 2064 / 17400 | 3763 |

16 個 cluster 約 88 / 140 個 BRAM tile，這是乘出來的推估，不是 16 個一起合成的結果。

## Step 3 審查與其他

**SPad 上限檢查（B21）：**
- 五個 SPad 都加了只在模擬生效的上限檢查，硬體不檢查：iact addr 9、iact data 16、weight addr 16、weight data 96、psum M0 32。
- `spad_limit_tb` 對每個上限各測剛好等於、超過 1 的情況。

**Git：**
- 收進 `syn/vivado_scripts/`、`pe_ooc.xdc`，以及 `docs/` 的設計文件。
- 報告、`.Xil`、log 由 `.gitignore` 排除。
- `Eyeriss_v2_meeting.pptx` 沒有收。

**Vivado：** 要從 PowerShell 或 cmd 跑；從 Git Bash 跑 `synth_design` 會失敗。

## Step 4：bias 和 cluster 整合

**bias（B25–B27，`28b156b`、`42633c2`）：**
- bias 當作 psum 初始值，只在 psum 鏈起點的 cluster、每個 output tile 的第一趟送入。
- 來源選 A：每個 tile 開始前，從 off-chip 寫進 psum bank（B19 跟著修改）。
- 沒有 bias 的層由 bank 自己寫 0（U4 → B26：GLB 先寫 0）。
- 寫入來源由趟數計數器切換，跟 B22 共用：每個 tile P 個寫入 run，第 0 個寫 bias，第 1..P−1 個寫 router 的 psum，之後送 off-chip。
- golden 的 `conv.py` 加了 `bias=`，bias 加累加超出 20b 時印 warning、記下位置。

**cluster 整合（B28–B33，`a55b7ae`）：**
- `noc_local`：每顆 PE 靜態聽一個 router，封包前加一個 routing beat `{beat 數, mask}`，所有目標 PE 都 ready 才送。
- `cluster_top`：GLB + 3/3/4 個 router + local NoC + 12 顆 PE；psum column 的鏈長 L、每顆 PE 一組 cfg、mesh port 拉出來。
- `cluster_conv_tb`：TB 當 controller，用 v1 的 RS mapping 跑整層 CONV，結果跟 `conv2d + bias` 逐字相同。

| TB | 結果 |
|---|---|
| `noc_local_tb -DIACT`（3→12，隨機 listen / mask） | PASS (36355/36355) |
| `noc_local_tb -DWEIGHT`（1→4） | PASS (28735/28735) |
| `cluster_conv_tb`，7B：dense + sparse 兩層（C=4、C0=2、P=2、bias） | PASS (950/950) |
| `cluster_conv_tb`，R=2（L=2） | PASS (455/455) |

**Mutation test：**

RTL mutation（改壞 RTL，跑原本的測資）：

| 改壞的地方 | `noc_local_tb -DIACT` | `cluster_conv_tb` 7B | `cluster_conv_tb` R=2 |
|---|---|---|---|
| mask 指錯 PE（`dst_enable` 用鄰居 PE 的 mask bit） | FAIL：PE 11 多收到資料 | FAIL：逾時 | FAIL：逾時 |
| beat 數多 1 | FAIL：資料錯誤 | FAIL：`sim_error` | FAIL：`sim_error` |
| beat 數少 1 | FAIL：`sim_error` | FAIL：`sim_error` | FAIL：逾時 |
| 鏈長 mux 選錯（L=2 接到第 3 列） | — | PASS（預期，7B 的 L=3 不走這條路） | FAIL：逾時 |

測資 mutation（RTL 不變，測資故意做錯；由 `golden/cluster.py` 產生，放在 `build/`）：

| 測資 | 內容 | 結果 |
|---|---|---|
| `cluster_conv_bad_mask_vectors.hex` | iact router 0 第一個封包的 mask 改成另一顆也聽 router 0 的 PE（PE(0,3)），模擬檢查看不到 | FAIL：逾時 |
| `cluster_conv_bad_count_vectors.hex` | iact router 0 第一個 routing beat 的 beat 數多 1 | FAIL：`sim_error` |
| `cluster_conv_r2_bad_chain_vectors.hex` | R=2 的 layer 設 L=3 | FAIL：逾時 |
| `cluster_conv_deadlock_vectors.hex` | 會卡住的送資料順序（U17） | FAIL：逾時 |
| `cluster_conv_row_order_vectors.hex` | 整列由小到大送（模型判定不會卡） | PASS (941/941) |

**效能量測（U16）：** iact NoC 不是瓶頸。每顆 PE 平均等 iact 約 14–18%，大部分是每趟開始的延遲；輸出階段約 21–32%。數字見 `baseline-deviations.md` U16。

**deadlock 檢查（U17）：** `golden/cluster.py` 的 `check_deadlock()`。它和 RTL 對 12 種送資料順序的判斷全部一致。過程中發現 B33 原本的說法（整列送會卡）是錯的，已更正。

## Step 5：mesh

2×1、1×2、8×2 都做完了；controller 和 command 格式在 Step 6。

**決定：** Fig. 8 的對應表（B34）、邊界 ready 接 1 和 dead end 檢查（B35）、跨 cluster 的 psum 鏈只允許 P = 1（B36）、送資料固定依 window 交錯（B37）、psum 不走水平（B38）、Fig. 9 的 weight 傳法（B39）、router 之間先不加 pipeline（U6）。

**golden 的 router 檢查（`golden/mesh.py`）：** Fig. 8 四種模式加上 psum 鏈，在 2×1 和 8×2 上都通過 B11 (a)、dead end 和組合迴圈檢查（10/10）；6 個錯誤設定都被擋下；psum 鏈的水平、斜向、往上 3 種都被擋下。

**2×1 垂直（`8c34d03`）：** `mesh_conv_tb`

| 情況 | 結果 |
|---|---|
| 8b：unicast、一個封包一顆 PE，兩個 cluster 各跑自己的 layer，P = 2，沒有 bias | PASS (668/668)，128 個輸出 word |
| 8d + 跨 cluster psum 鏈（P = 1）：R = 6 跨兩個 cluster | PASS (259/259)，64 |
| 8c：cluster 0 的一個 bank broadcast 給 24 顆 PE | PASS (345/345)，128 |
| 8e：cluster 0 的兩個 bank 各送給兩個 cluster 的一列 PE | PASS (322/322)，128 |
| 四個連著跑 | PASS (1569/1569)，448 |

| Mutation | 結果 |
|---|---|
| router mode 設錯（測資：8c 時 cluster 1 的 router 留在 unicast） | FAIL：逾時 |
| mask 設錯（測資：8e 第 0 列送給第 2 列的 PE） | FAIL：逾時 |
| 邊界 ready 接 0（RTL） | FAIL：逾時 |
| psum 連線切斷（RTL） | FAIL：逾時 |
| iact N / S 接反（RTL） | FAIL：`sim_error` |

**1×2 水平：** `mesh_conv_tb -DROWS=1 -DCOLS=2`，同一份 `mesh_top`

| 情況 | 結果 |
|---|---|
| 8c（H）：iact H multicast，cluster 0 一個 bank 送給 24 顆 PE | PASS (328/328)，128 |
| 8e（H）：cluster 0 兩個 bank 經 H 各送給兩個 cluster 的一列 PE | PASS (325/325)，128 |
| DW（Fig. 9b）：weight H multicast，iact 各自 unicast | PASS (149/149)，32 |
| FC（Fig. 9c）：weight unicast（一個封包一顆 PE），iact H multicast（3 個 plane） | PASS (341/341)，32 |
| 四個連著跑 | PASS (1124/1124)，320 |

| Mutation | 8c (H) | 8e (H) | DW | FC |
|---|---|---|---|---|
| weight mode 設錯（測資：DW 時 cluster 1 的 weight router 留在 unicast） | — | — | FAIL：逾時（等 weight） | — |
| iact H 接到別的 plane（RTL） | FAIL：逾時 | FAIL：`sim_error` | PASS（DW 的 iact 不走 H） | FAIL：`sim_error` |
| weight H 接到別的 plane（RTL） | PASS（不走 weight H） | PASS | FAIL：輸出錯 | PASS（weight 是 unicast） |
| iact H 的 ready 不看鄰居、接 1（RTL） | PASS | FAIL：`sim_error` | PASS | PASS |

最後一列只有 8e 抓到。資料能被吃掉的前提是「鄰居沒 ready、自己這邊有 ready」，8c 的兩個 cluster 收資料的節奏一樣，所以碰不到這種情況。

**8×2（Table II 的規模，只做模擬）：** `mesh_conv_tb -DROWS=8 -DCOLS=2`，同一份 `mesh_top`

| 情況 | 結果 | 模擬時間 |
|---|---|---|
| 9c FC：iact broadcast 到 192 顆 PE（mask 全開），weight unicast | PASS (345/345)，256 個輸出 word，344 拍 | 16.5 s |
| 9a CONV：iact interleaved（經 H 到兩個 column），weight grouped | PASS (282/282)，1024，281 拍 | 23.5 s |
| psum 鏈跨 4 個 cluster：R = S = 11、U = 4、P = 1，4 條鏈 | PASS (493/493)，384，492 拍 | 31.9 s |
| 9b DW：weight 每列 H multicast，iact unicast | PASS (165/165)，256，164 拍 | 9.8 s |

**模擬時間（實測，取代之前約 17 ms/拍的推估）：**
- 8×2 編譯 8.2 s，啟動約 5.5 s；每拍實際約 48–65 ms，比推估慢約 3–4 倍。
- 4 個 case 分開跑總共約 82 s。
- 4 個 case 放在同一個檔案連著跑（回歸裡的跑法，有開統計）是 140 s；含 8×2 在內，整個回歸約 8 分鐘（482 s）。
- 加 `+no_stats`：9c 16.6 s、9a 22.6 s、鏈 31.6 s、9b 9.4 s，只省 1–4%，所以大部分時間不在統計上。

**STATS（每顆用到的 PE 平均拍數，範圍是每趟讀 iact 到算完）：** 9c 73 拍裡計算 31、輸出 10、等 iact 29；9a 159 拍裡 75 / 45 / 34；鏈 254 拍裡 123 / 78 / 47；9b 86 拍裡 40 / 19 / 22。

| Mutation | 結果 |
|---|---|
| broadcast 時某個 cluster 的 router mode 設錯（測資：9c 時 (5,1) 的 plane 0 留在 unicast） | FAIL：逾時（要加 `+timeout=2000`，預設 20000 拍在 8×2 要跑 6 分鐘左右） |
| psum 鏈中間 cluster 的 mode 設錯（測資：鏈 0 第 2 個 cluster 改成送進自己的 GLB） | FAIL：那個 cluster 多出輸出 |
| iact H 的 ready 不看鄰居、接 1（RTL） | 9a FAIL（`sim_error`）；9c PASS（跟 1×2 一樣，同步收資料時碰不到） |

## Step 6：controller 和 command

範圍（Step 6 決定 1）：top-level controller + command 格式，off-chip 資料流仍由 TB 送。欄位表和共用規則：[step6-command-fields.md](step6-command-fields.md)。決定記在 B42–B46。

- **command（B42）：** 整層 59b + 每個 cluster 37b，scan chain 載入；1 個 cluster 96b、2×1 / 1×2 133b、8×2 651b。controller 閒置時就能載入（兩層之間不用 reset），shift + update 兩組暫存器，start 時才生效。
- **controller（`rtl/top/controller.v`）：** 固定順序的 FSM，所有 cluster 同步。每個 tile 先做 bias run；每趟依序 weight（向 off-chip 要一趟）→ iact 寫入 → 計算；最後一趟等每個輸出 bank 送完 W 個 word。
- **鏈上角色（B43）：** 硬體由角色推出 psum mode、bias run、讀 psum、輸出 word 數。
- **iact 長度（B44）：** 資料流每趟每個 bank 前面一拍長度，iact bank 記下來給讀取用。
- **weight 什麼時候送（B45，選 B-ii）：** controller 每趟拉起 `weight_req`，DMA 每次只送一趟；GLB 的 weight 線只在 `weight_req` 期間打開。PE 只多一個狀態位元（`wght_done`），cluster 內 AND。
- **tile（B46）：** 依 M 切，每個 tile 重送 iact。

**驗收：** `top_conv_tb`，TB 只當 off-chip（預設 in 75%、out 60% 隨機）：iact / bias 一路送，weight 是 DMA 模型（每次 `weight_req` 上升送一趟），controller 決定何時動。

| mesh | scenario | 結果 |
|---|---|---|
| 1×1 | Step 4 的 dense、sparse、R=2（P = 2），T = 2 sparse P = 2（M = 16），T = 3 dense R = 2 P = 2（M = 24） | PASS，5 層、512 個輸出 word；off-chip 全速也 PASS |
| 2×1 | 8b（P = 2）、8d + 跨 cluster 鏈、8c、8e | PASS |
| 1×2 | 8c (H)、8e (H)、DW、FC | PASS |
| 8×2 | 9c 346 拍、9a 291 拍、R=11 鏈 480 拍、9b 157 拍（TB 當 controller 的版本：344 / 281 / 492 / 164） | PASS，各 22 / 39 / 47 / 28 s |

輸出跟 golden 逐 word 比對，golden 和 TB 當 controller 的舊版用的是同一份期望值，所以兩版結果 bit-exact 一致。T ≥ 2 的兩層，每個 tile 的 bias 不同，golden 先確認各 tile 合起來等於整層 conv2d。

| Mutation | 結果 |
|---|---|
| 層與層之間不 reset、閒置時重新 scan（1×1 四層：dense → T=2 → R=2 → T=3；2×1 四層） | PASS（off-chip 全速也 PASS） |
| controller 在跑時拉起 `scan_en` | FAIL：`sim_cmd_error` |
| 沒 scan 就 start（command 是 X） | FAIL：`sim_cmd_error` |
| DMA 第一次要求就送兩趟（`+bad_dma_overrun`） | FAIL：PE 在用到上一個封包前又收到一個（`sim_w_overwrite`） |
| T 少 1（T = 2 的層寫成 1） | FAIL：done 時第二個 tile 的輸出沒出來 |
| 角色設錯（8d 鏈的終點設成中間） | FAIL：done 時終點 cluster 沒有輸出 |
| iact 長度 beat 少 1（T = 2 層第一趟 bank 0） | FAIL：`sim_len_error`（寫入 run 停在 frame 中間），不是逾時 |
| 8×2 broadcast 時 (5,1) 的 plane 0 留在 unicast | FAIL |
| 8×2 R=11 鏈的中間 cluster 設成終點 | FAIL |

**B45 的兩種做法實測（同一份測資；off-chip 全速 `+in_pct=100 +out_pct=100`，隨機速度下兩版的亂數序列不同，不拿來比）：**

| case | A：PE 擋 header | B-ii：每趟向 DMA 要 | 差 |
|---|---|---|---|
| 1×1 dense（P = 2） | 450 | 460 | +10 |
| 1×1 sparse（P = 2） | 377 | 387 | +10 |
| 1×1 R=2（P = 2） | 387 | 397 | +10 |
| 1×1 T = 2（P = 2） | 760 | 780 | +20 |
| 1×1 T = 3（P = 2） | 1,323 | 1,353 | +30 |
| 8×2 9c | 272 | 277 | +5 |
| 8×2 9a | 228 | 233 | +5 |
| 8×2 R=11 鏈 | 388 | 393 | +5 |
| 8×2 9b | 128 | 133 | +5 |

B-ii 每趟固定多 5 拍：下一趟的 weight 要等 `weight_req` 上升才開始送，A 可以先把幾拍送進 PE 的 FIFO 和 local NoC。整體多 1.3–3.9%（1×1 五層合計 +2.4%）。預設隨機速度下：1×1 五層 3,734 → 3,853 拍、8×2 344 / 283 / 470 / 161 → 352 / 283 / 477 / 165。

golden 另外擋下 11 種錯誤的 command：角色 7 種、M 不能被 T 整除、m0 > 32、W > 384、一顆 PE 一趟收到兩個 weight 封包。

**新增的 FF（數 RTL 暫存器，沒合成）：** command 移位暫存器 651 + command 暫存器 651（8×2）；FSM + tile / 趟數計數器 16；每個 psum bank 的輸出計數 9b × 64 = 576；每個 iact bank 的長度暫存器 10b × 48 = 480、等長度 1b × 48；每顆 PE 1 個（`w_new`）× 192 = 192。

**pe_load_tb 的 IACT 預設模式：** 這次修改之前的 commit（HEAD）跑同一個 TB 也一樣跑不完（第一個 case 就 `TIMEOUT, loaded never rose`，之後每個 case 都等到逾時），所以不是這次改出來的。原因：iact port 在 `ec3b85d` 改成 ring 之後，golden 只寫 weight 的測資（`pe_load.py` 的 `write_rtl_vectors` 只有 weight），iact 改由 `pe_load_ring_tb` 測；IACT 模式讀到的是 10/14 留下的舊格式檔案。處理：沒加 `-DWEIGHT` 時 TB 直接報 FAIL 並說明，regression 檢查它會拒絕（`pe_load_tb_no_WEIGHT`）。

---

## 還沒解決的項目

| # | 問題 | 何時決定 |
|---|---|---|
| U12 | bias 的位寬和格式 | 等 workload |
| U18 | 8e 在 8×2 上是否需要只送給一部分 cluster | 有 workload 需要時 |
| U19 | 不同 cluster 要不同 mask；目前各 GLB 各存一份、各自 unicast（有重複的代價） | Step 8 跑 AlexNet CONV1 前 |

已經決定、從這張表移走的：U5 → B35、U15 → B36、U17 → B37、U20 → B42；U6 目前不加 pipeline、U16 已量測，兩者都見 `baseline-deviations.md` 的現行寫法。

## 還沒驗證的項目

- **SPad 上限檢查不影響硬體：** 這些檢查包在 `ifndef SYNTHESIS` 裡，還沒用合成確認。下次合成 `pe_top` 時，確認 LUT 和 FF 仍是 2,237 和 1,169。
- **cluster 還沒合成。** 加了 bias 路徑、計數器、`noc_local` 之後都沒有重新合成。
- **全規模的 BRAM 用量（88/140）是推估，** 不是實際合成結果。

## 單顆 PE 板上驗證（這個 session 之前）

| Commit | 內容 |
|---|---|
| `d1db0e8` | PYNQ-Z2 上的單顆 PE 自我測試：把 `pe_top_conv1d` 的測資放進 ROM，在晶片上重跑並比對每個 `psum_out`。模擬 3619/3619；板上 50 MHz，有沒有加 gap 都 PASS，故意注入錯誤會 FAIL。WNS +8.430 ns、WHS +0.079 ns |
| `3a492d4` | 加 ILA。板上 50 MHz：不加 gap 25033 拍、加 gap 29307 拍、3619 個檢查，都跟模擬相同。加 ILA 後 WNS +7.309 ns、WHS +0.022 ns |
