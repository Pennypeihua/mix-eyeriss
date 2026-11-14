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
| 4 | U4（psum 鏈起點的初始值）、U11（bias） | **進行中**：golden 加了 bias，還沒寫 RTL | 未 commit |

最後一次全部回歸：33 次 TB 執行全部 PASS，`test_golden` 21/21 OK。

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

## Step 4（進行中）

- **U4：** column 最下面那顆 PE 第一趟的 psum 初始值。提了三個選項：A GLB 先清 0、B 讀取時注入 0、C PE 加 flag。
- **B25（原 U11）：** bias 當作 psum 初始值，只在 psum 鏈起點的 cluster、每個 output tile 的第一趟送入；沒有 bias 的層送 0。
- **golden：** `conv.py` 加了 `bias=`。bias 本身或 bias 加累加超出 20b 時印 warning，並記下 layer 和位置。
- **bias 從哪裡來：** 比較了 A（off-chip 寫進 psum bank）、B1（第一趟改讀 off-chip）、B2（chip 上放 bias buffer）。**使用者選 A**（2026-11-14），B19 跟著修改：psum bank 新增 off-chip → bank 的寫入路徑，只用來寫 bias。
- **U13 → B27：** 趟數計數器，跟 B22 共用。每個 tile P 個寫入 run：bias（或 0）+ P−1 個 router 寫回。
- **U14 → B25、U4 → B26：** 沒有 bias 的層由 bank 自己寫 0，第一趟初始值 = GLB 先寫 0。
- **已實作並測試：** `glb_bank` / `glb_cluster` 的 bias 寫入路徑和計數器，`glb_tb` 測 P = 1–5、多個 tile。

---

## 還沒解決的項目

| # | 問題 | 何時決定 |
|---|---|---|
| U15 | psum 鏈跨多個 cluster 時，bias 寫入端和每趟寫回端在不同 cluster | Step 5 |
| U5 | mesh 邊界 router 沒接東西的 dst 怎麼處理：ready 接 1，或 route table 不開 | mesh 整合時 |
| U6 | router 之間要不要加 pipeline 暫存器 | Step 5 合成看 timing |
| U12 | bias 的位寬和格式 | 等 workload |

## 還沒驗證的項目

- **SPad 上限檢查不影響硬體：** 這些檢查包在 `ifndef SYNTHESIS` 裡，還沒用合成確認。下次合成 `pe_top` 時，確認 LUT 和 FF 仍是 2,237 和 1,169。
- **router 還沒接成 mesh，GLB 還沒接 router。** 目前只有單顆模組的測試。
- **全規模的 BRAM 用量（88/140）是推估，** 不是實際合成結果。

## 還沒 commit 的修改

`golden/conv.py`（bias）、`golden/test_golden.py`、`docs/baseline-deviations.md`（B25、U12）。
