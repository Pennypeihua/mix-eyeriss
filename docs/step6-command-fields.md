# Step 6：command 欄位怎麼共用（已決定，2026-11-15；實作見 B42–B46）

依據：Step 6 決定 2b（分層共用）。共用規則照下面的表來定：只要在任何 scenario 裡會不一樣，就不能共用。
表是用程式掃出來的，不是手算：掃了 Step 4、Step 5 全部 15 個 scenario 的 golden 設定（cluster 3 個、2×1 4 個、1×2 4 個、8×2 4 個）。

論文的參考值：Eyeriss v1 用 1794 bit 的 scan chain（JSSC 2017 §II-B），Eyeriss v2 每層一個 2134 bit 的 command（§II）。兩者都沒有公開內容。

**注意：15 個 scenario 都是 T = 1。** 下表的「固定」只代表這些 scenario 用不到別的值，不能證明 T ≥ 2 時也能固定。T ≥ 2 見第 0 節：選了 (a)，command 只多 T，agen 和 bypass 仍然固定。

## 0. tile 的語意

**決定（2026-11-15）：選 (a)**，依 M 切，每個 tile 重送 iact，command 只加 T（沿 M 切的 tile 數，8b 暫定）。理由：Step 6 要驗的是 controller 能跑完 T ≥ 2 個 tile（每個 tile 重寫 bias、最後一趟送 off-chip），(a) 就夠了；(a′)、(a″) 能省多少 off-chip 傳輸，要等 Step 8 量過 (a) 的傳輸量再決定。

限制：
- 只支援依 M 切。output row 比能用的 PE column 多的層，目前跑不了；需不需要 (b) 等 Step 8 的 workload 決定。之後如果加 (b)，用新的欄位，不改 T 的意思。
- iact 每個 tile 重送，跟論文 Table VI 比 DRAM 存取量時會比較多，Step 8 評估時要註明。
- 最後一個 tile 不滿：golden 檢查 M 必須被 T 整除、m0 = M/T ≤ 32，否則報錯；command 不加欄位。

以下是當時列的選項，留作紀錄。

### 0.1 現在 GLB / PE 裡各放什麼

- **iact bank**：每趟寫一次、讀一次。寫入 run 全部寫完才開始讀取 run，base 都是 0，所以 bank 裡只有「這一趟」的 iact。
- **psum bank**：一個 tile 的 psum。每個 tile 先寫 bias（B25），結束後由最後一趟送到 off-chip（B27）。
- **weight**：GLB 不存，3 條純接線（Table II），每趟從 off-chip 直接送進 PE SPad。`pe_load` 在收到下一個 weight header 之前會保留 weight（`loaded` 只在新 header 或 clear 時才清掉）；不過「跨 tile 不重送 weight」這件事還沒測過。
- **一個 cluster 的輸出**：4 個 column，各自產生一列 output row（PE(i, j) 拿 ifmap 第 i + U·j 列）。每個 column 的 psum bank 放 ⌈M/2⌉ × F 個 entry（F = output width；一個 entry 40b 放 2 個 psum）。

### 0.2 可以沿哪個維度切

| | (a) 依 M 切（output channel） | (b) 依 output row 切（下面叫 E） | (c) 兩種都支援 |
|---|---|---|---|
| 什麼情況需要 | ⌈M/2⌉·F > 384（B23），或 M > 32（PE 的 M0 上限，Fig. 17 psum SPad 32 個） | output row 比可用的 column 多（每個 cluster 4 列；鏈的話更少） | 兩種都超過 |
| tile 之間會變的 | weight、bias 值 | iact（不同的 ifmap 列） | 兩者 |
| tile 之間不變的 | **iact** | **weight**、bias 值 | 看迴圈順序：內圈那個維度不變的資料可以留著 |
| 不重載能省什麼 | iact 留在 GLB，每個 tile 只讀不寫 | P = 1 時 weight 留在 PE SPad，只送一次 | — |
| 留得住的條件 | 這層全部 P 趟的 iact 都放得進一個 bank（Σ 長度 ≤ 512 entry）。P = 1 只要一趟放得下 | 只有 P = 1。P ≥ 2 時每趟換一組 C，weight 本來就每趟重送 | — |

不同 output **width**（F）切成好幾段的方式我不建議放進這次：PE 的 window 本來就沿著 width 滑動，width 只受 psum bank 容量限制，而依 M 切就能解決這個限制。

### 0.3 每個選項 command 要多哪些欄位

agen 的 base / stride / repeat、bias 寫入，在各選項下需要的欄位：

| 選項 | iact agen | psum agen | bias | weight | 新增欄位 |
|---|---|---|---|---|---|
| (a) 依 M 切，iact 每個 tile 重送 | 不變：base 0，長度由資料流帶 | 不變：base 0、長度 W | 每個 tile 從 off-chip 寫新的 bias（off-chip 送哪一段 bias 是 TB 的事，GLB 只看 W） | 每個 tile 重送 | 只有 T |
| (a') 依 M 切，iact 留在 GLB，**只限 P = 1** | tile 0 寫，之後每個 tile 只讀：base 0，長度用寫入時記下的 | 同上 | 同上 | 同上 | T + 1b「iact 留著」（或由「依 M 切且 P = 1」推出來） |
| (a'') 依 M 切，iact 留在 GLB，P ≥ 2 也留 | 每趟寫到不同位址：第 q 趟讀取的 base = 前面各趟長度的和。要嘛 command 帶每趟 base（P × 9b × 3 bank），要嘛硬體記住每趟的起點（同樣多的 FF） | 同上 | 同上 | 同上 | T + 每個 cluster 3 × P × 9b（8×2、P = 15 時 6,480b） |
| (b) 依 E 切 | 不變：base 0，長度由資料流帶 | 不變 | bias 值每個 tile 一樣，仍照 B25 每個 tile 從 off-chip 重寫 | P = 1 時可以只送一次 | T + 1b「weight 留著」（或由「依 E 切且 P = 1」推出來） |
| (c) 兩種 | 看迴圈順序 | 不變 | 不變 | 看迴圈順序 | T_M + T_F 兩個計數 + 1b 迴圈順序 + 上面的保留 bit |

所有選項都還要決定的事：
- **最後一個 tile 不滿怎麼辦**（M 不是 tile 大小的倍數，或 output row 不是 column 數的倍數）：
  - (1) golden 檢查必須整除，command 不用多欄位；
  - (2) command 多帶一組「最後一個 tile」的值。依 M 切要帶 m0（6b，每顆 PE 的 PE cfg 一部分）和 W（9b）；依 E 切要帶這個 tile 用到幾個 column，listen / 鏈長 / 輸出 entry 數也會跟著變。
- **輸出 entry 數**：每個 tile 都是 W（非鏈終點是 0），總數 T × W，不用多欄位。
- **controller 等待條件**：B27 規定下一個 tile 要等最後一趟送完才開始，(a)(b)(c) 都一樣。

### 0.4 command 無法設定 iact bypass

B19 的硬體有 iact bypass（§II：iact 可以不經 GLB，直接從 off-chip 送到 router），但這份 command 沒有這個欄位，controller 固定設 0，所以 iact 一定先存進 GLB。要用 bypass 的話，每個 cluster 要多 1b（3 個 bank 一起）或 3b（每個 bank 一個）。另外，bypass 時 iact 不進 bank，所以也不會有「寫入時記下的長度」可以用（見第 2 節第 1 點）。

## 1. 每個欄位在哪裡會不一樣（T = 1 的 15 個 scenario）

| 欄位 | RTL 裡的份數 | PE 之間不同？ | cluster 之間不同？ | cluster 內不同？（bank / plane / column） | pass 之間不同？ |
|---|---|---|---|---|---|
| iact_sparse、wght_sparse、c0u、c0s、n_segment、m0、mode、iact_signed（PE cfg，共 25b；2026-12-02 拿掉 i_dcw 和 w_dcw：dense iact 每段 entry 數直接用 c0u，dense weight 每個 column 的 entry 數由 m0 算出 ceil(m0/2)） | 每顆 PE | 否 | 否 | — | 否 |
| listen（2b） | 每顆 PE | **是** | 是（只有 8×2 的 R=11 鏈） | — | 否 |
| chain 鏈長（2b） | 每個 PE column | — | 是（只有 R=11 鏈：3/3/3/2） | 否（4 個 column 都一樣） | 否 |
| iact router mode（2b） | 每個 router | — | 否 | **是**（8c、8e、9c 的 3 個 plane 不同） | 否 |
| weight router mode（1b） | 每個 router | — | 否 | 否 | 否 |
| psum router mode（2b） | 每個 router | — | 是（跨 cluster 的鏈） | 否（4 個都一樣） | 否 |
| 趟數 P | 每個 psum bank | — | 否 | 否 | — |
| psum 區段長度 W（agen len，單位 psum bank entry，= ⌈m0/2⌉ × F） | 每個 psum bank | — | 否 | 否 | 否 |
| bias_en（bias 或 0） | 每個 psum bank | — | 是（只在跨 cluster 的鏈：非起點的 cluster 不寫 bias） | 否 | 否 |
| 要不要做 bias run、要不要讀 psum | 每個 cluster（TB） | — | 是（跨 cluster 的鏈） | 否 | 否 |
| 要不要寫回 psum | 每個 cluster（TB） | — | 否 | 否 | 由 P 決定（最後一趟不寫） |
| 每個 psum bank 的輸出 entry 數 | 每個 psum bank | — | 是（只有鏈的終點有輸出） | 否 | — |
| iact 資料流長度（iact agen len） | 每個 iact bank | — | **是** | **是** | **是**（sparse 時每趟不同） |
| agen 的 base / stride / repeat | 每個 bank | — | 否 | 否 | 否：所有 scenario 都是 0 / 0 / 1（T = 1，見第 0 節） |
| iact / psum bypass | 每個 bank | — | 否 | 否 | 否：都是 0（psum 改用趟數計數器；iact 見 0.4） |

其他觀察：
- P 只出現 1 和 2。
- iact 資料流最長 72 拍，agen 的 LEN_W 是 10b。

## 2. 共用規則（第 2 項審查後，2026-11-15）

**整層一份（52b；2026-12-14 P 從 4b 改 9b（B53）前是 47b；2026-12-02 前是 59b，含 5b 的 i_dcw 和 7b 的 w_dcw）：**
- PE cfg 25b
- P：9b，暫定（2026-12-14 由 4b 加寬，B53：FC7 / FC8 要 ⌈4096 / 15⌉ = 274 趟）
- T（沿 M 切的 tile 數）：8b，暫定
- W（psum 區段長度，psum bank entry 數）：9b，暫定
- bias_en：1b

**每個 cluster 一份（37b）：**
- listen：12 × 2b。這是唯一每顆 PE 都不一樣的欄位，依 Step 6 的指示就讓它每顆 PE 各存一份，不另外設計例外格式。
- iact router mode：每個 plane 一份，3 × 2b
- weight router mode：3 × 1b
- 鏈長：2b
- 鏈上角色：2b

router mode 維持每個 cluster 一份（使用者決定）：表上所有 scenario 都是整層一樣，但代價小（16 個 cluster 共 144b），Step 8 換 workload 時可能需要不同 cluster 用不同 mode。

**鏈上角色（2b，使用者同意，編碼暫定）：** 每個 cluster 會不一樣的欄位（psum mode、要不要寫 bias、要不要讀 psum、有沒有輸出）都只跟這個 cluster 在 psum 鏈上的位置有關，所以合成一個欄位，由硬體展開：

| 角色 | 角色編碼 | psum mode {out_sel, in_sel} | bias run | 讀 psum | 輸出 entry 數 |
|---|---|---|---|---|---|
| 獨立（鏈只在 cluster 內） | 0 | 00 | 有（bias_en 決定 bias 或 0） | 有 | W |
| 起點 | 1 | 10 | 有 | 有 | 0 |
| 中間 | 2 | 11 | 沒有 | 沒有 | 0 |
| 終點 | 3 | 01 | 沒有 | 沒有 | W |

**iact 資料流長度（第 1 點，使用者選 (ii)）：** 不放進 command，由 off-chip 資料流自己帶，跟 B29 routing beat 的做法一樣：每段資料前面加一拍長度 {高位補 0, len[9:0]}（格式暫定，golden 檢查 len ≤ 512），GLB 的寫入 run 從這一拍得知長度。

讀取 run 能不能直接用寫入時記下的長度？**可以，在現在的流程下。** 理由（`glb_bank.v`、`cluster_conv_tb.v` `run_layer`）：
- 每趟先寫完整段 iact，才開始讀；
- 讀寫的 base 都是 0；
- bank 裡只有這一趟的資料。

所以讀取 run 的長度 = 上一個寫入 run 記下的長度，每個 bank 只要一個 LEN_W（10b）暫存器，不用 command。

有兩種情況例外：
- 第 0 節的 (a'')：iact 跨 tile 留在 GLB、且 P ≥ 2。這時 bank 裡同時有好幾趟的資料，一個暫存器不夠。
- iact bypass（0.4）：資料不進 bank，也就不會有記下的長度。

**不放進 command，由硬體推出來：**
- 要不要寫回：最後一趟以外都寫回。
- 輸出 entry 數：由角色和 W 推出來。
- agen 的 base / stride / repeat、iact bypass：固定 0 / 0 / 1、0（選 (a) 之後 T ≥ 2 也一樣）。

**golden 的檢查（`golden/command.py`，已實作）：**
- 角色不是「獨立」時，P 必須 = 1（B36）。
- 同一個 column 由北往南必須是 起點 → 中間 … → 終點：不能中斷，不能有兩個起點，也不能沒有終點。
- W ≤ 384（B23）。
- M 能被 T 整除，每個 tile 的 m0 ≤ 32。

## 3. 位元數和 FF 數

scan chain 每個 bit 是一個 FF，所以 command 的 bit 數就是 FF 數。共用的欄位用連線扇出到各 PE / cluster，不另外多花 FF。

另外還有兩筆 FF 不在 command 裡：
- controller 本身的 FSM 和計數器，估計一、兩百個，這是推估，還沒合成。
- 每個 iact bank 一個 10b 長度暫存器：每個 cluster 30 個，8×2 共 480 個。

| | 1 個 cluster | 8×2（16 個 cluster） |
|---|---|---|
| 攤平版：每個 RTL cfg port 一份（每個 cluster 880b）+ 每個 bank 的輸出 entry 數 + T、P | 880 + 36 + 12 = **928** | 16 × 916 + 12 = **14,668** |
| 共用版 | 52 + 37 = **89**（B53 前 47 + 37 = 84） | 52 + 16 × 37 = **644**（B53 前 639） |

因為 iact 長度改由資料流帶，兩種版本的 bit 數都跟 P 無關。

選了 (a)，T 已經在整層的 52b 裡，不用再加欄位。2×1 / 1×2 是 126b（B53 前 121b）。

## 4. 已決定（2026-11-15）

1. iact 資料流長度：選 (ii)，由資料流自己帶。
2. iact / weight router mode：每個 cluster 一份。
3. 鏈上角色：照第 2 節的表，golden 加兩條檢查。
4. T 8b、P 9b（2026-12-14 由 4b 加寬，B53）、W 9b 都是暫定（跟 B24 一樣）；golden 檢查 W ≤ 384。
5. tile：選 (a)，依 M 切、每個 tile 重送 iact（第 0 節）。
