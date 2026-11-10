# 單顆 PE 進度對照：Eyeriss v2 §IV vs. 目前的 RTL

> Meeting 2026-10-15 · 邱瀝毅專題

對照依據：Eyeriss v2（JETCAS 2019）§II–IV、Fig. 15–17、Table II–IV 原文，以及「eyeriss v2 PE 內部設計摘要」。所有判斷都附上對應的 RTL 檔案或 testbench；paper 沒寫的部分另外列表，並標出是參考 OpenEye 還是自己設計。

## 結論：INT8 baseline 的 sparse PE 功能已完成，MAC 還是替身

### 已完成並驗證

- 5 個 SPad（Fig. 17 尺寸）、CSC 解碼、iact → weight 讀取順序
- 7 級 pipeline，一級一拍（實測 iact 請求到 psum 寫回 = 7 拍）：零值跳過、SIMD-2、psum 讀-加-寫與 forwarding
- Window 滑動照 paper 每次只換一段（iact SPad 當環狀 buffer）
- PE 對外介面：iact in / weight in（24b）、psum in / out（40b = 2×20b）
- 整個 PE 跑 1D conv（滑動 window）：124 列、436 個 window，3619 筆 psum 輸出全部等於 `conv1d` + psum_in
- 15 個 testbench 回歸全 PASS，每個都用故意改錯的版本確認抓得到錯

### 還沒做 / 只做了替身

- **MAC**：`mac_top` 介面已凍結，裡面是 INT8 行為級乘法，等 `mult_16x16_dnc` 的 signed 版本再換
- **多精度**：INT4 / INT2 / FP16 的 packing 與 CSC 格式（Q5、Q6）
- **合成**：沒跑過 Vivado（板子未定），面積和時序都還不知道
- PE 外的事：20b psum 轉回 8b activation（§II）不在 PE 內

## 1. Paper 寫的東西，我們有沒有照做

依摘要的章節順序逐項列出。「出處」指 paper 原文的位置。

- **照做**：行為跟 paper 一致
- **部分**：功能有，但細節不同

| Paper 的內容 | 狀態 | 我們怎麼做 | 證據 |
|---|---|---|---|
| **IV-A　Sparse PE 與 RS dataflow（Fig. 15）** | | | |
| PE 存 M0 ×（C0·S）的 weight 矩陣；一個 window 是 C0·S 個 iact，全部累加到同一組 M0 個 psum<br>*§IV-A, Fig. 15* | 照做 | weight 每一行 = window 的一個位置；一個 window 算出一個輸出位置的 M0 個 psum | golden/pe_control.py<br>pe_top_conv1d_tb 124 列 |
| 做完一個 window 後往前滑 C0·U 個 iact，weight 不變；滑動時把最前面那一段換成新的<br>*§IV-A* | 照做 | 每個 window 只送 1 段新的 iact；算完就丟掉最舊的一段。iact SPad 當環狀 buffer（做法見第 2 節） | pe_load_ring_tb 1338 events<br>pe_top_conv1d_tb 436 windows |
| iact 切成互不重疊、每段 C0·U 個的 segment，各自 CSC 編碼；weight 每行 M0 個為一個 segment<br>*§IV-A* | 照做 | iact 每段一個 CSC column、weight 每行一個 CSC column | golden/pe_control.py row_segments |
| **IV-A　CSC 壓縮（Fig. 16）** | | | |
| data / count / address 三個 vector；count = 跟前一個非零之間有幾個 0<br>*§IV-A, Fig. 16* | 照做 | iact 和 weight 都用 run-length count（OpenEye 的 iact 改用絕對位置，我們沒有跟） | csc_encode.py：Fig. 16 三個 vector 逐字比對 PASS |
| address 是每行的**起始**位置；連續兩個 address 相同 = 空行<br>*Fig. 16* | 照做 | 同 Fig. 16 的 n+1 格式；SPad 裡只存起點，最後一行用 fill 當終點（見第 2 節） | csc_encode.py、csc_decode_tb |
| 4b count + 8b data = 12b pair，放進一個 data SPad word<br>*§IV-A* | 照做 | `{count[3:0], data[7:0]}` | defines.vh PAIR_W=12 |
| 先讀 address，再讀 data-count pair；先讀 iact，再讀 weight<br>*§IV-A* | 照做 | 同步讀 1 拍的 SPad，順序：iact addr → iact data → weight addr → weight data | 實測時序（下方） |
| **IV-A　PE 架構（Fig. 17）** | | | |
| 5 個 SPad：iact addr 9×4b、iact data 16×12b、weight addr 16×7b、weight data 96×24b、psum 32×20b<br>*Fig. 17, Table IV* | 照做 | 尺寸完全相同。兩個 addr SPad 多加了一個讀 port（2R1W），讓一拍讀到一行的起點和終點 | spad_*.v，5 個 tb PASS |
| weight data SPad 是 SRAM，其他是暫存器<br>*Fig. 17* | 部分 | RTL 都寫成通用的 reg array；FPGA 上會推成 LUTRAM/BRAM/FF 要等合成才知道 | spad_1r1w.v |
| 7 級 pipeline：iact 2 級、weight 3 級、MAC + psum 2 級<br>*§IV-A* | 照做 | 一級一拍，實測 7 拍。weight 第 3 級做 psum 位址（count 累加，§IV-A）後進暫存器；這個切法是我們的解讀 | 見下方時序圖 |
| **IV-A　零值的三種情況** | | | |
| iact = 0：CSC 讓它根本不會被讀出來<br>*§IV-A* | 照做 | sparse 模式下不存在 SPad 裡；dense 模式的 0 和 count 溢位的佔位 entry 也不去讀 weight | pe_control.v need_w |
| iact ≠ 0、有非零 weight：送進 MAC<br>*§IV-A* | 照做 | iact 值當 sideband 跟著 weight 請求走到 MAC | pe_control_tb 5745 beats |
| iact ≠ 0、那一行 weight 全 0：iact 不往後送；後面幾級可能還在算前一個 iact，所以不一定有 bubble<br>*§IV-A* | 部分 | 不送進 MAC ✓。但空行在 weight decoder 會多花 1 拍；前一個 iact 還在出 weight 時可以被藏住，連續空行就藏不住 | csc_decode.v |
| **IV-A　容量與 dense 模式** | | | |
| weight SPad 最多 192 個 pair；靠 compile time 已知的 sparsity，保證壓縮後放得下<br>*§IV-A, Table III* | 照做 | 放不下的情況由 mapper 負責，golden 會直接拒絕（例如 weight round trip 有 571 個 case 因放不下被排除） | csc_encode.py weight_spad_image |
| Dense 時直接收未壓縮資料；addr SPad 不用並 clock-gate；count 固定 0<br>*§IV-A 末段* | 部分 | dense 模式不讀 addr SPad、count 固定 0、iact 一拍送 3 個 8b ✓。沒有做 clock gating（FPGA 上通常不做） | csc_decode.v sparse_en、pe_load.v |
| **IV-B　SIMD** | | | |
| SIMD = 2：同一個 iact、兩個 weight、兩個 MAC；也因此少讀一次 iact<br>*§IV-B* | 照做 | `a = {iact, iact}`、`b = {w1, w0}`，一拍兩個 MAC | mac_top.v、pe_psum.v |
| weight data SPad 一個 word = 24b = 兩個 12b pair<br>*§IV-B* | 照做 | lane 0 在低 12b；weight address 以 24b word 為單位 | csc_encode.py |
| psum SPad 2 讀 2 寫<br>*§IV-B* | 照做 | 2R2W；兩個寫 port 不會同一拍寫同一個位址 | spad_psum.v 9018 reads PASS |
| 一行的非零 weight 是奇數時，最後一個 word 的後半補全零 pair；遇到它就關掉第二個 MAC 和對應的 psum port<br>*§IV-B* | 部分 | 補零 ✓；全零 pair 標為 gated，不讀不寫 psum ✓。乘法器那一路沒有 clock-gate，乘出來的值不會被用 | pe_psum.v rd_c / s7_live |
| **其他章節（摘要沒提，但會影響 PE）** | | | |
| 8b iact / weight；iact 可設 signed 或 unsigned；psum 20b 累加<br>*§II* | 照做 | iact signed/unsigned 由設定切換；weight 先當 signed（Q2-b 未定）；20b 二補數 wrap | mac_top_tb 每 lane 窮舉 137589 PASS |
| 20b psum 累加完成後轉回 8b activation<br>*§II* | 部分 | 不在 PE 內，之後放在 cluster / GLB 那一層 | — |
| iact / weight port 24b：一拍 3 個 8b 未壓縮值或 2 個 12b pair；psum port 40b<br>*§III-C, Table II* | 照做 | pe_load 照這個格式拆 beat；psum 一次送 2 個 | pe_load_tb、pe_psum_tb |
| psum 只在同一個 PE column 內垂直累加<br>*§III-C-3* | 照做 | psum_in 來自下面的 PE（或 GLB），psum_out 往上送 | pe_top_conv1d_tb |
| PE 有 I/O FIFO<br>*Fig. 18b* | 照做 | iact / weight 輸入各 2 格 FIFO（深度 paper 沒寫） | sync_fifo.v |

### 實測的 pipeline 時序（第一個 window 的第一筆）

| 拍 · 級 | 做什麼 |
|---|---|
| 拍 0 · S1 | 讀 iact addr |
| 拍 1 · S2 | 讀 iact data |
| 拍 2 · S3 | 算 window 位置，讀 weight addr |
| 拍 3 · S4 | 讀 weight data |
| 拍 4 · S5 | count 累加出 psum 位址，進暫存器 |
| 拍 5 · S6 | 讀 psum、相乘 |
| 拍 6 · S7 | 相加、寫回 psum |

Paper 只寫 2 + 3 + 2 的分法；weight 的第 3 級做 psum 位址計算，是根據 §IV-A「psum 位址由 count 累加算出」推出來的。

> **摘要本身要注意的地方**
>
> 摘要第 9 頁「與你的 FPGA 專題的關聯」不是 paper 的內容，是 ChatGPT 的建議：「FP16 mode 1 MAC/cycle」和「FP16 用 4b count 會變成 20b pair」都是推論。前者跟我們實作時遇到的問題一樣（16b 容器只放得下 1 個 FP16），值得拿來問教授。其餘頁面跟 paper 原文一致。

## 2. Paper 沒寫的細節，以及我們怎麼處理

- **OpenEye**：參考 OpenEye 的做法（只參考架構，RTL 自己寫）
- **Eyeriss v1**：沿用第一代 paper 的規則
- **自己設計**：paper 和 OpenEye 都沒有，或刻意不跟

| Paper 沒寫的細節 | 依據 | 我們的做法 | 為什麼 |
|---|---|---|---|
| **CSC 格式** | | | |
| 連續 0 超過 15 個（4b count 上限）怎麼辦 | Eyeriss v1 | 插一筆 `data=0, count=15` 的佔位 entry，一筆吃掉 16 個 0 | v1 RLC（JSSC 2017 §IV-B）就是這樣；v2 說 count 比照 RLC。M0 = 32 時真的會發生。OpenEye 沒有處理 |
| 12b pair 的位元排法 | OpenEye | `{count, data}`，count 在高位 | 跟 OpenEye 一樣，沒有理由不同 |
| 24b weight word 裡兩個 pair 的順序 | OpenEye | 前一筆放低 12b（lane 0） | OpenEye 也是低 lane 先 |
| address SPad 存什麼；4b 存不下 16 | 自己設計 | 只存每行的起點；最後一行的終點用載入時記下的 fill。mapper 必須保證沒有「起點 = 16」的空段 | 照 paper 存起點（OpenEye 存終點，不跟）。存 n+1 個會用到 16，4b 放不下；這樣 9×4b 不用改 |
| weight address 的單位 | 自己設計 | 以 24b word 為單位；每行補成偶數個 pair | 由 §IV-B 的補零規則推出來 |
| iact 的 count 定義 | 自己設計 | 跟 weight 一樣用 run-length | 照 paper。OpenEye 的 iact 改用絕對位置，我們不跟 |
| **SPad 與解碼** | | | |
| SPad 讀取延遲 | OpenEye | 同步讀 1 拍、read-first、`re=0` 時輸出保持 | paper 每讀一個 SPad 佔一級，推論是 1 拍；OpenEye 也是。FPGA 上才能推 BRAM |
| 一行要讀兩個 address | 自己設計 | 兩個 addr SPad 都做 2 讀 1 寫，一拍讀到 addr[c] 和 addr[c+1] | OpenEye 用 1 個讀 port + prefetch，它的 sparse bug 剛好出在這裡。多一個讀 port 只要 16×7b 的 mux |
| 解碼邏輯怎麼切 module | 自己設計 | 一個通用的 `csc_decode`，iact 和 weight 共用，`enable/ready` 握手 | OpenEye 全部寫在一個大 FSM。拆開可以單獨驗證 |
| 空行怎麼通知下游 | 自己設計 | 不輸出任何 beat；`req_ready` 拉起就代表上一行做完 | 少一條控制路徑 |
| MAC 怎麼知道 weight 要乘哪個 iact | 自己設計 | iact 值當 sideband 跟著 weight 請求走，跟 weight 一起出來 | 控制邏輯不用追蹤哪個 iact 還在 pipeline 裡 |
| **Window 與 dataflow** | | | |
| window 位置怎麼對到 weight 的哪一行 | 自己設計 | 第 k 段第 r 個 iact → 第 p = k·C0U + r 行；段內順序 r = u·C0 + c，weight 行 p = s·C0 + c | 已用 conv1d 的定義驗證（1168 個 case） |
| window 最後一段超出的部分 | 自己設計 | p ≥ C0S 的 iact 不去讀 weight | S 不是 U 的倍數時（如 CONV1 S=11, U=4），最後一段有一部分屬於下一個 window |
| 滑動時新的 segment 寫到 SPad 哪裡 | 自己設計 | iact 兩個 SPad 當環狀 buffer（9 槽 / 16 word，4b 位址自然繞回）。封包裡的起點是相對位置，PE 換算成 ring 上的位置；window 算完就丟掉最舊一段 | OpenEye 每次整批重載，沒有滑動。「9×4b + 16 entry 剛好可以繞一圈」只是推論。測試資料上 iact 傳輸量 1973 → 1681 beat |
| 一段剛好 16 個 word 時，長度 mod 16 會算成 0 | 自己設計 | 每個槽一個 full 旗標 | C0U = 16 又沒有 0 時會發生 |
| PE 怎麼知道新的一列開始 | 自己設計 | 封包 header 加 reset 位元；window 還要等「上次啟動後收過 iact 封包」才能啟動 | 上一列留下的段不能拿來啟動新一列的 window |
| PE 一次最多收幾段 | 自己設計 | 現存段數 + 新段數 ≤ ⌈S/U⌉ 才收 header | ring 永遠只放一個 window，容量限制跟整批重載一樣 |
| **Stage 6–7 與 psum** | | | |
| 下面 PE 傳來的 psum 什麼時候加 | OpenEye | 計算時從 0 開始累加，**輸出時**才加上 psum_in | 如果先載進 SPad，同一個 column 的 PE 只能一個接一個算；輸出時才加則可以全部同時算 |
| 新 window 開始時 psum 怎麼歸零 | 自己設計 | 每個位址一個 valid bit，沒寫過的位址當 0；SPad 本身不用清 | 省下清除 32 個 entry 的時間。OpenEye 用類似的「第一次累加用 0」 |
| 連續兩拍更新同一個 psum | OpenEye | 把上一拍的寫入結果直接轉給下一拍（forwarding），同 lane 和跨 lane 都做 | OpenEye 也有同 lane + 跨 lane forwarding；我們的寫法自己寫 |
| MAC 和 psum 邏輯怎麼分 | 自己設計 | `pe_psum` 管位址、forwarding、輸出流程；`mac_top` 管乘法和加法 | FP16 要用 FP 加法器，所以加法必須跟著精度走 |
| 20b 累加溢位 | 自己設計 | 二補數 wrap | 硬體自然行為；golden 也照 wrap 算 |
| weight 是 signed 還是 unsigned | 推論 | 固定 signed | paper 只說 iact 可以設定。**待 Q2-b 確認** |
| **PE 輸入介面** | | | |
| address vector 怎麼送進 PE；PE 怎麼分辨 address 和 data | 自己設計 | 每次載入一個封包：header `{n_cols, fill}` + address beats + data beats。**暫定，之後可能改** | OpenEye 用「讀到 0 就結束」，跟我們的起點格式（第一個一定是 0）衝突。header 也讓 multicast 時每個 PE 自動拿到正確筆數 |
| address 一個 beat 塞幾個 | OpenEye | iact 6×4b；weight 3×7b | iact 的打包跟 OpenEye 一樣；weight 照 24b 能塞幾個 |
| FIFO 深度 | 自己設計 | 2 格，參數化 | Fig. 18b 只有面積比例（9.4%），沒有深度 |
| 什麼時候可以寫 SPad | 自己設計 | PE 閒置時，以及輸出 psum 的階段（下一段 iact 在這時候先載入） | 輸出 psum 時已經不讀 iact / weight SPad |
| 7 級 pipeline 裡 weight 3 級怎麼分 | 自己設計 | weight addr、weight data、psum 位址（count 累加） | paper 只寫 iact 2 + weight 3 + MAC 2，第 3 級依 §IV-A 推論 |

## 3. 要問教授的問題

1. **Signed（Q2-a / Q2-b）：weight 是否一律 signed？signed 要做在 `mult_16x16_dnc` 裡面嗎？**  
   卡住 MAC 換上真正的 D&C 乘法器。目前用行為級 INT8 乘法頂替。
2. **FP16 accumulator 用 FP16（Q2-c）——我們已經先定了，請確認。**  
   INT 用 paper 的 20b；FP16 是 16b，同一個 20b psum SPad 放得下。
3. **FP16 模式的吞吐量：一拍 1 個 MAC 可以嗎？**  
   SIMD-2 是同一個 iact 乘兩個 weight，但 16b 容器只放得下 1 個 FP16。可選：FP16 每拍只算 1 個（吞吐減半）、放兩套 FP16 乘法器，或把 operand 加寬到 32b。跟 Q6 / Q8（各精度 lane 數、psum SPad 撐不撐得住 SIMD-8）是同一題。
4. **CSC 在多精度下的格式（Q5）**  
   FP16 用 4b count 會變成 20b pair，SPad 寬度和 NoC 封包都要改；INT4 / INT2 的 count 要跟 element 綁還是跟 entry 綁。
5. **7 級的分法：weight 第 3 級做 psum 位址計算，這樣解讀可以嗎？**  
   paper 只寫 2 + 3 + 2，沒寫 weight 3 級各做什麼。
6. **Window 滑動用環狀 buffer 實作，教授覺得合理嗎？**  
   paper 只說「把最前面那段換成新的」，沒寫 SPad 怎麼定址。我們用 9 槽 / 16 word 的 ring，加 full 旗標和 reset 位元。
7. **PE 輸入封包加 header（含 reset 位元），教授覺得可以嗎？**  
   paper 沒寫 address vector 怎麼送；header 是暫定，之後做 GLB / NoC 時可能會改。
8. **還沒答的舊問題：Q3（mode 是每層固定還是每拍可換）、Q4（做不完時先砍哪個）、Q9（FPGA 板子型號）。**  
   Q9 卡住所有合成：SPad 會推成什麼、DSP 位寬、面積和時序都還不知道。

---

證據都在 repo `mix-eyeriss`：RTL 在 `rtl/pe/`、`rtl/MAC/mac_top.v`；golden 在 `golden/`；testbench 在 `tb/unit/`、`tb/pe/`。Paper 出處以 Eyeriss v2（JETCAS 2019）原文為準；摘要只當作對照清單。
