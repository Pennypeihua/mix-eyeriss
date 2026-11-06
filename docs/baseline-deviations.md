# Eyeriss v2 INT8 baseline：和論文不同的地方

依據：Eyeriss v2（Chen et al., JETCAS 2019, arXiv:1807.07928）。
這份只記「論文有寫、但 baseline 刻意做得不一樣」的地方，以及論文沒寫、由使用者拍板的決定。
每一條附決定日期和對應的 RTL / testbench。

## 1. 和論文不同

| # | 論文 | baseline 的做法 | 原因 | 決定日期 | 證據 |
|---|---|---|---|---|---|
| D1 | 遇到全零的 count-data pair（SIMD 補零）時，**同時 gate 第二個 MAC 和 psum 的第二組 port**（§IV-B） | **只 gate psum 第二組 port**：讀（stage 6）和寫回（stage 7）都關掉。`mac_top` 的 lane-1 乘積暫存器照樣每拍更新，算出的值不會被使用 | 加 per-lane gating 要改 `mac_top` 介面（2026-10-14 凍結）。乘積暫存器的 CE 延到多精度階段再做 | 2026-10-27 | `pe_psum.v` `rd_c` / `s7_live`；`tb/pe/pe_top_simd_pad_tb.v` |
| D2 | Fig. 11 / §III-C：每個 src 的 enable 只由「自己的 enable + routing mode」產生 | 送到 dst 的 enable 再多 AND 上「這個 src 要送的所有 dst 都 ready」，multicast 同一拍一起收 | 照圖做的話，有一個 dst 沒 ready 時其他 dst 已經收下，src 重送就重複 | 2026-11-07 | `noc_router.v`；`noc_router_tb`（拿掉這個條件會 FAIL） |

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
| B11 | mesh 設定的合法性 | 兩條規則，違反就報錯：(a) 同一個 router 同一拍有兩個以上的 src 要送到同一個 dst；(b) route 形成迴圈，或同一對 router 之間同一拍資料雙向流動。Step 5 的 Fig. 8 模式對應表要用 (a) 驗證 | 使用者決定；router 不仲裁（B8） | 2026-11-07 | `golden/noc_router.py` `mesh_walk`、`check_no_static_loop` |
| B12 | iact 實際要存的 word 超過 16 | 報錯，不自動截斷。C0·S ≤ 16 是 window 大小（§IV-A），另外實際存的 word 也要 ≤ 16（SPad 16×12b，Fig. 17）。因為整段存（下面的算式），實際存的可能比 C0·S 多 | SPad 只有 16 格 | 2026-11-07 | `golden/pe_mapping.py`、`test_golden.py` `test_iact_window_stored_words` |
| B13 | 20b 累加溢位 | RTL wrap（二補數）。golden 的 conv 參考遇到溢位印 warning，並在 `OVERFLOW_LOG` 記下 layer 和位置（m、f、e、c、r、s） | §II 只說 20b 累加，沒寫溢位 | 2026-11-07 | `golden/conv.py`、`test_golden.py` |
| B14 | depth-wise 的 channel multiplier | 假設為 1（每個 channel 一個 filter） | §III 只說 DW 層沒有 input / output channel 可以 tiling，沒寫更一般的情況 | 2026-11-07 | `golden/conv.py` `conv2d_dw` |
| B3 | FPGA 上的 clock gating 怎麼做 | 用**暫存器的 CE**，不用 BUFGCE / BUFHCE | 7 系列的 BUFG 只有 32 個，數量不夠 | 2026-10-27 | （尚未用到；D1 的 CE 延到多精度階段） |

規則 (b) 的說明：V multicast 和 broadcast 的表（B8）本來就同時有 N→S 和 S→N，所以只看「表裡有沒有開」的話，這兩個 mode 一定會被判錯。
這兩條是分開的兩條鏈（往下、往上），表裡沒有把資料轉回頭的 route，不構成迴圈。
所以檢查分兩層：`check_no_static_loop` 看所有 mode 合起來的 route 有沒有真的成環；`mesh_walk` 看實際送資料時，同一對 router 之間有沒有雙向流動。
後者比真正的組合迴圈嚴格（雙向各走各的線，電路上不成環），是照使用者舉的例子訂的。

B12 的算式，以 C0=3、S=5、U=4 為例：
- window = C0·S = 3×5 = 15 個 iact（s = 0..4），沒超過 16。
- iact 按 C0·U = 3×4 = 12 個一段存（§IV-A），window 要用 ⌈S/U⌉ = ⌈5/4⌉ = 2 段，所以存 2×12 = 24 個 word（dense，或全部非零時）。
- 多存的 24 − 15 = 9 個是第 2 段的尾巴：s = 5, 6, 7，每個 3 個 channel。這個 window 不用（RTL 跳過 p ≥ C0·S），要到下一個 window（s = 4..8）才用到。

B13 的補充：一個 PE window 最多 C0·S ≤ 16 個 MAC，最大是 16×255×128 = 522240，小於 2¹⁹−1 = 524287，所以**單顆 PE 算一個 window 不會溢位**。
會溢位的是跨 PE 把 psum 加起來（`conv2d` 會記到）。PE 級的 `pe_psum.py`、`mac_top.py` 不印 warning，因為它們的測資故意用隨機 20b 的 psum 來測 wrap。

## 3. 未定義項目（還沒決定）

| # | 問題 | 何時決定 |
|---|---|---|
| U4 | 一個 PE column 最下面那顆 PE 的 `psum_in` 由誰餵 0：PE 內加 bypass，還是 cluster 級接常數 0。目前 `psum_out_enable = o_valid && psum_in_enable`（`pe_psum.v`），每顆 PE 都一定要收到 `psum_in` | Step 4 |
| U5 | 8×2 mesh 邊界 router 沒接東西的 dst（例如最上面一列的 N）怎麼處理，否則 V multicast / broadcast 會卡住。兩個做法選一個：(a) 邊界的 ready 接 1；(b) 邊界 router 的 route table 不 enable 這些 dst | mesh 整合時 |
| U6 | router 之間要不要加 pipeline 暫存器。論文只說 router 主要是 mux（§III-C），目前純組合（B9） | Step 5 合成看 timing 後 |
| U7 | `pe_load` 的 iact 封包只檢查段數（live + 新段數 ≤ n_seg），沒檢查 word 數。超過 16 word 的封包目前靠 golden 擋（B12），真的送進 RTL 會蓋掉舊資料（位址 mod 16）。RTL 要不要也擋 | 待使用者決定 |

## 附註

`docs/pe-progress-2026-10-15.md` 第 1 節寫「iact / weight port 一拍 3 個 8b 未壓縮值」，其中 weight 的部分不對（RTL 從來沒有 3×8b 的 weight beat），以 B1 為準。
那份是 2026-10-15 meeting 的紀錄，所以沒有改原文。
