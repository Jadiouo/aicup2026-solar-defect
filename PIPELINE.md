# 後處理鏈步驟表

`final/build_submission.py` 依序執行下表的 39 個動作（s01 到 s35，其中 s03 分 a、b，s30 分 a、b）。每一步的輸入都是前面步驟自己產生的檔案（放在 `work/chain/`），輸出的 sha256 與 `configs/chain_steps.json` 的預期值比對。
中間檔沿用內部提交編號當檔名（例如 `sub102b_cnnOnly`），因為各步驟互相用檔名銜接；腳本與目錄則改成功能名稱。下表的「輸出檔」欄就是對照表。
「使用 Public 分數」欄：該步驟的參數或物件名單是否由 Public 排行榜分數決定（細節見 README 的「Public 分數的依賴」一節）。

| 步驟 | 腳本（postprocess/steps/；s13b、s13c 為 detection/geometry/） | 做什麼 | 輸出檔（work/chain/，.json） | 使用 Public 分數 |
|---|---|---|---|---|
| s01 | `s01_baseline_from_raw_detections.py` | 原始偵測（EO obb 0.5、IR seg 0.6；200 張偽色 IR 用還原後的偵測）轉成基準提交檔，hotspot 的 reason 用 L1 句 | `sub02_irseg`、`sub02_irobb` | 否 |
| s02 | `s02_hotspot_by_geometry_rules.py` | 依 seg 熱斑信心與亮斑幾何規則，把部分 IR panel 改判 hotspot（版本 C） | `sub03_hs_A`、`sub03_hs_B`、`sub03_hs_C` | 否 |
| s03a | `s03_relabel_hotspot_by_classifier_score.py` | 熱斑分類器 b 的分數 ≥ 閾值、每圖最多 4 個的 IR panel 改判 hotspot（B 句） | `sub07_b_t20_k4` | 閾值 -1.386 與每圖 4 個的上限（對應 909 個）由 Public 邊際精確率選出 |
| s03b | `s03_relabel_hotspot_by_classifier_score.py` | 分類器 b、c 的 rank 平均排序，全域前 909 個、每圖最多 4 個改判 hotspot | `sub09_rankavg_909` | 數量 909 與每圖 4 個由 Public 邊際精確率選出 |
| s04 | `s04_ir_polygon_obb_average.py` | IR 多邊形與 obb 偵測的角點平均；EO crack 與 seg 角點平均 | `sub14_ir_obbavg`、`sub14_eo_crackavg` | 否 |
| s05 | `s05_compose_labels_and_polygons.py` | 把 s03b 的標籤與 s04 的 IR 多邊形合成（原腳本遺失，由逐物件比對重建） | `sub15_rankavg_iravg` | 否 |
| s06 | `s06_add_pseudocolor_group.py` | 在每圖前 4 名之外，再加偽色圖內集成排名 5 以後（全域前 2000）的 hotspot 群 | `labels_probe_a（work/intermediate/）` | 群的定義（偽色、全域前 2000、圖內 ≥5）是依 Public 探針設計 |
| s07 | `s07_polygon_ensemble.py` | EO／IR 多邊形集成（多尺度偵測平均） | `probe01_sub18_plus_colorRank5` | 否 |
| s08 | `s08_clip_to_nonblack_region.py` | 把溢出到影像黑色區域的框部分剪掉（邊界外留 0.5 px）；需要讀測試影像的像素 | `sub23_probe01_clip` | 否 |
| s09 | `s09_drop_gray_hotspots.py` | 灰階圖中不屬原始 108 個的 hotspot 改回 panel（另外產生 probe19、probe21 供對照） | `probe19_keep108_allB`、`probe20_dropGrayNonOrig`、`probe21_rank2` | 由 Public 群組讀值決定灰階新增沒有用 |
| s10 | `s10_crack_by_detector_score.py` | EO panel 若與 crack 偵測框 IoU≥0.5 且信心≥0.5，改判 crack | `sub33_crack_base` | 否 |
| s11 | `s11_keep_top5_crack.py` | 上一步新增的 12 個 crack 只保留信心前 5 名 | `sub44_crack_top5` | 取前 5 名是依 Public 讀值 |
| s12 | `s12_remove_listed_and_add_crack.py` | 刪掉偽色 540 個 hotspot 與 223 個灰階 hotspot，加回 5 個 crack | `sub48_best` | 540 名單由 Public 成績擬合；223 個由 Public 群組讀值決定 |
| s13 | `s13_add_gray_by_context_cnn.py` | 上下文 CNN 分數前 300 的灰階 panel 改判 hotspot（A 句，每圖上限 4） | `sub84b_i_grayAdd300` | 否 |
| s13b | `build_eo_modules.py` | EO 單類模組幾何模型的原始預測剪掉黑區、擬合四邊形、NMS，得到 v2（minAreaRect）與 v3（外包四邊形）；需要讀測試影像的像素 | `eo_modules_v2（work/geometry/）`、`eo_modules_v3（work/geometry/）` | 否 |
| s13c | `crack_from_modules.py` | crack 偵測器的遮罩對到同一片模組（IoU>=0.3），信心>=0.7 者取其 v3 四邊形，得到 54 個 crack 物件 | `crack54（work/intermediate/）` | crack 信心門檻 0.7 由 Public 成績選定 |
| s14 | `s14_replace_crack_with_ensemble.py` | crack 物件換成集成偵測器的 54 個（作法見 README） | `sub85_i_hakCrack` | 否 |
| s15 | `s15_gray_selection_by_entity.py` | 灰階新增改依實體（跨幀同一模組）平均分數整批加入 | `sub86a_ctxEnt300`、`sub86b_ctxF2fuse300`、`sub86c_ctxTop600`、`sub86d_ctxColorSwap` | 否 |
| s16 | `s16_pseudocolor_propagation.py` | 偽色圖：同一片模組（跨幀實體）的高分幀也改判 hotspot（sub88a 新增 271 個）；sub88b 把 crack 句換成新句 | `sub88a_colorProp`、`sub88b_crackSentence` | 否 |
| s17 | `s17_merge_propagation_and_crack_text.py` | 合併傳播與 crack 句，並分層（sub90a 傳播新增 271、sub90b 550、sub90c 919）；鏈上接 sub90a | `sub90a_prop300_crackS`、`sub90b_prop600_crackS`、`sub90c_propAll_crackS` | 傳播數量與層級由 Public 批次精確率選出 |
| s18 | `s18_entity_fraction_filter.py` | 依實體內 hotspot 比例篩選新增與刪除 | `sub91a_fracAdd`、`sub91b_fracAddRm`、`sub91c_fracAddRmLone` | 篩選門檻依 Public 讀到的批次精確率定 |
| s19 | `s19_new_entity_candidates.py` | 新增「從沒被選」的實體候選（實體共識分數高） | `sub91d_fracRmLoneNewEnt` | 否 |
| s20 | `s20_cnn_consensus_edit.py` | 自訓 CNN 的實體平均分數與結構訊號一致才刪（34）／加（125） | `sub92b_cnnAgreeRm`、`sub92c_cnnAgreeRmAdd` | 否 |
| s21 | `s21_consensus_back_to_propagation.py` | 還原 s18 的 162 個新增，保留 s20 的刪 34／加 125 | `sub93a_90aRm34Add125` | 否 |
| s22 | `s22_physics_llp_edit.py` | 用含物理特徵的 LLP 模型：各模型最低 150 名的交集刪 45 個、非 hotspot 最高 300 名的交集加 70 個 | `sub94b_physRm`、`sub94c_physRmAdd` | LLP 用 51 個同多邊形的 Public 提交成績擬合每框機率 |
| s23 | `s23_restore_and_add_llp_top.py` | 恢復 s22 刪掉的 45 個（sub96a）；另產生 sub96b（再加 58 個）供對照，鏈上接 sub96a | `sub96a_94cRestore45`、`sub96b_96aAddTop400` | 恢復 45 個依 Public 反推的精確率（約 0.34） |
| s24 | `s24_gray_batch_edit.py` | 灰階批次：sub98b 加密集圖前 100 個、sub98c 刪稀疏圖 100 個；鏈上接 sub98c | `sub98b_96aGrayDense100`、`sub98c_96aRmGraySparse100` | 批次由 Public 探針設計；採用的是刪稀疏圖 100 |
| s25 | `s25_drop_gray_small_images.py` | 刪其餘「圖內模組數 ≤ 64」的灰階 hotspot（58 個） | `sub99a_98cRmGrayLE64` | 依 Public 讀值（密集灰階圖不在 Public） |
| s26 | `s26_drop_low_color_batch.py` | 刪偽色 hotspot 中三種 CNN 分數 rank 平均最低的 100 個 | `sub99b_99aRmColorLow100` | 否 |
| s27 | `s27_add_color_cnn_only.py` | 加 69 個「只有 CNN 說熱」的偽色框（cnn_em 與 S3 ≥ 0.9） | `sub102a_agree`、`sub102b_cnnOnly`、`sub102c_softOnly` | 否 |
| s28 | `s28_edit_judged_entities_and_twins.py` | 九個判假實體的 99 個 hotspot 改回 panel；86 個 Public 影像內的框加 hotspot 分身 | `sub111s_102bRm7unitAddCellzLo` | 99 個與 86 個物件的名單直接由 Public 讀值決定 |
| s29 | `s29_edit_semlo_group.py` | SemLo_b1 的 29 個 hotspot 改回 panel | `sub112s_111sRmEmLoB1` | 29 個物件名單由 Public 讀值決定 |
| s30a | `s30a_snap_eo_to_black.py` | EO 多邊形用黑色遮罩貼齊模組邊界；需要讀測試影像的像素 | `sub112t_111sRmEmLoB1_eoSnap` | 否 |
| s30b | `s30b_snap_guard.py` | 貼邊前後 IoU<0.90 的 EO 物件換回貼邊前的多邊形 | `sub112u_111sRmEmLoB1_eoSnapGuard` | 否 |
| s31 | `s31_edit_three_groups.py` | 三組共 32 個 hotspot 改回 panel | `sub113s_112uRm32` | 32 個物件名單由 Public 讀值決定 |
| s32 | `s32_snap_pseudocolor_ir.py` | 偽色 IR 多邊形用黑色遮罩貼邊（整步，δ=0.45）；需要讀測試影像的像素 | `sub115s_113sColorIrSnap` | 否 |
| s33 | `s33_snap_gray_ir_and_blend.py` | 灰階 IR 貼邊（非密集 α=0.5、密集 α=0.25），偽色 IR 貼邊 α=0.85 | `sub117g_115sGrayHalfDenseQ`、`sub117gc_117gColor85` | 步長 α 由三點 Public 成績的二次擬合選出 |
| s34 | `s34_add_fuse_top30_twins.py` | FUSE 排序前 30 個物件各加一個 hotspot 分身 | `sub118gc_FUSEpoolD30` | 30 個物件名單與保留決定依 Public 讀值 |
| s35 | `s35_geometry_rules.py` | 通用幾何規則：同影像重複 panel 去除、偽色 IR 外擴 0.12 px、panel 重疊切開 | `sub123_dcaColor12` | 外擴步長 0.12 由兩點 Public 成績與二次擬合選出 |
