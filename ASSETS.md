# 隨包檔案清單（大小與 sha256）

本檔列出 `assets/`（資料與分數）與 `weights/`（權重）中大於 0.2 MB 的檔案；較小的檔案依資料夾彙整在最後。路徑相對於套件根目錄。
「來源」欄是產生它的程式或步驟；比賽期間的內部位置不列。pickle（`.pkl`）檔由本隊產生，載入前請自行確認來源。

**關於由官方標註衍生的欄位**：`assets/` 內的表有些欄位（例如 `label`、`is_hotspot`、`pl`、`orig_class`，以及 `crack_break`、`other_anomaly` 這類分類器輸出的類別機率欄）是由官方標註或本隊提交檔衍生的統計值或類別名稱，只含數字、類別名稱與影像編號，**不含任何影像像素，也不含官方標註的原始文字**（labelme 的 JSON 內容、`reason` 文字等都不在其中）。`entities_*`、`entity_consensus`、`crop_pack_meta`、`test_crop_meta`、`nodes_*` 的逐列欄位清單見 `ranking/README.md`。權重的原檔／重訓分類與差異量化見 `WEIGHTS.md`，下載與核對見 `weights/README.md`。

## 大檔案

| 路徑 | 大小 | sha256 | 說明 |
|---|---|---|---|
| `assets/baseline/hotspot_geometry_feats.pkl` | 9.19 MB | `eb14ae4528fe409fc46f70ed3856f71ef61d8d70f806b4e328634672033f44e7` | IR 亮斑幾何特徵（pickle） |
| `assets/derived/entity_consensus.parquet` | 1.70 MB | `62984019305129f166620f19aeccbebffdf5b1ace44e6b5affb94977249248d2` | 實體層級共識分數 |
| `assets/derived/image_features.parquet` | 0.51 MB | `d31a2da1b5018654b6c2a92567b510a989eca7c86a578f76d07c9659ab862273` | 影像層級特徵（含模組數） |
| `assets/derived/test_entity_v2.csv` | 0.38 MB | `48802e63d30f19e1a21f502a45b6be61fd6efbb79b4e551c9b85594c79605469` | 跨幀實體表 v2（同一片模組在不同影像的編號） |
| `assets/public_dependent/hot_boxes_edge.csv` | 0.39 MB | `da83dbc4775d30d168c778e2a56684de78ef9ca9e674d683c568fd83b4752c7c` | Public 內 hotspot 框清單與實體編號 |
| `assets/public_dependent/llp_p_phys.parquet` | 0.58 MB | `9d4e2b04b463f1345efa34515a0eb0c073b42bcfdaf625a7b1a53f277b02b437` | LLP 擬合的逐框機率（用 Public 提交成績擬合） |
| `assets/public_dependent/submission_history_matrix.npy` | 1.76 MB | `889d787450fbbff6a1c1b53c78f7892085003981559b5c47055ece2958c25438` | 歷史提交的選取矩陣（64 次提交×框） |
| `assets/ranking/entities_v2_test_ir.parquet` | 0.27 MB | `8107e7ecfb836a3f3403e04d65ad01d1c1cb840644e9e5682b4c81b9df3254be` | 跨幀實體表（v2／v3，IR） |
| `assets/ranking/external_manifest.parquet` | 8.21 MB | `326970c918191328082d9d1615114df34857633b974e265044745d57cb073aaf` | 外部資料 crop 清單（來源、授權、原路徑；不含影像） |
| `assets/ranking/fuse_member_scores/PU15_s0/test_scores.parquet` | 0.44 MB | `f8672add58f6da5e688741962c082e373bc8bb33d8f9b1b64e027fc0c02172f2` | nnPU／RECT 的測試集逐框分數 |
| `assets/ranking/fuse_member_scores/PU15_s1/test_scores.parquet` | 0.45 MB | `1ca9d4a7bdc5200bff86b7f1e5c7241166cc498c9bc0779b7f1c23ccd943b078` | nnPU／RECT 的測試集逐框分數 |
| `assets/ranking/fuse_member_scores/RECT_s0/test_scores.parquet` | 0.50 MB | `0c8190fe21a1587cfda4995d65bbfbfefe8c18979b37255769f3f0415d415a86` | nnPU／RECT 的測試集逐框分數 |
| `assets/ranking/fuse_member_scores/RECT_s1/test_scores.parquet` | 0.49 MB | `5b986303a7bc390f066e917a093dab793f6704b4fb351f4574dd8122188232ca` | nnPU／RECT 的測試集逐框分數 |
| `assets/ranking/palette/decode_table.npy` | 0.26 MB | `c84c06c70eee52f9fb424ea2fc8418f9695620ab3f226c45eaec8e1b17df3564` | 偽色還原用的反查表 |
| `assets/raw_detections/baseline/raw_test_EO_obb.json` | 5.06 MB | `d4e6fcde6a19258aead30d553698a93c582add67d6e3bd9b8ddde06e7f08846f` | 原始偵測（EO obb） |
| `assets/raw_detections/baseline/raw_test_EO_seg.json` | 4.73 MB | `1b25d125db577b0dec1be5a3fa22cdd4a3759711218f703b285eacec07f9684a` | 原始偵測（EO seg） |
| `assets/raw_detections/baseline/raw_test_IR_obb.json` | 9.28 MB | `6b41199661fa58101a0b5c030bf692d457813955f9b74adc3279da6fd08602f6` | 原始偵測（IR obb，灰階圖） |
| `assets/raw_detections/baseline/raw_test_IR_seg.json` | 3.32 MB | `d030d0bf9668ecf5fd079f6f037b6549870ae74ce89f230b7e8c976bef5b4812` | 原始偵測（IR seg，灰階圖） |
| `assets/raw_detections/geometry_eo_raw.json` | 21.94 MB | `15e9055a33933fff14cead30ba01615392136d263ac1f7b5bc85f4b531c22dca` | EO 單類模組幾何模型的原始多邊形（imgsz 1920，conf>=0.05） |
| `assets/raw_detections/ir_pseudocolor_restored/raw_IR_obb_norm.json` | 2.26 MB | `942db8a44fcfb505d60726fc75ae01cac55eb5af7fbe2a5f8ab5ceeb66499fe6` | 偽色 IR 還原成灰階後的原始偵測（obb） |
| `assets/raw_detections/ir_pseudocolor_restored/raw_IR_seg_norm.json` | 2.14 MB | `ccd8f26e11a567385cbac25f865fc2f43b31d309a0d755b2dff2a4c61d3839f9` | 偽色 IR 還原成灰階後的原始偵測（seg） |
| `assets/raw_detections/multiscale/test_EO_obb_1280.json` | 5.06 MB | `2c5df962f6daaeef9f33a8088b64dd112361dfef19f1334a4e1c67382728e1d0` | 多尺度原始偵測 EO_obb_1280 |
| `assets/raw_detections/multiscale/test_EO_seg_1280.json` | 31.08 MB | `6f7d1c4ebeb9e27e653c2147aeeb7d20615de2b6f0ed3c1e000d759184da3e1f` | 多尺度原始偵測 EO_seg_1280 |
| `assets/raw_detections/multiscale/test_EO_seg_1536.json` | 31.56 MB | `2c4164fd1b1cfd501159fa09d510d8d1aa1f08605402d6c6431795b86f331f13` | 多尺度原始偵測 EO_seg_1536 |
| `assets/raw_detections/multiscale/test_IR_obb_1280.json` | 3.70 MB | `e1be7b50b80e35bbd212c6c3092fd66c3b362d9806872e0c3c2dc158ccd9d499` | 多尺度原始偵測 IR_obb_1280 |
| `assets/raw_detections/multiscale/test_IR_obb_640.json` | 3.71 MB | `eecbf10ed9bf68f8436daea9063ecad90ade1b5b5ff92ec2da3e365281a4c63b` | 多尺度原始偵測 IR_obb_640 |
| `assets/raw_detections/multiscale/test_IR_obb_960.json` | 3.66 MB | `37c0a0588f16a2d36cbbc5491f29d972a7189874a056336ea722fc2d162e9d26` | 多尺度原始偵測 IR_obb_960 |
| `assets/raw_detections/multiscale/test_IR_seg_1280.json` | 17.90 MB | `f4eed474eb3f3fd9a39e11299b4ed3110b2d24df14465c0bf8ef3ae6d69524db` | 多尺度原始偵測 IR_seg_1280 |
| `assets/raw_detections/multiscale/test_IR_seg_640.json` | 16.87 MB | `31fddd113a43ec761d8b242a7b09fc2b5032c4fd98d2b74b96da3b1a5c427e11` | 多尺度原始偵測 IR_seg_640 |
| `assets/raw_detections/multiscale/test_IR_seg_960.json` | 16.89 MB | `e4eb40706ab3c6dc118c2948e04e33f9445df13b1fdf889e698b78fcfcaf0650` | 多尺度原始偵測 IR_seg_960 |
| `assets/raw_detections/polygon_average/raw_test_EO_seg.json` | 4.75 MB | `72b40a263b22b98760c8196381df311772050df5689439737184f92c7326c272` | EO seg 原始偵測（crack 角點平均用） |
| `assets/raw_detections/polygon_average/raw_test_IR_obb.json` | 3.68 MB | `a87c513a4f0ac07ff2e580481b52751f0a784b41ab52fb88161b17e99231d21f` | IR obb 原始偵測（多邊形角點平均用） |
| `assets/reference/official_final_submission.json` | 9.51 MB | `b6cd8eb039aec3014a14d56993cf4cbd34c47e1c0f1c3d276d677fef771bf92d` | 正式提交檔 sub123_dcaColor12（比對用） |
| `assets/scores/context_cnn/ctx_i_s0/test_scores.parquet` | 0.46 MB | `f94b0d7c97c9c2573e7c2db263b83073730a273794e5d23a2837c48c7ea66018` | 上下文 CNN 分數（seed 0） |
| `assets/scores/context_cnn/ctx_i_s1/test_scores.parquet` | 0.47 MB | `6322d5b95c99c94457162963d9e186b4d2e5df275cfc7a9f8ed0b8fe7a51fa4d` | 上下文 CNN 分數（seed 1） |
| `assets/scores/crop_pack_meta.parquet` | 5.71 MB | `25ea28ad66234f41c1cd2c94e705b1e88207dbcaaaa5a092ae33332f71298ba0` | crop 包的中繼資料（train／test 列） |
| `assets/scores/f2a_cnn/F2A_full_s0/test_scores.parquet` | 0.46 MB | `83e61fba73dafb9688082cd9fe55df01dfb61794766396ebd9afccf67c438320` | F2A 融合 CNN 分數（seed 0） |
| `assets/scores/f2a_cnn/F2A_full_s1/test_scores.parquet` | 0.47 MB | `bbff15bc1e0c916915566a66333069aa81d861613835929d4281bdc931ce2422` | F2A 融合 CNN 分數（seed 1） |
| `assets/scores/f2a_cnn/F2A_full_s2/test_scores.parquet` | 0.47 MB | `6d000e1d1205f600675df40e0335ddf16cb85a9fb4847bb6e91afe507cd5f178` | F2A 融合 CNN 分數（seed 2） |
| `assets/scores/f2a_cnn/F2A_full_s3/test_scores.parquet` | 0.46 MB | `bf57933b3f75eb0ff0549016f56cf445120f0de62b670502902be8f462ca36cf` | F2A 融合 CNN 分數（seed 3） |
| `assets/scores/f2a_cnn/F2A_full_s4/test_scores.parquet` | 0.47 MB | `b0792ec54ed2c1f5504ed76441b4c71a710a941c076eb38feeaba7008da7a2dd` | F2A 融合 CNN 分數（seed 4） |
| `assets/scores/hotspot_ensemble_scores.csv` | 1.81 MB | `6dbd28b60240ee05510bda24556da916840ceb7b7c788c4f68c056584e3651aa` | 熱斑分類器集成分數（逐 panel） |
| `assets/scores/hotspot_score_b.csv` | 3.82 MB | `5163c6cb89c39a90514dcd613853575f317a59d7f4b4dce415b241666b5a152f` | 熱斑分類器 b 的逐 panel 分數 |
| `assets/scores/hotspot_score_rankavg.csv` | 2.15 MB | `52c8021ff35ea64e036fa105acdfa2fa989e201180abb926680707269292c43e` | 熱斑分類器 b、c 的 rank 平均分數 |
| `assets/scores/nodes_cnn.parquet` | 4.55 MB | `122ed63f90ba741473be440a44074133e27e3bdc5f2f97d9c6ffe21f5111adfc` | 逐框自訓 CNN 分數（cnn_em）與實體特徵 |
| `assets/scores/nodes_cnn_s3.parquet` | 6.96 MB | `3946b156044c6df6934797c23ab06cb83f7eb387cd6520735d608a44bf0c7bc4` | 第二輪 CNN（S3）逐框分數 |
| `assets/scores/nodes_cnn_softclean.parquet` | 6.96 MB | `9aea864574f320498b22f94cab3c4cec76e898f6038a57dbaac1b0bc5dc19ed9` | 第二輪 CNN（softclean）逐框分數 |
| `assets/scores/nodes_phys.parquet` | 6.50 MB | `1df4df40262ba56500b6e38188732f9169fe42d6c670b9712897652615acc2ea` | 逐框 CNN＋物理特徵 |
| `assets/scores/test_crop_meta.parquet` | 0.81 MB | `1f722f2e813aef52b07810e55a14c9d0b53f8260be1ff306ab3d2a5a14c86897` | test crop 中繼資料 |
| `weights/SHA256SUMS` | 0.01 MB | `9dd81c5c2d60105693a5cfa9771cd3377b4fa194998edbb5f8fe797750cefa3c` | 本資料夾下全部檔案的 sha256（`cd weights && sha256sum -c SHA256SUMS`） |
| `weights/detection/eo_crack_seg.pt` | 20.58 MB | `3eea7460596c350a88cc123e9c95c5ee16e386f84387cb860b00614402c6244c` | EO crack 偵測器（YOLO11s-seg，1280） |
| `weights/detection/eo_geometry_seg.pt` | 40.97 MB | `34bed999a2d16c9735d4456883f39e931f33288fe6fae1ce51e82dcb0ea30141` | EO 單類模組幾何模型（YOLO11s-seg，1280） |
| `weights/detection/eo_panel_obb_1280.pt` | 42.30 MB | `a8c5a7ab40d8165f7f790add446a7835c30e268818b5abb3421545052aeac30f` | EO 模組旋轉框偵測（YOLO11m-obb，1280） |
| `weights/detection/eo_panel_seg_1280.pt` | 45.23 MB | `2af6ba2b8fe7ddb79653529714e56c0d76b3ee1479a087749911406d6465298d` | EO 模組分割（YOLO11m-seg，1280／1536 推論） |
| `weights/detection/ir_panel_obb_1280.pt` | 42.35 MB | `64f138ea6c1c65fdc4f1e0454aff7e50b5ea304aa248c3dee8b35c77749be6f9` | IR 多尺度成員（obb 1280） |
| `weights/detection/ir_panel_obb_640.pt` | 42.23 MB | `aa64a8416207a261b1457c3c39832b82b354a76166fd595de80c56f0a2bcc35b` | IR 多尺度成員（obb 640） |
| `weights/detection/ir_panel_obb_960.pt` | 42.28 MB | `3d9688d4031cfebb38486d018a8d6b135c6133cd5a1e9116d51a68a1a732abcf` | IR 旋轉框（YOLO11m-obb，960） |
| `weights/detection/ir_panel_seg_1280.pt` | 45.28 MB | `f076f6359f5603c9399134603595a3e76d92f848df7b92b3fbe2bca8048f3c4c` | IR 多尺度成員（seg 1280） |
| `weights/detection/ir_panel_seg_640.pt` | 45.15 MB | `b2e8b073a06e23b28881abc7981f0b7c273c97b7e844afa34c19b14d95121e56` | IR 多尺度成員（seg 640） |
| `weights/detection/ir_panel_seg_960.pt` | 45.21 MB | `1e4939430ccb784ffc53678fca297a65eca0cf9945ad4d5b2e8695a7637420d4` | IR 模組與 hotspot 分割（YOLO11m-seg，960） |
| `weights/hotspot/SHA256SUMS` | 0.01 MB | `16ff573c64dd4d98e549a5bf9a911186442159af1057a8c1fb9e428b75564d43` | 本資料夾 103 個 .pt 的 sha256（sha256sum -c 可核對） |
| `weights/hotspot/orig_M0_s0.pt` | 111.37 MB | `ce53d88536958eac86cf06d33ea1386d688ed721bdc03bb825bfeac56816dc8b` | cnn_em 初始化（原始權重） |
| `weights/hotspot/orig_M1_s0.pt` | 111.37 MB | `0bbc5933c04db8ca468c41c1d8136030a9ceea8136c95a40161bd4372306fc91` | cnn_em 初始化（原始權重） |
| `weights/hotspot/orig_ctx_i_s0.pt` | 111.37 MB | `dcd7e64237abfecedce23397735e44bbe0c4fc5214efc331a0e50ad40f6d927b` | 上下文 CNN（4 通道；原始權重） |
| `weights/hotspot/orig_ctx_i_s1.pt` | 111.37 MB | `d4e1b7f32e7a8641357df75e6562c32ebc40099fc6241ed49933ab90bc89d178` | 上下文 CNN（4 通道；原始權重） |
| `weights/hotspot/retrain_cls_b_s0.pt` | 55.69 MB | `37ad87c19bf457554f88007d19cfba207d10c60979d1e50d718e2bf901f8ae04` | 七成員分類器 b（重訓），seed 0 |
| `weights/hotspot/retrain_cls_b_s1.pt` | 55.69 MB | `1f46b7448c7a7d3effd961bad755cb5c092b67e84130b5b2adb26845731e0c32` | 七成員分類器 b（重訓），seed 1 |
| `weights/hotspot/retrain_cls_c_s0.pt` | 55.69 MB | `84da1f68ddccab7c100a00fc711226396eaa1c18752f35c6a7c9bffce08ba3b0` | 七成員分類器 c（重訓），seed 0 |
| `weights/hotspot/retrain_cls_c_s1.pt` | 55.69 MB | `1ef8085fedf43f7d15a925d67efa1156cee0d325994de90c3e484f352ea28a04` | 七成員分類器 c（重訓），seed 1 |
| `weights/hotspot/retrain_cls_cnx112_s0.pt` | 55.70 MB | `a0b4ba80d5949532ba175a0171993cf5894702877881045f125e76446bf5a14a` | 七成員分類器 cnx112（重訓），seed 0 |
| `weights/hotspot/retrain_cls_cnx112_s1.pt` | 55.70 MB | `80b86cb2b1e6f62828e6dccbf8dc85c925f5717f7e0769554d3db09fa8b523e5` | 七成員分類器 cnx112（重訓），seed 1 |
| `weights/hotspot/retrain_cls_d_s0.pt` | 55.69 MB | `cf01a15b21c2f1cf3d1163cce43d05c0a5a2633f93ed9fc013f42a691cf9f7c1` | 七成員分類器 d（重訓），seed 0 |
| `weights/hotspot/retrain_cls_d_s1.pt` | 55.69 MB | `e7bfe6c786590c0ff59328cc35207e3b6290f2a85bad07ef37a54fb0688be8a4` | 七成員分類器 d（重訓），seed 1 |
| `weights/hotspot/retrain_cls_dino_s0.pt` | 43.21 MB | `b11a50aa237e6e5ee823a77f818742d888522a09d91338f24d58ab16ee0bce89` | 七成員分類器 dino（重訓），seed 0 |
| `weights/hotspot/retrain_cls_dino_s1.pt` | 43.21 MB | `5fe53b6290979feefe69c03f21238c2941ed8bfdcff0a904da220cfb4e6274ef` | 七成員分類器 dino（重訓），seed 1 |
| `weights/hotspot/retrain_cls_dinob_s0.pt` | 171.30 MB | `09efc41a93af50b951ed4ac9e32123f7a29150fb91043b248ee77b69183cfd45` | 七成員分類器 dinob（重訓），seed 0 |
| `weights/hotspot/retrain_cls_dinob_s1.pt` | 171.30 MB | `75d170f1c035983a4bf72832ef957a7b93e8225eb3ed9ff0448821c250359054` | 七成員分類器 dinob（重訓），seed 1 |
| `weights/hotspot/retrain_cls_vits_s0.pt` | 43.31 MB | `62c32443ba0c57a0182fe4092d981a07c3b4f714a5bce74fe2b5c3c509577e69` | 七成員分類器 vits（重訓），seed 0 |
| `weights/hotspot/retrain_cls_vits_s1.pt` | 43.31 MB | `70e6457ba906e3dac4edd6382cbd79460899c94dc52251779e38c73e1ea59102` | 七成員分類器 vits（重訓），seed 1 |
| `weights/hotspot/retrain_cnnem_S3_small_crop_in_s0_f0.pt` | 99.04 MB | `9074dde81626ab8275df20f6648a83530e058099b4380c8b9e3692d3d62a0e33` | cnn_em S3 組（重訓）：small_crop_in、seed 0、第 0 折 |
| `weights/hotspot/retrain_cnnem_S3_small_crop_in_s0_f1.pt` | 99.04 MB | `b96a5b9bf03057aed2731535b166cf7c1ae052294923da06f8d6de404a691133` | cnn_em S3 組（重訓）：small_crop_in、seed 0、第 1 折 |
| `weights/hotspot/retrain_cnnem_S3_small_crop_in_s0_f2.pt` | 99.04 MB | `1698aa69656f9901eaf7a12b0f38b9d01999f012b0fed667110f0ea1776cbe0a` | cnn_em S3 組（重訓）：small_crop_in、seed 0、第 2 折 |
| `weights/hotspot/retrain_cnnem_S3_small_crop_in_s0_f3.pt` | 99.04 MB | `42aac70a8ff9a30aa2f403ab2a53423b9775a57a00c5af8bf9087707accf84fb` | cnn_em S3 組（重訓）：small_crop_in、seed 0、第 3 折 |
| `weights/hotspot/retrain_cnnem_S3_small_crop_in_s0_f4.pt` | 99.04 MB | `926ffc05d7042dfdbaa8365cb1c12bb17e2ca3547f3ffbbf4a04634187198aec` | cnn_em S3 組（重訓）：small_crop_in、seed 0、第 4 折 |
| `weights/hotspot/retrain_cnnem_S3_small_crop_in_s1_f0.pt` | 99.04 MB | `9f2f5622a8a8e7f894484ce40137a97faeb76d82ccba88a668f7cee63fede907` | cnn_em S3 組（重訓）：small_crop_in、seed 1、第 0 折 |
| `weights/hotspot/retrain_cnnem_S3_small_crop_in_s1_f1.pt` | 99.04 MB | `46cec61c986c99d078b6f7d8247951154f7e55803a2ff761f289bb0f49fd3057` | cnn_em S3 組（重訓）：small_crop_in、seed 1、第 1 折 |
| `weights/hotspot/retrain_cnnem_S3_small_crop_in_s1_f2.pt` | 99.04 MB | `995f024788f7fd1ab95f22ab924bbd6778bcff2e5ef1466e3d17b9d3b0f3a26f` | cnn_em S3 組（重訓）：small_crop_in、seed 1、第 2 折 |
| `weights/hotspot/retrain_cnnem_S3_small_crop_in_s1_f3.pt` | 99.04 MB | `fd68f098a515581a1f7b97e860e4a83edbcec6cb306755f2417b2b54b55e9859` | cnn_em S3 組（重訓）：small_crop_in、seed 1、第 3 折 |
| `weights/hotspot/retrain_cnnem_S3_small_crop_in_s1_f4.pt` | 99.04 MB | `f66567fcbadd97cdf4a3ddd8da02422bdaae88a5545d3fcf619203e23acc42c8` | cnn_em S3 組（重訓）：small_crop_in、seed 1、第 4 折 |
| `weights/hotspot/retrain_cnnem_S3_small_crop_in_s2_f0.pt` | 99.04 MB | `dc80ae7238bcbb73dd48369eccb3c816f3216cb4f75e36b306a6be261e79631b` | cnn_em S3 組（重訓）：small_crop_in、seed 2、第 0 折 |
| `weights/hotspot/retrain_cnnem_S3_small_crop_in_s2_f1.pt` | 99.04 MB | `2aefdc4ca2e560adc5dd359b5c4d6133a09b7f438c7da5bf51ecf4a0391f2b83` | cnn_em S3 組（重訓）：small_crop_in、seed 2、第 1 折 |
| `weights/hotspot/retrain_cnnem_S3_small_crop_in_s2_f2.pt` | 99.04 MB | `4ad932c97046c96842ae68c2d3df3d1069e35dff8dde9c1a6087cb0287b20464` | cnn_em S3 組（重訓）：small_crop_in、seed 2、第 2 折 |
| `weights/hotspot/retrain_cnnem_S3_small_crop_in_s2_f3.pt` | 99.04 MB | `1ed11c18c2a23cf044332ad0d8cbe0700bbd002d4328a2719561df7607de37d6` | cnn_em S3 組（重訓）：small_crop_in、seed 2、第 3 折 |
| `weights/hotspot/retrain_cnnem_S3_small_crop_in_s2_f4.pt` | 99.04 MB | `9ba49fb161499669b7a2b9fd86efdbd1f39c87c675813d913ad5914a7fd58350` | cnn_em S3 組（重訓）：small_crop_in、seed 2、第 4 折 |
| `weights/hotspot/retrain_cnnem_S3_small_img_in_s0_f0.pt` | 99.04 MB | `4e950c2809f58ef4616218cb613ebd2f91dad5a90bdabf4a677dc80b1858e126` | cnn_em S3 組（重訓）：small_img_in、seed 0、第 0 折 |
| `weights/hotspot/retrain_cnnem_S3_small_img_in_s0_f1.pt` | 99.04 MB | `123cd2e5a9f1662de1e86f53dc501852ee7d1d6a5b40ca483a4c1b7630633040` | cnn_em S3 組（重訓）：small_img_in、seed 0、第 1 折 |
| `weights/hotspot/retrain_cnnem_S3_small_img_in_s0_f2.pt` | 99.04 MB | `0085ceba1a2505be028c70bb62b98f8903b7594202b32f1d45e8c9b72842c52a` | cnn_em S3 組（重訓）：small_img_in、seed 0、第 2 折 |
| `weights/hotspot/retrain_cnnem_S3_small_img_in_s0_f3.pt` | 99.04 MB | `e7f58b7912aadf026dc85084c49e7f1cd6a2cacec793e91db2188885fd466a18` | cnn_em S3 組（重訓）：small_img_in、seed 0、第 3 折 |
| `weights/hotspot/retrain_cnnem_S3_small_img_in_s0_f4.pt` | 99.04 MB | `4ee00de30a032cb83c748c4a7392d3368c245a77cadb7a2114bdff47b5ca1ac3` | cnn_em S3 組（重訓）：small_img_in、seed 0、第 4 折 |
| `weights/hotspot/retrain_cnnem_S3_small_img_in_s1_f0.pt` | 99.04 MB | `7223f2be429353edae2b1dbb87c200ab384fd592c86e70ceaa83b04f2a104f34` | cnn_em S3 組（重訓）：small_img_in、seed 1、第 0 折 |
| `weights/hotspot/retrain_cnnem_S3_small_img_in_s1_f1.pt` | 99.04 MB | `b1a1dc1057e1a0c4636cc1ba4643977d54f492d63e971317ed97a19db5cef7bb` | cnn_em S3 組（重訓）：small_img_in、seed 1、第 1 折 |
| `weights/hotspot/retrain_cnnem_S3_small_img_in_s1_f2.pt` | 99.04 MB | `bf287213958ed19774d8984b77afc7ac9a65f61e42c389352202a5abc281dda8` | cnn_em S3 組（重訓）：small_img_in、seed 1、第 2 折 |
| `weights/hotspot/retrain_cnnem_S3_small_img_in_s1_f3.pt` | 99.04 MB | `6638906013af7cf5a14ce4f1d033b278ed3ba0f60c6060e2153b889ca2530f13` | cnn_em S3 組（重訓）：small_img_in、seed 1、第 3 折 |
| `weights/hotspot/retrain_cnnem_S3_small_img_in_s1_f4.pt` | 99.04 MB | `4c4968cb011de4ebb2498a4075a1c6777a251a2c33dccf093ae71fa8ca5c8e1f` | cnn_em S3 組（重訓）：small_img_in、seed 1、第 4 折 |
| `weights/hotspot/retrain_cnnem_S3_small_img_in_s2_f0.pt` | 99.04 MB | `6d9aa9845fc962d2e5008b383cc87bc69555a3e1130362c5f12c85fd5cad433d` | cnn_em S3 組（重訓）：small_img_in、seed 2、第 0 折 |
| `weights/hotspot/retrain_cnnem_S3_small_img_in_s2_f1.pt` | 99.04 MB | `346430bdfdf3f0ab146197dbdf30b881939c786a6991985e078f9079c4f2b775` | cnn_em S3 組（重訓）：small_img_in、seed 2、第 1 折 |
| `weights/hotspot/retrain_cnnem_S3_small_img_in_s2_f2.pt` | 99.04 MB | `c2caf200c744af4305a854821a3cf39e260e9064d7d3c69f8c0fc712d1abd435` | cnn_em S3 組（重訓）：small_img_in、seed 2、第 2 折 |
| `weights/hotspot/retrain_cnnem_S3_small_img_in_s2_f3.pt` | 99.04 MB | `30a3ff5fb0b1f0b6dbf103ffc448a9c24bd294e53ec4891676474e3f45b22118` | cnn_em S3 組（重訓）：small_img_in、seed 2、第 3 折 |
| `weights/hotspot/retrain_cnnem_S3_small_img_in_s2_f4.pt` | 99.04 MB | `de3d37996b8b23e4c75e71fb22382b5e789e8ecad5dcf2a69c2f6493fd3b8f49` | cnn_em S3 組（重訓）：small_img_in、seed 2、第 4 折 |
| `weights/hotspot/retrain_cnnem_base_crop_m0_s0_f0.pt` | 55.71 MB | `b97e54c293a6a3e7b40568a212d3306b303922ae46b4bf75005630b31743aa94` | cnn_em base 組（重訓）：crop_m0、seed 0、第 0 折 |
| `weights/hotspot/retrain_cnnem_base_crop_m0_s0_f1.pt` | 55.71 MB | `07ff8606c00cf8a0af4925f7d11ce8b9709d0f91c836b48b69e8352e30d892e9` | cnn_em base 組（重訓）：crop_m0、seed 0、第 1 折 |
| `weights/hotspot/retrain_cnnem_base_crop_m0_s0_f2.pt` | 55.71 MB | `3e4a534e8effc141cbaffbce50448a28de77ea353dfd3d038865b1753a5dee93` | cnn_em base 組（重訓）：crop_m0、seed 0、第 2 折 |
| `weights/hotspot/retrain_cnnem_base_crop_m0_s0_f3.pt` | 55.71 MB | `4baeb263179bd6139464d31d20d8b0f4119d87a6e6ff6672874153ad69b84e7e` | cnn_em base 組（重訓）：crop_m0、seed 0、第 3 折 |
| `weights/hotspot/retrain_cnnem_base_crop_m0_s0_f4.pt` | 55.71 MB | `b1441708b0dea02551bf8aa4327e0bee789fd75c8c6f7a77cc38e42596ac0184` | cnn_em base 組（重訓）：crop_m0、seed 0、第 4 折 |
| `weights/hotspot/retrain_cnnem_base_crop_m0_s1_f0.pt` | 55.71 MB | `2e6948af396ec21117e56c46857d667ba3d2311d5aad8789ab646b2c656f862c` | cnn_em base 組（重訓）：crop_m0、seed 1、第 0 折 |
| `weights/hotspot/retrain_cnnem_base_crop_m0_s1_f1.pt` | 55.71 MB | `395a90c80cce995d911fc73458ee5853c533946529e29981e3b21f206ed4584f` | cnn_em base 組（重訓）：crop_m0、seed 1、第 1 折 |
| `weights/hotspot/retrain_cnnem_base_crop_m0_s1_f2.pt` | 55.71 MB | `1d39ca22c1876844fcb90476009f0fd15b412eaee643ac088ed5d937312e6894` | cnn_em base 組（重訓）：crop_m0、seed 1、第 2 折 |
| `weights/hotspot/retrain_cnnem_base_crop_m0_s1_f3.pt` | 55.71 MB | `93e82f583aae7fd7ea6523abc27b1212f51ebb829ca05027401b20f651551e25` | cnn_em base 組（重訓）：crop_m0、seed 1、第 3 折 |
| `weights/hotspot/retrain_cnnem_base_crop_m0_s1_f4.pt` | 55.71 MB | `282ce2229a5bb6e2cfc4cdcbe3c6eb3ed85e209d3e8021d8c07998bc7523d671` | cnn_em base 組（重訓）：crop_m0、seed 1、第 4 折 |
| `weights/hotspot/retrain_cnnem_base_img_m1_s0_f0.pt` | 55.71 MB | `d37c29604557cfa3b7b7ecf005e2cabc63db8b554f7d1429fe5afcbb9eac88ce` | cnn_em base 組（重訓）：img_m1、seed 0、第 0 折 |
| `weights/hotspot/retrain_cnnem_base_img_m1_s0_f1.pt` | 55.71 MB | `ef24d1a3c4bab15b48f47d26bec7d7f121bccd8bacde8a80db3ccf4c694371da` | cnn_em base 組（重訓）：img_m1、seed 0、第 1 折 |
| `weights/hotspot/retrain_cnnem_base_img_m1_s0_f2.pt` | 55.71 MB | `31a0c1c9249be9c2dfc179fe2e8b213e3aef241fe883f6d4dc670822bc93681a` | cnn_em base 組（重訓）：img_m1、seed 0、第 2 折 |
| `weights/hotspot/retrain_cnnem_base_img_m1_s0_f3.pt` | 55.71 MB | `a7e338c3d98557900f5e06e1a92228111f5e9440451d8de43ad6767668576c1b` | cnn_em base 組（重訓）：img_m1、seed 0、第 3 折 |
| `weights/hotspot/retrain_cnnem_base_img_m1_s0_f4.pt` | 55.71 MB | `e03819810af1fe934333a066027fe28d5614d4595e857845aa1c6301d37c4c9e` | cnn_em base 組（重訓）：img_m1、seed 0、第 4 折 |
| `weights/hotspot/retrain_cnnem_base_img_m1_s1_f0.pt` | 55.71 MB | `5eea58d367126255118203d55d41cd589e8b2dd268048402cd2818d71c9d4c00` | cnn_em base 組（重訓）：img_m1、seed 1、第 0 折 |
| `weights/hotspot/retrain_cnnem_base_img_m1_s1_f1.pt` | 55.71 MB | `4032735c955a81e0fe903cdd4aa9e7b3acac7c1a93ba68f426f3ea657080dde6` | cnn_em base 組（重訓）：img_m1、seed 1、第 1 折 |
| `weights/hotspot/retrain_cnnem_base_img_m1_s1_f2.pt` | 55.71 MB | `0d0c03be4794bbc7a852d39389dbe908ad17be3f3bce9c418200641ba93ca008` | cnn_em base 組（重訓）：img_m1、seed 1、第 2 折 |
| `weights/hotspot/retrain_cnnem_base_img_m1_s1_f3.pt` | 55.71 MB | `e44a8fb7e69faeea9087f8f3e2302852d119b6617a556905bacaba02d579ce6b` | cnn_em base 組（重訓）：img_m1、seed 1、第 3 折 |
| `weights/hotspot/retrain_cnnem_base_img_m1_s1_f4.pt` | 55.71 MB | `ca9604d5a5ddd1fff927ba11bfb91ce43e73add89067aa4b767b2e85b90a673e` | cnn_em base 組（重訓）：img_m1、seed 1、第 4 折 |
| `weights/hotspot/retrain_cnnem_softclean_crop_m0_s0_f0.pt` | 55.72 MB | `1a0e08a5e7cfe97f8d140eb945615858bc007dd32ddf0d8e0fe2b1c537f699f8` | cnn_em softclean 組（重訓）：crop_m0、seed 0、第 0 折 |
| `weights/hotspot/retrain_cnnem_softclean_crop_m0_s0_f1.pt` | 55.72 MB | `ef65e35688dacf42a030a3d932cf20f03e482a7fb3a23eb59aafa9f155fa5758` | cnn_em softclean 組（重訓）：crop_m0、seed 0、第 1 折 |
| `weights/hotspot/retrain_cnnem_softclean_crop_m0_s0_f2.pt` | 55.72 MB | `9e79914a9d53aab209e14580af967d4c560494aae1592b8ab5baad7f98539023` | cnn_em softclean 組（重訓）：crop_m0、seed 0、第 2 折 |
| `weights/hotspot/retrain_cnnem_softclean_crop_m0_s0_f3.pt` | 55.72 MB | `7028ab06bb1f7b2e3ede6d48339bab67a3b3652f632faa96e85f0efafd9d5645` | cnn_em softclean 組（重訓）：crop_m0、seed 0、第 3 折 |
| `weights/hotspot/retrain_cnnem_softclean_crop_m0_s0_f4.pt` | 55.72 MB | `8324a4f2bc826c777c944df4a501e92c1a5038081530f717d8a6209cc20ad9b4` | cnn_em softclean 組（重訓）：crop_m0、seed 0、第 4 折 |
| `weights/hotspot/retrain_cnnem_softclean_crop_m0_s1_f0.pt` | 55.72 MB | `70cc4643feb05c979ffc618b21525c519e1fc28ab3ac9916de49155b74aab663` | cnn_em softclean 組（重訓）：crop_m0、seed 1、第 0 折 |
| `weights/hotspot/retrain_cnnem_softclean_crop_m0_s1_f1.pt` | 55.72 MB | `6fa3e2e311d7a3f95d789620d70b24b5b32a880346d6d528ebde03b49dc34431` | cnn_em softclean 組（重訓）：crop_m0、seed 1、第 1 折 |
| `weights/hotspot/retrain_cnnem_softclean_crop_m0_s1_f2.pt` | 55.72 MB | `ee47cba905007515e597ed1182ddd708248c0b9d46e925599a592bd1112a0944` | cnn_em softclean 組（重訓）：crop_m0、seed 1、第 2 折 |
| `weights/hotspot/retrain_cnnem_softclean_crop_m0_s1_f3.pt` | 55.72 MB | `b4d4a2021f56b759758951bfb31e45a33df4f0f6ac953012bceb9579c495c1df` | cnn_em softclean 組（重訓）：crop_m0、seed 1、第 3 折 |
| `weights/hotspot/retrain_cnnem_softclean_crop_m0_s1_f4.pt` | 55.72 MB | `2e7fb775de53788c8e99ccc488ad3b2ccf80ccd97854cc6d30d0641a1a59003f` | cnn_em softclean 組（重訓）：crop_m0、seed 1、第 4 折 |
| `weights/hotspot/retrain_cnnem_softclean_crop_m0_s2_f0.pt` | 55.72 MB | `2091b54f045debcaade5e958ab1f4d7e0606aefdc94c33ca33034c7cb5f5fc49` | cnn_em softclean 組（重訓）：crop_m0、seed 2、第 0 折 |
| `weights/hotspot/retrain_cnnem_softclean_crop_m0_s2_f1.pt` | 55.72 MB | `1468955c7df59f2ee5d32209db5a69d5458478c940caca8d0e86ba17737b9f30` | cnn_em softclean 組（重訓）：crop_m0、seed 2、第 1 折 |
| `weights/hotspot/retrain_cnnem_softclean_crop_m0_s2_f2.pt` | 55.72 MB | `0320d786c83d02a7882b93f8c993d61d44eef516fb26756ee43979b716df1e13` | cnn_em softclean 組（重訓）：crop_m0、seed 2、第 2 折 |
| `weights/hotspot/retrain_cnnem_softclean_crop_m0_s2_f3.pt` | 55.72 MB | `55c8defbd282b87e856f4f6e8e969b7c15fe514f2fdb92bba2db083536ed2c3a` | cnn_em softclean 組（重訓）：crop_m0、seed 2、第 3 折 |
| `weights/hotspot/retrain_cnnem_softclean_crop_m0_s2_f4.pt` | 55.72 MB | `f3e975666414e9620df55ee97b2716049b23be791e635a90fc5c754be9d08d8b` | cnn_em softclean 組（重訓）：crop_m0、seed 2、第 4 折 |
| `weights/hotspot/retrain_cnnem_softclean_img_m1_s0_f0.pt` | 55.72 MB | `4257ab50bd863e0519a274387bb33e2bfcdf5be94390e19cae3d1d8b49346bc3` | cnn_em softclean 組（重訓）：img_m1、seed 0、第 0 折 |
| `weights/hotspot/retrain_cnnem_softclean_img_m1_s0_f1.pt` | 55.72 MB | `fa0c50a3313421e6114e815ef67bd429f180e283f446798cbcd46351b72a7892` | cnn_em softclean 組（重訓）：img_m1、seed 0、第 1 折 |
| `weights/hotspot/retrain_cnnem_softclean_img_m1_s0_f2.pt` | 55.72 MB | `9f8f61b91b7ec74f5048bb33ff7ca021545586aea8c28eee65efb249d39d6204` | cnn_em softclean 組（重訓）：img_m1、seed 0、第 2 折 |
| `weights/hotspot/retrain_cnnem_softclean_img_m1_s0_f3.pt` | 55.72 MB | `4737c3234d99ea92c09fd59707b924859ffb90dc9cfe63565fdb39715423c65a` | cnn_em softclean 組（重訓）：img_m1、seed 0、第 3 折 |
| `weights/hotspot/retrain_cnnem_softclean_img_m1_s0_f4.pt` | 55.72 MB | `963d9db787a772b1278678e364db2a007b6e47ff2875dbbca6371aa0d32a2228` | cnn_em softclean 組（重訓）：img_m1、seed 0、第 4 折 |
| `weights/hotspot/retrain_cnnem_softclean_img_m1_s1_f0.pt` | 55.72 MB | `5b5ac99172c3373540fed7d53bfde1f098528b49d1bc1370f0973344fdd20b0f` | cnn_em softclean 組（重訓）：img_m1、seed 1、第 0 折 |
| `weights/hotspot/retrain_cnnem_softclean_img_m1_s1_f1.pt` | 55.72 MB | `ba8a6be58971fe972162f0e61c71f57d3b5b5a0ac872c63e79290460d91dada2` | cnn_em softclean 組（重訓）：img_m1、seed 1、第 1 折 |
| `weights/hotspot/retrain_cnnem_softclean_img_m1_s1_f2.pt` | 55.72 MB | `7aafc3468ad8b74e51383329aadb944a5be1d4738fb89289c38105a6961300d0` | cnn_em softclean 組（重訓）：img_m1、seed 1、第 2 折 |
| `weights/hotspot/retrain_cnnem_softclean_img_m1_s1_f3.pt` | 55.72 MB | `00431c166b6888f0d79024780f7fe1cc344f700921226d58930e2eadfdc50514` | cnn_em softclean 組（重訓）：img_m1、seed 1、第 3 折 |
| `weights/hotspot/retrain_cnnem_softclean_img_m1_s1_f4.pt` | 55.72 MB | `6f744d7919683ad2b143b5e8772fae2a3f594c19fac402c454f79f31709b92d8` | cnn_em softclean 組（重訓）：img_m1、seed 1、第 4 折 |
| `weights/hotspot/retrain_cnnem_softclean_img_m1_s2_f0.pt` | 55.72 MB | `fa9a77248ca57d709ae8310e569d8fdb6821ce38cde116bbb184d86153862ae8` | cnn_em softclean 組（重訓）：img_m1、seed 2、第 0 折 |
| `weights/hotspot/retrain_cnnem_softclean_img_m1_s2_f1.pt` | 55.72 MB | `496ab3bb86ae24e852be28863d96003f139af4ff3597b1538d183db6bc116f08` | cnn_em softclean 組（重訓）：img_m1、seed 2、第 1 折 |
| `weights/hotspot/retrain_cnnem_softclean_img_m1_s2_f2.pt` | 55.72 MB | `2cd4fbc4a8b1eaa00ee8f1a2f8abbcde8f74923b7d638862c95c81e6580130f4` | cnn_em softclean 組（重訓）：img_m1、seed 2、第 2 折 |
| `weights/hotspot/retrain_cnnem_softclean_img_m1_s2_f3.pt` | 55.72 MB | `744c2562744410bcac5f39e244f7604a842956515ab0a898fea9dd8780035556` | cnn_em softclean 組（重訓）：img_m1、seed 2、第 3 折 |
| `weights/hotspot/retrain_cnnem_softclean_img_m1_s2_f4.pt` | 55.72 MB | `ad7906d5f2674539f9ddb059cff45572587201c83cbf138d4f56a286dfd5c144` | cnn_em softclean 組（重訓）：img_m1、seed 2、第 4 折 |
| `weights/hotspot/retrain_f2a_F2A_full_s0.pt` | 55.71 MB | `dc7dbc54503f2d114f568592b8319e1716ba70170c599525d077638b3bff40a8` | F2A_full（重訓；不在最終檔選取鏈上，只供探針 sub86b） |
| `weights/hotspot/retrain_f2a_F2A_full_s1.pt` | 55.71 MB | `e67f311032dcc20af428a5135824511f56cffdc268de0837ac98bfeb243e34de` | F2A_full（重訓；不在最終檔選取鏈上，只供探針 sub86b） |
| `weights/hotspot/retrain_f2a_F2A_full_s2.pt` | 55.71 MB | `17ffca8e22f8fac543b1541886766aeac7bd5bc75038ff126d78a29e8377fa9c` | F2A_full（重訓；不在最終檔選取鏈上，只供探針 sub86b） |
| `weights/hotspot/retrain_f2a_F2A_full_s3.pt` | 55.71 MB | `e316821e61286eb390cbef8026bd9121042c59cfde8ed8acc1c14de4a1dd17d6` | F2A_full（重訓；不在最終檔選取鏈上，只供探針 sub86b） |
| `weights/hotspot/retrain_f2a_F2A_full_s4.pt` | 55.71 MB | `54d6542b2d4948e43596b87a0b21d0de02f048f0bb980c8c7e45e6260b4b8f01` | F2A_full（重訓；不在最終檔選取鏈上，只供探針 sub86b） |
| `weights/hotspot_branch/SHA256SUMS` | 0.00 MB | `812277ca62a92493a7c2c7b4239a9a5cb7f6f96d499b3640eae5755ebdfc85b0` | 本資料夾 13 個 .pt 的 sha256 |
| `weights/hotspot_branch/orig_zenodo_yolov8s_module_det.pt` | 22.51 MB | `58f66cdcebd7c11c0c7fa0b536b6d45bd700c4faa9934eb97d6f28998b147c90` | YOLOv8s 模組偵測器（原檔，未重訓；切外部熱像圖的模組用） |
| `weights/hotspot_branch/retrain_C0s0_full.pt` | 55.70 MB | `14678b6e2059e0ab0f23b1d573108fff2e491f45b3cb80171dc6b490df97cdfb` | 第三分類器 C（112x112 鄰居視窗，4 通道）（重訓），半邊 0、seed 0 |
| `weights/hotspot_branch/retrain_C0s1_full.pt` | 55.70 MB | `6552c8302673604876fc773ff3ccf1bf9e2a00fc7834856281699b444adf2754` | 第三分類器 C（112x112 鄰居視窗，4 通道）（重訓），半邊 0、seed 1 |
| `weights/hotspot_branch/retrain_C0s2_full.pt` | 55.70 MB | `7294b230e8882d88efc7725b1212db8c70bfb07a4e68ef22025b4e0a7ab62e9e` | 第三分類器 C（112x112 鄰居視窗，4 通道）（重訓），半邊 0、seed 2 |
| `weights/hotspot_branch/retrain_C1s0_full.pt` | 55.70 MB | `16656c9983b638f7c63d55b90af4cad5b14104025b5daf3cb3b639b035a7e3ce` | 第三分類器 C（112x112 鄰居視窗，4 通道）（重訓），半邊 1、seed 0 |
| `weights/hotspot_branch/retrain_C1s1_full.pt` | 55.70 MB | `d9fe742faee0bc5e9e43a713ea44ac1c166b4b44d0a7cab7daf71ef85ee39178` | 第三分類器 C（112x112 鄰居視窗，4 通道）（重訓），半邊 1、seed 1 |
| `weights/hotspot_branch/retrain_C1s2_full.pt` | 55.70 MB | `081f8467e10204ffda73173bcdeffceac081c840634e619153ab8aaa08c9686e` | 第三分類器 C（112x112 鄰居視窗，4 通道）（重訓），半邊 1、seed 2 |
| `weights/hotspot_branch/retrain_D0s0_full.pt` | 55.70 MB | `75b1dce92c2b55a063a3c9cabc70ef9a86757d79a2ed7b53f72695eb40d12573` | 第二分類器 D（128x64）（重訓），半邊 0、seed 0 |
| `weights/hotspot_branch/retrain_D0s1_full.pt` | 55.70 MB | `922977fcc35262ecac55b6f9b9a82b166e6bedb08ce89300ee31852982c5366c` | 第二分類器 D（128x64）（重訓），半邊 0、seed 1 |
| `weights/hotspot_branch/retrain_D0s2_full.pt` | 55.70 MB | `c1e0b743d13a75a1b14580c3c93047ad1eaf097596d7b594c2420ab6d1d17347` | 第二分類器 D（128x64）（重訓），半邊 0、seed 2 |
| `weights/hotspot_branch/retrain_D1s0_full.pt` | 55.70 MB | `ba412137cd0c9df3c18e17c98fa10b4e59e1c49c435c0fcd9e087ccefdc96b23` | 第二分類器 D（128x64）（重訓），半邊 1、seed 0 |
| `weights/hotspot_branch/retrain_D1s1_full.pt` | 55.70 MB | `b8df81b928a29ffaba4a6626fb063737c7af6d0128175be9d9c61c27ab90367a` | 第二分類器 D（128x64）（重訓），半邊 1、seed 1 |
| `weights/hotspot_branch/retrain_D1s2_full.pt` | 55.70 MB | `0ec5efa29302fc16478fd9e53c4721437c0a927767900f156abefeaaf54829e3` | 第二分類器 D（128x64）（重訓），半邊 1、seed 2 |
| `weights/ranking/nnpu_PU15_s0.pt` | 111.37 MB | `7e527786a836fca11e9eb55359ffa0a8fa60286cdff58ac58c026a8864f0886d` | nnPU（PU15，FUSE 訊號之一）；seed 0 |
| `weights/ranking/nnpu_PU15_s1.pt` | 111.37 MB | `83af604e89d221cfe79677f04055acba9a0e2c16fd83bf65d0b3a90577115f0c` | nnPU（PU15，FUSE 訊號之一）；seed 1 |
| `weights/ranking/rect_RECT_s0.pt` | 111.37 MB | `2d789d5495f0771134080be730f15e36eb75bf0483b7c0311a2630d7dbbf9eb6` | RECT（透視攤平 crop，FUSE 訊號之一）；seed 0 |
| `weights/ranking/rect_RECT_s1.pt` | 111.37 MB | `79021a19563a5c4eb5fe7b44d2c116fbf3706ebaffb8cec57ab482e60e2e5109` | RECT（透視攤平 crop，FUSE 訊號之一）；seed 1 |

## 小檔案（依資料夾彙整）

| 資料夾 | 檔數 | 合計大小 | 說明 |
|---|---|---|---|
| `assets/baseline/` | 1 | 0.04 MB | 灰階圖 obb 判 hotspot 的候選 |
| `assets/derived/` | 2 | 0.09 MB | IR 影像分組（是否密集灰階） |
| `assets/public_dependent/` | 3 | 0.03 MB | 要刪掉的 540 個偽色 hotspot（由 Public 提交擬合） |
| `assets/public_dependent/groups/` | 5 | 0.02 MB | 依 Public 讀值改回 panel 的 12 框 |
| `assets/ranking/` | 7 | 0.62 MB | 歷史提交矩陣的逐列中繼資料 |
| `assets/ranking/palette/` | 1 | 0.01 MB | 偽色調色盤 LUT |
| `assets/raw_detections/` | 1 | 0.11 MB | EO crack 偵測器的原始遮罩輪廓與信心（imgsz 1280，conf>=0.05） |
| `assets/raw_detections/crack_detector_labels/` | 696 | 1.98 MB | 主辦單位提供的 baseline 偵測權重對測試 EO 的輸出（YOLO txt；最終檔無 crack 物件來自它） |
| `assets/reference/` | 3 | 0.08 MB | IR 測試影像是否偽色（只用於 manifest 統計） |
