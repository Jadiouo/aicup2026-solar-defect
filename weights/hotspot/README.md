# weights/hotspot：hotspot 排序用的分類模型權重（103 個 `.pt`）

這些權重對應最終提交檔 `sub123_dcaColor12` 的 hotspot 選取用到的各個排序訊號。**重訓**的檔案是在 Modal T4 上用原訓練程式重新訓練後的權重（原流程只保存了分數，沒有保存權重）；**原始**的檔案與原檔位元組相同。
逐檔 sha256 在同資料夾的 `SHA256SUMS`（`sha256sum -c SHA256SUMS` 可核對）。訓練程式與超參數在 `training/hotspot_classifiers/`（`README.md`）。

## 分類

| 類 | 前綴 | 個數 | 說明 | 推論入口 |
|---|---|---|---|---|
| A 原始 | `orig_` | 4 | cnn_em 的初始化（M0、M1）與上下文 CNN（ctx_i_s0、s1） | `ranking/infer_scores.py --family ctx` |
| B 重訓 | `retrain_cls_` | 14 | 七成員分類器（b、c、d、cnx112、dino、dinob、vits 各 2 個 seed） | `--family cls7` |
| C 重訓 | `retrain_cnnem_` | 80 | cnn_em：base 20、softclean 30、S3 30（各為 變體 × seed × 5 折） | `--family cnnem` |
| D 重訓 | `retrain_f2a_` | 5 | F2A_full seed 0–4；**不在最終檔的選取鏈上**，只供探針 sub86b；不在入口 (b) 的推論範圍 | 無 |

另有 nnPU（PU15）與 RECT 共 4 個權重在 `weights/ranking/`（`--family fuse`）。

## 與原分數的差異（事實）

- 七成員（B 類）重訓的 test logits 與原檔逐位元相同；但在不同 GPU／torch 版本上推論（FP16 autocast）會有 1e-3 量級的浮點差，rank 平均集成的 top909 可能差 1–2 個。實測見 `README.md` 第 6 節。
- cnn_em 的 base、softclean 重訓與原分數的差異小（Spearman ≥ 0.9999）；S3 組（ConvNeXt-S）有明顯差異（逐節點 Spearman 約 0.97，聚合後 cnn_em 的 top1000 約有 5% 不重疊）。
- 載入方式：`{"state_dict": fp16, "meta": {...}}`（`orig_*` 是純 `state_dict`）；載入時先 `v.float()` 再 `load_state_dict`。`meta` 內有 arch、kwargs、seed、fold、輸入尺寸。

## 逐檔清單（103 個）

| 檔名 | 類 | 用途 | 大小 | sha256 |
|---|---|---|---|---|
| `orig_M0_s0.pt` | A 原始 | cnn_em 的初始化權重（M0＝crop 拉伸、M1＝整圖正規化，convnext_tiny 9 頭）；不直接用於推論，重訓 cnn_em 時當 init | 111.4 MB | `ce53d88536958eac86cf06d33ea1386d688ed721bdc03bb825bfeac56816dc8b` |
| `orig_M1_s0.pt` | A 原始 | cnn_em 的初始化權重（M0＝crop 拉伸、M1＝整圖正規化，convnext_tiny 9 頭）；不直接用於推論，重訓 cnn_em 時當 init | 111.4 MB | `0bbc5933c04db8ca468c41c1d8136030a9ceea8136c95a40161bd4372306fc91` |
| `orig_ctx_i_s0.pt` | A 原始 | 上下文 CNN（4 通道：灰階 crop＋鄰居遮罩；convnext_tiny 9 頭）；入口 (b) 階段 2 的 context_cnn 分數；原始權重，位元組與原檔相同 | 111.4 MB | `dcd7e64237abfecedce23397735e44bbe0c4fc5214efc331a0e50ad40f6d927b` |
| `orig_ctx_i_s1.pt` | A 原始 | 上下文 CNN（4 通道：灰階 crop＋鄰居遮罩；convnext_tiny 9 頭）；入口 (b) 階段 2 的 context_cnn 分數；原始權重，位元組與原檔相同 | 111.4 MB | `d4e1b7f32e7a8641357df75e6562c32ebc40099fc6241ed49933ab90bc89d178` |
| `retrain_cls_b_s0.pt` | B 重訓 | 七成員集成之一（ConvNeXt-T，crop p1–p99 拉伸），seed 0；輸出 test logits，進 hotspot_ensemble_scores.csv | 55.7 MB | `37ad87c19bf457554f88007d19cfba207d10c60979d1e50d718e2bf901f8ae04` |
| `retrain_cls_b_s1.pt` | B 重訓 | 七成員集成之一（ConvNeXt-T，crop p1–p99 拉伸），seed 1；輸出 test logits，進 hotspot_ensemble_scores.csv | 55.7 MB | `1f46b7448c7a7d3effd961bad755cb5c092b67e84130b5b2adb26845731e0c32` |
| `retrain_cls_c_s0.pt` | B 重訓 | 七成員集成之一（ConvNeXt-T，加偽色往返增強），seed 0；輸出 test logits，進 hotspot_ensemble_scores.csv | 55.7 MB | `84da1f68ddccab7c100a00fc711226396eaa1c18752f35c6a7c9bffce08ba3b0` |
| `retrain_cls_c_s1.pt` | B 重訓 | 七成員集成之一（ConvNeXt-T，加偽色往返增強），seed 1；輸出 test logits，進 hotspot_ensemble_scores.csv | 55.7 MB | `1ef8085fedf43f7d15a925d67efa1156cee0d325994de90c3e484f352ea28a04` |
| `retrain_cls_cnx112_s0.pt` | B 重訓 | 七成員集成之一（ConvNeXt 112 輸入），seed 0；輸出 test logits，進 hotspot_ensemble_scores.csv | 55.7 MB | `a0b4ba80d5949532ba175a0171993cf5894702877881045f125e76446bf5a14a` |
| `retrain_cls_cnx112_s1.pt` | B 重訓 | 七成員集成之一（ConvNeXt 112 輸入），seed 1；輸出 test logits，進 hotspot_ensemble_scores.csv | 55.7 MB | `80b86cb2b1e6f62828e6dccbf8dc85c925f5717f7e0769554d3db09fa8b523e5` |
| `retrain_cls_d_s0.pt` | B 重訓 | 七成員集成之一（b 加 test 偽標籤微調），seed 0；輸出 test logits，進 hotspot_ensemble_scores.csv | 55.7 MB | `cf01a15b21c2f1cf3d1163cce43d05c0a5a2633f93ed9fc013f42a691cf9f7c1` |
| `retrain_cls_d_s1.pt` | B 重訓 | 七成員集成之一（b 加 test 偽標籤微調），seed 1；輸出 test logits，進 hotspot_ensemble_scores.csv | 55.7 MB | `e7bfe6c786590c0ff59328cc35207e3b6290f2a85bad07ef37a54fb0688be8a4` |
| `retrain_cls_dino_s0.pt` | B 重訓 | 七成員集成之一（DINOv2 ViT-S（154）），seed 0；輸出 test logits，進 hotspot_ensemble_scores.csv | 43.2 MB | `b11a50aa237e6e5ee823a77f818742d888522a09d91338f24d58ab16ee0bce89` |
| `retrain_cls_dino_s1.pt` | B 重訓 | 七成員集成之一（DINOv2 ViT-S（154）），seed 1；輸出 test logits，進 hotspot_ensemble_scores.csv | 43.2 MB | `5fe53b6290979feefe69c03f21238c2941ed8bfdcff0a904da220cfb4e6274ef` |
| `retrain_cls_dinob_s0.pt` | B 重訓 | 七成員集成之一（DINOv2 ViT-B（154）），seed 0；輸出 test logits，進 hotspot_ensemble_scores.csv | 171.3 MB | `09efc41a93af50b951ed4ac9e32123f7a29150fb91043b248ee77b69183cfd45` |
| `retrain_cls_dinob_s1.pt` | B 重訓 | 七成員集成之一（DINOv2 ViT-B（154）），seed 1；輸出 test logits，進 hotspot_ensemble_scores.csv | 171.3 MB | `75d170f1c035983a4bf72832ef957a7b93e8225eb3ed9ff0448821c250359054` |
| `retrain_cls_vits_s0.pt` | B 重訓 | 七成員集成之一（ViT-S/16（160）），seed 0；輸出 test logits，進 hotspot_ensemble_scores.csv | 43.3 MB | `62c32443ba0c57a0182fe4092d981a07c3b4f714a5bce74fe2b5c3c509577e69` |
| `retrain_cls_vits_s1.pt` | B 重訓 | 七成員集成之一（ViT-S/16（160）），seed 1；輸出 test logits，進 hotspot_ensemble_scores.csv | 43.3 MB | `70e6457ba906e3dac4edd6382cbd79460899c94dc52251779e38c73e1ea59102` |
| `retrain_cnnem_S3_small_crop_in_s0_f0.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_crop_in、seed 0、第 0 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `9074dde81626ab8275df20f6648a83530e058099b4380c8b9e3692d3d62a0e33` |
| `retrain_cnnem_S3_small_crop_in_s0_f1.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_crop_in、seed 0、第 1 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `b96a5b9bf03057aed2731535b166cf7c1ae052294923da06f8d6de404a691133` |
| `retrain_cnnem_S3_small_crop_in_s0_f2.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_crop_in、seed 0、第 2 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `1698aa69656f9901eaf7a12b0f38b9d01999f012b0fed667110f0ea1776cbe0a` |
| `retrain_cnnem_S3_small_crop_in_s0_f3.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_crop_in、seed 0、第 3 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `42aac70a8ff9a30aa2f403ab2a53423b9775a57a00c5af8bf9087707accf84fb` |
| `retrain_cnnem_S3_small_crop_in_s0_f4.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_crop_in、seed 0、第 4 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `926ffc05d7042dfdbaa8365cb1c12bb17e2ca3547f3ffbbf4a04634187198aec` |
| `retrain_cnnem_S3_small_crop_in_s1_f0.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_crop_in、seed 1、第 0 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `9f2f5622a8a8e7f894484ce40137a97faeb76d82ccba88a668f7cee63fede907` |
| `retrain_cnnem_S3_small_crop_in_s1_f1.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_crop_in、seed 1、第 1 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `46cec61c986c99d078b6f7d8247951154f7e55803a2ff761f289bb0f49fd3057` |
| `retrain_cnnem_S3_small_crop_in_s1_f2.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_crop_in、seed 1、第 2 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `995f024788f7fd1ab95f22ab924bbd6778bcff2e5ef1466e3d17b9d3b0f3a26f` |
| `retrain_cnnem_S3_small_crop_in_s1_f3.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_crop_in、seed 1、第 3 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `fd68f098a515581a1f7b97e860e4a83edbcec6cb306755f2417b2b54b55e9859` |
| `retrain_cnnem_S3_small_crop_in_s1_f4.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_crop_in、seed 1、第 4 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `f66567fcbadd97cdf4a3ddd8da02422bdaae88a5545d3fcf619203e23acc42c8` |
| `retrain_cnnem_S3_small_crop_in_s2_f0.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_crop_in、seed 2、第 0 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `dc80ae7238bcbb73dd48369eccb3c816f3216cb4f75e36b306a6be261e79631b` |
| `retrain_cnnem_S3_small_crop_in_s2_f1.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_crop_in、seed 2、第 1 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `2aefdc4ca2e560adc5dd359b5c4d6133a09b7f438c7da5bf51ecf4a0391f2b83` |
| `retrain_cnnem_S3_small_crop_in_s2_f2.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_crop_in、seed 2、第 2 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `4ad932c97046c96842ae68c2d3df3d1069e35dff8dde9c1a6087cb0287b20464` |
| `retrain_cnnem_S3_small_crop_in_s2_f3.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_crop_in、seed 2、第 3 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `1ed11c18c2a23cf044332ad0d8cbe0700bbd002d4328a2719561df7607de37d6` |
| `retrain_cnnem_S3_small_crop_in_s2_f4.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_crop_in、seed 2、第 4 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `9ba49fb161499669b7a2b9fd86efdbd1f39c87c675813d913ad5914a7fd58350` |
| `retrain_cnnem_S3_small_img_in_s0_f0.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_img_in、seed 0、第 0 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `4e950c2809f58ef4616218cb613ebd2f91dad5a90bdabf4a677dc80b1858e126` |
| `retrain_cnnem_S3_small_img_in_s0_f1.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_img_in、seed 0、第 1 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `123cd2e5a9f1662de1e86f53dc501852ee7d1d6a5b40ca483a4c1b7630633040` |
| `retrain_cnnem_S3_small_img_in_s0_f2.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_img_in、seed 0、第 2 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `0085ceba1a2505be028c70bb62b98f8903b7594202b32f1d45e8c9b72842c52a` |
| `retrain_cnnem_S3_small_img_in_s0_f3.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_img_in、seed 0、第 3 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `e7f58b7912aadf026dc85084c49e7f1cd6a2cacec793e91db2188885fd466a18` |
| `retrain_cnnem_S3_small_img_in_s0_f4.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_img_in、seed 0、第 4 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `4ee00de30a032cb83c748c4a7392d3368c245a77cadb7a2114bdff47b5ca1ac3` |
| `retrain_cnnem_S3_small_img_in_s1_f0.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_img_in、seed 1、第 0 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `7223f2be429353edae2b1dbb87c200ab384fd592c86e70ceaa83b04f2a104f34` |
| `retrain_cnnem_S3_small_img_in_s1_f1.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_img_in、seed 1、第 1 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `b1a1dc1057e1a0c4636cc1ba4643977d54f492d63e971317ed97a19db5cef7bb` |
| `retrain_cnnem_S3_small_img_in_s1_f2.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_img_in、seed 1、第 2 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `bf287213958ed19774d8984b77afc7ac9a65f61e42c389352202a5abc281dda8` |
| `retrain_cnnem_S3_small_img_in_s1_f3.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_img_in、seed 1、第 3 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `6638906013af7cf5a14ce4f1d033b278ed3ba0f60c6060e2153b889ca2530f13` |
| `retrain_cnnem_S3_small_img_in_s1_f4.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_img_in、seed 1、第 4 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `4c4968cb011de4ebb2498a4075a1c6777a251a2c33dccf093ae71fa8ca5c8e1f` |
| `retrain_cnnem_S3_small_img_in_s2_f0.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_img_in、seed 2、第 0 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `6d9aa9845fc962d2e5008b383cc87bc69555a3e1130362c5f12c85fd5cad433d` |
| `retrain_cnnem_S3_small_img_in_s2_f1.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_img_in、seed 2、第 1 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `346430bdfdf3f0ab146197dbdf30b881939c786a6991985e078f9079c4f2b775` |
| `retrain_cnnem_S3_small_img_in_s2_f2.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_img_in、seed 2、第 2 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `c2caf200c744af4305a854821a3cf39e260e9064d7d3c69f8c0fc712d1abd435` |
| `retrain_cnnem_S3_small_img_in_s2_f3.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_img_in、seed 2、第 3 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `30a3ff5fb0b1f0b6dbf103ffc448a9c24bd294e53ec4891676474e3f45b22118` |
| `retrain_cnnem_S3_small_img_in_s2_f4.pt` | C 重訓 | cnn_em S3 組（ConvNeXt-S）：變體 small_img_in、seed 2、第 4 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 99.0 MB | `de3d37996b8b23e4c75e71fb22382b5e789e8ecad5dcf2a69c2f6493fd3b8f49` |
| `retrain_cnnem_base_crop_m0_s0_f0.pt` | C 重訓 | cnn_em base 組：變體 crop_m0、seed 0、第 0 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `b97e54c293a6a3e7b40568a212d3306b303922ae46b4bf75005630b31743aa94` |
| `retrain_cnnem_base_crop_m0_s0_f1.pt` | C 重訓 | cnn_em base 組：變體 crop_m0、seed 0、第 1 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `07ff8606c00cf8a0af4925f7d11ce8b9709d0f91c836b48b69e8352e30d892e9` |
| `retrain_cnnem_base_crop_m0_s0_f2.pt` | C 重訓 | cnn_em base 組：變體 crop_m0、seed 0、第 2 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `3e4a534e8effc141cbaffbce50448a28de77ea353dfd3d038865b1753a5dee93` |
| `retrain_cnnem_base_crop_m0_s0_f3.pt` | C 重訓 | cnn_em base 組：變體 crop_m0、seed 0、第 3 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `4baeb263179bd6139464d31d20d8b0f4119d87a6e6ff6672874153ad69b84e7e` |
| `retrain_cnnem_base_crop_m0_s0_f4.pt` | C 重訓 | cnn_em base 組：變體 crop_m0、seed 0、第 4 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `b1441708b0dea02551bf8aa4327e0bee789fd75c8c6f7a77cc38e42596ac0184` |
| `retrain_cnnem_base_crop_m0_s1_f0.pt` | C 重訓 | cnn_em base 組：變體 crop_m0、seed 1、第 0 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `2e6948af396ec21117e56c46857d667ba3d2311d5aad8789ab646b2c656f862c` |
| `retrain_cnnem_base_crop_m0_s1_f1.pt` | C 重訓 | cnn_em base 組：變體 crop_m0、seed 1、第 1 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `395a90c80cce995d911fc73458ee5853c533946529e29981e3b21f206ed4584f` |
| `retrain_cnnem_base_crop_m0_s1_f2.pt` | C 重訓 | cnn_em base 組：變體 crop_m0、seed 1、第 2 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `1d39ca22c1876844fcb90476009f0fd15b412eaee643ac088ed5d937312e6894` |
| `retrain_cnnem_base_crop_m0_s1_f3.pt` | C 重訓 | cnn_em base 組：變體 crop_m0、seed 1、第 3 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `93e82f583aae7fd7ea6523abc27b1212f51ebb829ca05027401b20f651551e25` |
| `retrain_cnnem_base_crop_m0_s1_f4.pt` | C 重訓 | cnn_em base 組：變體 crop_m0、seed 1、第 4 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `282ce2229a5bb6e2cfc4cdcbe3c6eb3ed85e209d3e8021d8c07998bc7523d671` |
| `retrain_cnnem_base_img_m1_s0_f0.pt` | C 重訓 | cnn_em base 組：變體 img_m1、seed 0、第 0 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `d37c29604557cfa3b7b7ecf005e2cabc63db8b554f7d1429fe5afcbb9eac88ce` |
| `retrain_cnnem_base_img_m1_s0_f1.pt` | C 重訓 | cnn_em base 組：變體 img_m1、seed 0、第 1 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `ef24d1a3c4bab15b48f47d26bec7d7f121bccd8bacde8a80db3ccf4c694371da` |
| `retrain_cnnem_base_img_m1_s0_f2.pt` | C 重訓 | cnn_em base 組：變體 img_m1、seed 0、第 2 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `31a0c1c9249be9c2dfc179fe2e8b213e3aef241fe883f6d4dc670822bc93681a` |
| `retrain_cnnem_base_img_m1_s0_f3.pt` | C 重訓 | cnn_em base 組：變體 img_m1、seed 0、第 3 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `a7e338c3d98557900f5e06e1a92228111f5e9440451d8de43ad6767668576c1b` |
| `retrain_cnnem_base_img_m1_s0_f4.pt` | C 重訓 | cnn_em base 組：變體 img_m1、seed 0、第 4 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `e03819810af1fe934333a066027fe28d5614d4595e857845aa1c6301d37c4c9e` |
| `retrain_cnnem_base_img_m1_s1_f0.pt` | C 重訓 | cnn_em base 組：變體 img_m1、seed 1、第 0 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `5eea58d367126255118203d55d41cd589e8b2dd268048402cd2818d71c9d4c00` |
| `retrain_cnnem_base_img_m1_s1_f1.pt` | C 重訓 | cnn_em base 組：變體 img_m1、seed 1、第 1 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `4032735c955a81e0fe903cdd4aa9e7b3acac7c1a93ba68f426f3ea657080dde6` |
| `retrain_cnnem_base_img_m1_s1_f2.pt` | C 重訓 | cnn_em base 組：變體 img_m1、seed 1、第 2 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `0d0c03be4794bbc7a852d39389dbe908ad17be3f3bce9c418200641ba93ca008` |
| `retrain_cnnem_base_img_m1_s1_f3.pt` | C 重訓 | cnn_em base 組：變體 img_m1、seed 1、第 3 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `e44a8fb7e69faeea9087f8f3e2302852d119b6617a556905bacaba02d579ce6b` |
| `retrain_cnnem_base_img_m1_s1_f4.pt` | C 重訓 | cnn_em base 組：變體 img_m1、seed 1、第 4 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `ca9604d5a5ddd1fff927ba11bfb91ce43e73add89067aa4b767b2e85b90a673e` |
| `retrain_cnnem_softclean_crop_m0_s0_f0.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 crop_m0、seed 0、第 0 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `1a0e08a5e7cfe97f8d140eb945615858bc007dd32ddf0d8e0fe2b1c537f699f8` |
| `retrain_cnnem_softclean_crop_m0_s0_f1.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 crop_m0、seed 0、第 1 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `ef65e35688dacf42a030a3d932cf20f03e482a7fb3a23eb59aafa9f155fa5758` |
| `retrain_cnnem_softclean_crop_m0_s0_f2.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 crop_m0、seed 0、第 2 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `9e79914a9d53aab209e14580af967d4c560494aae1592b8ab5baad7f98539023` |
| `retrain_cnnem_softclean_crop_m0_s0_f3.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 crop_m0、seed 0、第 3 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `7028ab06bb1f7b2e3ede6d48339bab67a3b3652f632faa96e85f0efafd9d5645` |
| `retrain_cnnem_softclean_crop_m0_s0_f4.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 crop_m0、seed 0、第 4 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `8324a4f2bc826c777c944df4a501e92c1a5038081530f717d8a6209cc20ad9b4` |
| `retrain_cnnem_softclean_crop_m0_s1_f0.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 crop_m0、seed 1、第 0 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `70cc4643feb05c979ffc618b21525c519e1fc28ab3ac9916de49155b74aab663` |
| `retrain_cnnem_softclean_crop_m0_s1_f1.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 crop_m0、seed 1、第 1 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `6fa3e2e311d7a3f95d789620d70b24b5b32a880346d6d528ebde03b49dc34431` |
| `retrain_cnnem_softclean_crop_m0_s1_f2.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 crop_m0、seed 1、第 2 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `ee47cba905007515e597ed1182ddd708248c0b9d46e925599a592bd1112a0944` |
| `retrain_cnnem_softclean_crop_m0_s1_f3.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 crop_m0、seed 1、第 3 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `b4d4a2021f56b759758951bfb31e45a33df4f0f6ac953012bceb9579c495c1df` |
| `retrain_cnnem_softclean_crop_m0_s1_f4.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 crop_m0、seed 1、第 4 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `2e7fb775de53788c8e99ccc488ad3b2ccf80ccd97854cc6d30d0641a1a59003f` |
| `retrain_cnnem_softclean_crop_m0_s2_f0.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 crop_m0、seed 2、第 0 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `2091b54f045debcaade5e958ab1f4d7e0606aefdc94c33ca33034c7cb5f5fc49` |
| `retrain_cnnem_softclean_crop_m0_s2_f1.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 crop_m0、seed 2、第 1 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `1468955c7df59f2ee5d32209db5a69d5458478c940caca8d0e86ba17737b9f30` |
| `retrain_cnnem_softclean_crop_m0_s2_f2.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 crop_m0、seed 2、第 2 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `0320d786c83d02a7882b93f8c993d61d44eef516fb26756ee43979b716df1e13` |
| `retrain_cnnem_softclean_crop_m0_s2_f3.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 crop_m0、seed 2、第 3 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `55c8defbd282b87e856f4f6e8e969b7c15fe514f2fdb92bba2db083536ed2c3a` |
| `retrain_cnnem_softclean_crop_m0_s2_f4.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 crop_m0、seed 2、第 4 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `f3e975666414e9620df55ee97b2716049b23be791e635a90fc5c754be9d08d8b` |
| `retrain_cnnem_softclean_img_m1_s0_f0.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 img_m1、seed 0、第 0 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `4257ab50bd863e0519a274387bb33e2bfcdf5be94390e19cae3d1d8b49346bc3` |
| `retrain_cnnem_softclean_img_m1_s0_f1.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 img_m1、seed 0、第 1 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `fa0c50a3313421e6114e815ef67bd429f180e283f446798cbcd46351b72a7892` |
| `retrain_cnnem_softclean_img_m1_s0_f2.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 img_m1、seed 0、第 2 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `9f8f61b91b7ec74f5048bb33ff7ca021545586aea8c28eee65efb249d39d6204` |
| `retrain_cnnem_softclean_img_m1_s0_f3.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 img_m1、seed 0、第 3 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `4737c3234d99ea92c09fd59707b924859ffb90dc9cfe63565fdb39715423c65a` |
| `retrain_cnnem_softclean_img_m1_s0_f4.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 img_m1、seed 0、第 4 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `963d9db787a772b1278678e364db2a007b6e47ff2875dbbca6371aa0d32a2228` |
| `retrain_cnnem_softclean_img_m1_s1_f0.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 img_m1、seed 1、第 0 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `5b5ac99172c3373540fed7d53bfde1f098528b49d1bc1370f0973344fdd20b0f` |
| `retrain_cnnem_softclean_img_m1_s1_f1.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 img_m1、seed 1、第 1 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `ba8a6be58971fe972162f0e61c71f57d3b5b5a0ac872c63e79290460d91dada2` |
| `retrain_cnnem_softclean_img_m1_s1_f2.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 img_m1、seed 1、第 2 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `7aafc3468ad8b74e51383329aadb944a5be1d4738fb89289c38105a6961300d0` |
| `retrain_cnnem_softclean_img_m1_s1_f3.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 img_m1、seed 1、第 3 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `00431c166b6888f0d79024780f7fe1cc344f700921226d58930e2eadfdc50514` |
| `retrain_cnnem_softclean_img_m1_s1_f4.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 img_m1、seed 1、第 4 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `6f744d7919683ad2b143b5e8772fae2a3f594c19fac402c454f79f31709b92d8` |
| `retrain_cnnem_softclean_img_m1_s2_f0.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 img_m1、seed 2、第 0 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `fa9a77248ca57d709ae8310e569d8fdb6821ce38cde116bbb184d86153862ae8` |
| `retrain_cnnem_softclean_img_m1_s2_f1.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 img_m1、seed 2、第 1 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `496ab3bb86ae24e852be28863d96003f139af4ff3597b1538d183db6bc116f08` |
| `retrain_cnnem_softclean_img_m1_s2_f2.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 img_m1、seed 2、第 2 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `2cd4fbc4a8b1eaa00ee8f1a2f8abbcde8f74923b7d638862c95c81e6580130f4` |
| `retrain_cnnem_softclean_img_m1_s2_f3.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 img_m1、seed 2、第 3 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `744c2562744410bcac5f39e244f7604a842956515ab0a898fea9dd8780035556` |
| `retrain_cnnem_softclean_img_m1_s2_f4.pt` | C 重訓 | cnn_em softclean 組（只用偽色影像的軟標籤）：變體 img_m1、seed 2、第 4 折（5 折交叉擬合，有偽標籤的節點取其 held-out 折） | 55.7 MB | `ad7906d5f2674539f9ddb059cff45572587201c83cbf138d4f56a286dfd5c144` |
| `retrain_f2a_F2A_full_s0.pt` | D 重訓 | F2A_full（convnext_tiny 9 頭）；不在最終檔的選取鏈上（只供探針 sub86b），補存 | 55.7 MB | `dc7dbc54503f2d114f568592b8319e1716ba70170c599525d077638b3bff40a8` |
| `retrain_f2a_F2A_full_s1.pt` | D 重訓 | F2A_full（convnext_tiny 9 頭）；不在最終檔的選取鏈上（只供探針 sub86b），補存 | 55.7 MB | `e67f311032dcc20af428a5135824511f56cffdc268de0837ac98bfeb243e34de` |
| `retrain_f2a_F2A_full_s2.pt` | D 重訓 | F2A_full（convnext_tiny 9 頭）；不在最終檔的選取鏈上（只供探針 sub86b），補存 | 55.7 MB | `17ffca8e22f8fac543b1541886766aeac7bd5bc75038ff126d78a29e8377fa9c` |
| `retrain_f2a_F2A_full_s3.pt` | D 重訓 | F2A_full（convnext_tiny 9 頭）；不在最終檔的選取鏈上（只供探針 sub86b），補存 | 55.7 MB | `e316821e61286eb390cbef8026bd9121042c59cfde8ed8acc1c14de4a1dd17d6` |
| `retrain_f2a_F2A_full_s4.pt` | D 重訓 | F2A_full（convnext_tiny 9 頭）；不在最終檔的選取鏈上（只供探針 sub86b），補存 | 55.7 MB | `54d6542b2d4948e43596b87a0b21d0de02f048f0bb980c8c7e45e6260b4b8f01` |
