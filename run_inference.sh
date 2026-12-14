#!/usr/bin/env bash
# 從權重重新推論測試影像，再串後處理，最後與正式提交檔比較差異。需要 GPU（Colab T4 以上）。
#
#   bash run_inference.sh            # 全部階段
#   bash run_inference.sh detect     # 只做階段 1（偵測）
#   bash run_inference.sh score      # 只做階段 2（hotspot 分數）
#   bash run_inference.sh build      # 只做階段 3、4（疊加檢視、後處理、比較）
#
# 階段 1：偵測（EO／IR 模組偵測器五組設定、偽色 IR 還原、crack 偵測器、EO 幾何模型）-> work/infer/raw/
# 階段 2：hotspot 排序分數（七成員分類器、上下文 CNN、cnn_em、nnPU、RECT；權重在 weights/hotspot、weights/ranking）-> work/infer/scores/、work/infer/ranking/
# 階段 3：建立疊加檢視 work/infer/pkg_view（assets 中對應的檔案換成重新推論的輸出），在裡面跑 final/build_submission.py --no-verify
# 階段 4：final/compare_with_official.py 輸出與正式提交檔的差異統計 -> work/infer/compare_with_official.json
#
# 重要：GPU 推論不保證與提交所用的原始偵測逐位元相同（FP16、不同卡、不同環境），所以最終檔通常不會是 b6cd8eb039aec301...；
# 差異統計會寫在 work/infer/compare_with_official.json。要逐位元重現最終檔，請用 python final/build_submission.py（入口 a）。
# 此外，後處理有一批「依 Public 成績決定的物件名單」（README 的「Public 分數的依賴」一節）寫死在 assets/public_dependent 與腳本內，
# 物件序號依原本的偵測結果編排；重新推論後框數若不同，這些步驟可能對不上或改到不同的框，腳本會在對不上時報錯停止。
set -euo pipefail
cd "$(dirname "$0")"
STAGE="${1:-all}"
PY="${PYTHON:-python}"
RAW=work/infer/raw
mkdir -p "$RAW"/{baseline,ir_pseudocolor_restored,multiscale,polygon_average} work/infer/scores work/infer/ranking
# 量測：每個模型的推論秒數與 GPU 峰值記憶體累加寫到 $TIMING（common/gpu_timing.py）。
# 冒煙測試：LIMIT=8 bash run_inference.sh detect 只推論前 8 張（輸出與完整跑不同，不要拿去串後處理）。
TIMING="${TIMING:-work/infer/timing.json}"
EX=(--timing-json "$TIMING")
[ -n "${LIMIT:-}" ] && EX+=(--limit "$LIMIT")

want() { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }

if want detect; then
  echo "== 階段 1：偵測"
  # (a) baseline：測試集 EO／IR 原圖直接推論（EO obb／seg 1280，IR obb／seg 960）
  for MT in "EO obb 1280 eo_panel_obb_1280" "EO seg 1280 eo_panel_seg_1280" "IR obb 960 ir_panel_obb_960" "IR seg 960 ir_panel_seg_960"; do
    set -- $MT
    $PY detection/infer_raw_detections.py --modality "$1" --task "$2" --imgsz "$3" --weights "weights/detection/$4.pt" --half \
        --out "$RAW/baseline/raw_test_$1_$2.json" "${EX[@]}"
  done
  # (b) 偽色 IR（200 張）還原成灰階後以 imgsz 960 推論
  for TASK in seg obb; do
    $PY detection/infer_raw_detections.py --modality IR --task $TASK --imgsz 960 --weights "weights/detection/ir_panel_${TASK}_960.pt" \
        --restore-pseudocolor --only-pseudocolor --device cpu --out "$RAW/ir_pseudocolor_restored/raw_IR_${TASK}_norm.json" "${EX[@]}"
  done
  # (c) multiscale：EO 3 組、IR 6 組（IR 一律先還原偽色；seg 帶次像素輪廓）
  $PY detection/infer_raw_detections.py --modality EO --task obb --imgsz 1280 --weights weights/detection/eo_panel_obb_1280.pt --half --out "$RAW/multiscale/test_EO_obb_1280.json" "${EX[@]}"
  $PY detection/infer_raw_detections.py --modality EO --task seg --imgsz 1280 --weights weights/detection/eo_panel_seg_1280.pt --half --with-contour --out "$RAW/multiscale/test_EO_seg_1280.json" "${EX[@]}"
  $PY detection/infer_raw_detections.py --modality EO --task seg --imgsz 1536 --weights weights/detection/eo_panel_seg_1280.pt --half --with-contour --out "$RAW/multiscale/test_EO_seg_1536.json" "${EX[@]}"
  for SZ in 640 960 1280; do
    $PY detection/infer_raw_detections.py --modality IR --task obb --imgsz $SZ --weights "weights/detection/ir_panel_obb_$SZ.pt" --restore-pseudocolor --half --out "$RAW/multiscale/test_IR_obb_$SZ.json" "${EX[@]}"
    $PY detection/infer_raw_detections.py --modality IR --task seg --imgsz $SZ --weights "weights/detection/ir_panel_seg_$SZ.pt" --restore-pseudocolor --half --with-contour --out "$RAW/multiscale/test_IR_seg_$SZ.json" "${EX[@]}"
  done
  # (d) polygon_average：低信心門檻 0.05
  $PY detection/infer_raw_detections.py --modality EO --task seg --imgsz 1280 --weights weights/detection/eo_panel_seg_1280.pt --half --conf 0.05 --out "$RAW/polygon_average/raw_test_EO_seg.json" "${EX[@]}"
  $PY detection/infer_raw_detections.py --modality IR --task obb --imgsz 960 --weights weights/detection/ir_panel_obb_960.pt --restore-pseudocolor --half --conf 0.05 --out "$RAW/polygon_average/raw_test_IR_obb.json" "${EX[@]}"
  # (e) crack 偵測器（imgsz 1280）與 EO 幾何模型（imgsz 1920）
  $PY detection/crack/infer_crack.py --weights weights/detection/eo_crack_seg.pt --imgsz 1280 --half --out "$RAW/crack_raw_1280.json" "${EX[@]}"
  $PY detection/geometry/infer_geometry.py --weights weights/detection/eo_geometry_seg.pt --half --out "$RAW/geometry_eo_raw.json" "${EX[@]}"
fi

if want score; then
  echo "== 階段 2：hotspot 排序分數"
  # 分數表的節點順序要和 assets/scores/ 一致，所以 crop 用「正式」的多邊形（sub03_hs_C、sub48_best）切，不用階段 1 重新推論的偵測。
  # 這兩個檔在入口 (a) 的後處理鏈 s02、s12 產生（約 4 分鐘、CPU）；work/chain/ 已有就沿用。
  [ -f work/chain/sub48_best.json ] && [ -f work/chain/sub03_hs_C.json ] || $PY final/build_submission.py --to s12
  RK=work/ranking
  [ -f "$RK/crop_pack/test_crop.npy" ] || $PY ranking/cnn/build_crop_pack.py test --polys work/chain/sub48_best.json
  [ -f "$RK/ctx_pack/test_ctx.npy" ]   || $PY ranking/cnn/build_ctx_pack.py test --polys work/chain/sub48_best.json --crop-pack "$RK/crop_pack"
  [ -f "$RK/rect_pack/test_rect.npy" ] || $PY ranking/fuse/build_rect_pack.py test --pack "$RK/crop_pack" --polys work/chain/sub48_best.json
  # 七成員分類器 14 個、上下文 CNN 2 個、cnn_em 80 個、nnPU／RECT 4 個；寫 work/infer/scores/、work/infer/ranking/（與 assets 同結構，階段 3 逐檔取代）
  $PY ranking/infer_scores.py --family all --polys-cls work/chain/sub03_hs_C.json --timing-json "${TIMING_SCORES:-work/infer/timing_scores.json}" ${LIMIT:+--limit "$LIMIT"}
  # cnn_em 80 個的原始分數只做比對（聚合成 nodes_cnn*.parquet 的欄位含多個衍生欄，不覆寫 assets）
  [ -n "${LIMIT:-}" ] || $PY ranking/compare_cnnem_raw.py work/infer/scores_raw/cnnem_raw assets/scores "$RK/crop_pack/test_meta.parquet" work/infer/cnnem_compare.csv
fi

if want build; then
  echo "== 階段 3：疊加檢視與後處理"
  OV=()
  for f in baseline ir_pseudocolor_restored multiscale polygon_average; do
    [ -d "$RAW/$f" ] && OV+=(--override "assets/raw_detections/$f=$RAW/$f")
  done
  [ -f "$RAW/crack_raw_1280.json" ] && OV+=(--override "assets/raw_detections/crack_raw_1280.json=$RAW/crack_raw_1280.json")
  [ -f "$RAW/geometry_eo_raw.json" ] && OV+=(--override "assets/raw_detections/geometry_eo_raw.json=$RAW/geometry_eo_raw.json")
  # 階段 2 的輸出：work/infer/scores/ 與 work/infer/ranking/ 的目錄結構要和 assets/scores/、assets/ranking/ 相同，
  # 內的每個檔案（含子資料夾）會逐檔取代 assets 內同路徑的檔案。
  for top in scores ranking; do
    [ -d "work/infer/$top" ] || continue
    while IFS= read -r rel; do
      OV+=(--override "assets/$top/$rel=work/infer/$top/$rel")
    done < <(cd "work/infer/$top" && find . -type f | sed 's#^\./##' | sort)
  done
  $PY final/make_overlay.py --out work/infer/pkg_view "${OV[@]}"
  (cd work/infer/pkg_view && $PY final/build_submission.py --no-verify --skip-asserts) | tee work/infer/build.log
  echo "== 階段 4：與正式提交檔比較"
  $PY final/compare_with_official.py work/infer/pkg_view/outputs/final_submission.json --json work/infer/compare_with_official.json
fi
