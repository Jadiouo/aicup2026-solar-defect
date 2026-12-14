#!/bin/bash
# 第二、第三分類器（D、C）從原始資料到權重的完整順序。路徑全由下面的變數給，沒有寫死任何機器路徑。
# 用法：設好下面的環境變數，再執行；每一段都可單獨重跑。前 2 段只用 CPU；第 3 段（訓練）需要支援 bfloat16 的 GPU（Ampere 以上）。
set -e
DATA=${DATA:?官方資料根資料夾，內含 train/IR、test/IR}
EXT=${EXT:?外部資料根資料夾（見 README「資料需求」）}
WORK=${WORK:?輸出資料夾（約 25 GB：data21 約 13 GB，其餘約 3 GB）}
WEIGHTS=${WEIGHTS:?本包 weights/hotspot_branch 資料夾（需要其中的 orig_zenodo_yolov8s_module_det.pt）}
HERE=$(cd "$(dirname "$0")" && pwd); ASSETS=${ASSETS:-$HERE/assets}

export HSB_TRAIN_IR=$DATA/train/IR HSB_TEST_ROOT=$DATA
export HSB_PAL_OLD=$ASSETS/palette_fit.npy HSB_PAL_NEW=$ASSETS/palette_fit22.npy
export HSB_SUAS=$EXT/suas_pv_fault/PV_Fault_Classification_Dataset HSB_RAPTOR=$EXT/raptor_infrared/InfraredSolarModules HSB_TS=$EXT/thermosolar/ImageSet
export HSB_HF=$EXT/hf_manishsahu_dji_thermal_subset
export HSB_BASE=$WORK/base HSB_OUT=$WORK
export HSB_FOLDS=$ASSETS/rext2_folds.csv HSB_TEST_META=$ASSETS/test_meta.csv HSB_TEST_MODULES=$ASSETS/test_modules_v2.json
export HSB_TRAIN_META=$ASSETS/train_meta.csv HSB_TRAIN_SEEDS=$ASSETS/train_seeds.csv HSB_TRAIN_AB=$ASSETS/train_ab.csv HSB_HFDET1=$WORK/det/det1.json HSB_HFDET2=$WORK/det/det2.json
mkdir -p "$HSB_BASE" "$WORK/det"; cd "$HERE"

# 1. 基礎資料（舊色盤時代）
python prep10.py ext "$HSB_BASE"                       # sUAS、ThermoSolar、Raptor 的 96x48 小圖
python prep10.py train "$HSB_BASE"                 # 官方 train 的基礎小圖（舊色盤）：由官方影像與 assets/train_seeds.csv 重建
# 偵測器：Plot_16 的原偵測結果逐框相同，直接用；Plot_17、18 的重跑（見 README 限制）
cp "$ASSETS/hf_det_pred.json" "$HSB_HFDET1"
python prep_hf.py det "$WEIGHTS/orig_zenodo_yolov8s_module_det.pt" "$WORK/det/det1_new.json" "$HSB_HFDET2"
python prep_hf.py table "$HSB_HFDET1" "$HSB_HFDET2" "$HSB_BASE"
python prep_hf.py folds "$HSB_BASE" "$HSB_FOLDS"

# 2. D 的資料（data22/、data22h/）與 C 的資料（data21/）
for s in train ext hf test; do python prep22.py $s; done
for s in train test hf hfS ext; do python prep21.py $s; done

# 3. 訓練（每個 TAG 一個模型；h = HF 半邊 0/1，s = seed 0/1/2；設定見 README）
for h in 0 1; do for s in 0 1 2; do
  OUT_DIR=$WORK/run/D${h}s${s}/ DATA_DIR=$WORK/data22/ DATA2_DIR=$WORK/data22h/ EXTSET=raptor,suas,ts,hfS$h LR=2e-4 SEED=$s FT_EP=2 FT_LR=5e-5 FT_FREEZE=6 ARCH=tiny RH=128 ST=0 HFH=$h \
    python train20.py D${h}s${s} 8 full
  OUT_DIR=$WORK/run/C${h}s${s}/ DATA_DIR=$HSB_BASE/ DATA2_DIR=$HSB_BASE/ DATA21=$WORK/data21/ EXTSET=raptor,suas,ts,hfS$h LR=2e-4 SEED=$s FT_EP=2 FT_LR=5e-5 FT_FREEZE=6 ARCH=tiny HFH=$h \
    python -I train21.py C${h}s${s} 8 full
done; done
echo "權重在 $WORK/run/*/weights/*.pt"
