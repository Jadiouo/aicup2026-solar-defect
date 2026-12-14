#!/bin/bash
# run22.sh TAG HFH SEED   v13 臂 2 的同碼重現（train20.py，ARCH=tiny，RH=128，ST=0），只把資料換成新色盤版（prep22.py 的 data22/、data22h/）。
# 外部 raptor,suas,ts,hfS{HFH} 預訓練 8 epoch -> 官方 train 微調 2 epoch、凍結 features[:6]；折 G01..G04 與 full。
R=$(pwd)
export DATA_DIR=$R/data22/ DATA2_DIR=$R/data22h/ OUT_DIR=$R/out22/ TORCH_HOME=$R/torch
export EXTSET=raptor,suas,ts,hfS$2 LR=2e-4 SEED=$3 FT_EP=2 FT_LR=5e-5 FT_FREEZE=6 ARCH=tiny RH=128 ST=0 HFH=$2
exec python train20.py $1 8 G01 G02 G03 G04 full
