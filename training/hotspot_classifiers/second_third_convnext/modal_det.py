"""Modal: 用 Thermal PV Panel Detection (Zenodo 16420123, CC BY 4.0) 訓練 YOLOv8s 模組偵測器，對 HF 灰階圖推論。
app solarpanel-hotspot。 用法: modal run modal_det.py"""
import modal
app = modal.App("solarpanel-hotspot")
D = "./"
image = (modal.Image.debian_slim(python_version="3.12").apt_install("libgl1","libglib2.0-0")
    .pip_install("ultralytics==8.3.40","numpy<2.3","opencv-python-headless")
    .add_local_dir(D+"data/ext/thermal_pv_uav_det/Thermal PV Panel Detection Dataset for UAV Inspection","/root/det",copy=True)
    .add_local_dir(D+"work/hotspot/v10/modal_in/hfgray","/root/hfgray",copy=True))
vol = modal.Volume.from_name("solarpanel-hotspot-data", create_if_missing=True)
@app.function(gpu="T4", image=image, volumes={"/vol": vol}, timeout=3600, cpu=4, memory=16384)
def run(epochs: int = 60):
    import os, json, glob
    from ultralytics import YOLO
    open("/root/data.yaml","w").write("path: /root/det\ntrain: train/images\nval: val/images\ntest: test/images\nnames: {0: module}\n")
    if epochs > 0:
        m = YOLO("yolov8s.pt"); m.train(data="/root/data.yaml", epochs=epochs, imgsz=640, batch=16, workers=4, project="/vol/det", name="y8s", exist_ok=True, degrees=90, flipud=0.5, fliplr=0.5, verbose=False)
    best = YOLO("/vol/det/y8s/weights/best.pt"); out = {}
    for p in sorted(glob.glob("/root/hfgray/*.jpg")):
        r = best.predict(p, imgsz=640, conf=0.25, verbose=False)[0]
        out[os.path.basename(p)[:-4]] = [dict(b=[float(v) for v in x.xyxy[0]], c=float(x.conf[0])) for x in r.boxes]
    mp = best.val(data="/root/data.yaml", split="test", verbose=False)
    json.dump(out, open("/vol/det/hf_pred.json","w")); vol.commit()
    return out, dict(map50=float(mp.box.map50), map=float(mp.box.map))
@app.local_entrypoint()
def main(epochs: int = 60):
    import json
    out, met = run.remote(epochs); print(met, len(out))
    json.dump(out, open(D+"work/hotspot/v10/hf_det_pred.json","w"))
