# -*- coding: utf-8 -*-
"""推論時間與 GPU 記憶體的量測小工具（入口 b 的偵測腳本用）。

用法
    t = InferTimer(args.timing_json, tag='EO_seg_1280', batch=8, half=True, imgsz=1280, device='0')
    t.start()                       # 重置 GPU 峰值記憶體、開始計時（模型在第一次 predict 時才搬上 GPU，所以峰值含權重）
    ... 推論迴圈 ...
    t.stop(n_images)                # 同步 GPU、寫入 JSON（累加在同一個檔案的 "runs" 清單裡）

記錄欄位：tag、wall_s（推論迴圈總秒數，含影像讀取與後處理）、n_images、per_image_s、
max_memory_allocated_mb、max_memory_reserved_mb（torch.cuda 的峰值，start() 時重置）、gpu_name、torch、ultralytics、batch、half、imgsz、device。
CPU 推論時 GPU 欄位為 null。
"""
import json
import os
import time


class InferTimer:
    def __init__(self, path, tag, batch=None, half=None, imgsz=None, device='0', extra=None):
        self.path, self.tag, self.extra = path, tag, dict(extra or {})
        self.meta = dict(batch=batch, half=half, imgsz=imgsz, device=str(device))
        self._cuda = False

    def start(self):
        try:
            import torch
            self._cuda = torch.cuda.is_available() and self.meta['device'] != 'cpu'
            if self._cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            self._cuda = False
        self.t0 = time.perf_counter()

    def stop(self, n_images):
        rec = dict(tag=self.tag, n_images=n_images, **self.meta, **self.extra)
        import torch
        if self._cuda:
            torch.cuda.synchronize()
        rec['wall_s'] = round(time.perf_counter() - self.t0, 3)
        rec['per_image_s'] = round(rec['wall_s'] / max(n_images, 1), 4)
        rec['gpu_name'] = torch.cuda.get_device_name(0) if self._cuda else None
        rec['max_memory_allocated_mb'] = round(torch.cuda.max_memory_allocated() / 2**20, 1) if self._cuda else None
        rec['max_memory_reserved_mb'] = round(torch.cuda.max_memory_reserved() / 2**20, 1) if self._cuda else None
        rec['torch'] = torch.__version__
        try:
            import ultralytics
            rec['ultralytics'] = ultralytics.__version__
        except Exception:
            rec['ultralytics'] = None
        if self.path:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            d = json.load(open(self.path)) if os.path.exists(self.path) else {'runs': []}
            d['runs'].append(rec)
            json.dump(d, open(self.path, 'w'), indent=1, ensure_ascii=False)
        print('[timing]', json.dumps(rec, ensure_ascii=False), flush=True)
        return rec
