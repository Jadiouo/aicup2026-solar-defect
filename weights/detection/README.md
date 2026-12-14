# weights/detection：偵測器權重（10 個 `.pt`）

Ultralytics 格式；推論指令見 `detection/README.md` 與 `run_inference.sh` 階段 1。訓練程式與超參數見 `TRAINING.md`。

| 檔名 | 用途 | 推論 imgsz | 大小 | sha256 |
|---|---|---|---|---|
| `eo_crack_seg.pt` | EO crack 偵測器（YOLO11s-seg） | 1280 | 20.6 MB | `3eea7460596c350a88cc123e9c95c5ee16e386f84387cb860b00614402c6244c` |
| `eo_geometry_seg.pt` | EO 單類模組幾何模型（YOLO11s-seg；內嵌路徑已清除，張量與原檔相同） | 1920 | 41.0 MB | `34bed999a2d16c9735d4456883f39e931f33288fe6fae1ce51e82dcb0ea30141` |
| `eo_panel_obb_1280.pt` | EO 模組旋轉框偵測（YOLO11m-obb） | 1280 | 42.3 MB | `a8c5a7ab40d8165f7f790add446a7835c30e268818b5abb3421545052aeac30f` |
| `eo_panel_seg_1280.pt` | EO 模組分割（YOLO11m-seg）；多尺度 1536 推論共用此權重 | 1280／1536 | 45.2 MB | `2af6ba2b8fe7ddb79653529714e56c0d76b3ee1479a087749911406d6465298d` |
| `ir_panel_obb_1280.pt` | IR 多尺度成員（obb） | 1280 | 42.4 MB | `64f138ea6c1c65fdc4f1e0454aff7e50b5ea304aa248c3dee8b35c77749be6f9` |
| `ir_panel_obb_640.pt` | IR 多尺度成員（obb） | 640 | 42.2 MB | `aa64a8416207a261b1457c3c39832b82b354a76166fd595de80c56f0a2bcc35b` |
| `ir_panel_obb_960.pt` | IR 旋轉框（YOLO11m-obb） | 960 | 42.3 MB | `3d9688d4031cfebb38486d018a8d6b135c6133cd5a1e9116d51a68a1a732abcf` |
| `ir_panel_seg_1280.pt` | IR 多尺度成員（seg） | 1280 | 45.3 MB | `f076f6359f5603c9399134603595a3e76d92f848df7b92b3fbe2bca8048f3c4c` |
| `ir_panel_seg_640.pt` | IR 多尺度成員（seg） | 640 | 45.2 MB | `b2e8b073a06e23b28881abc7981f0b7c273c97b7e844afa34c19b14d95121e56` |
| `ir_panel_seg_960.pt` | IR 模組與 hotspot 分割（YOLO11m-seg） | 960 | 45.2 MB | `1e4939430ccb784ffc53678fca297a65eca0cf9945ad4d5b2e8695a7637420d4` |
