# 常用命令示例

## 摄像头 + multi 模式

```powershell
python scripts/run_tracking.py --source 0 --memory-mode prefix_multi
```

## 本地视频 + 手动点击初始化

```powershell
python scripts/run_tracking.py --source videos\demo.mp4 --output-video result.mp4
```

## 本地视频 + 指定初始化帧坐标

```powershell
python scripts/run_tracking.py `
  --source videos\demo.mp4 `
  --select-frame 50 --select-point 320 240 `
  --memory-mode prefix_multi `
  --run-dir runs\demo `
  --output-video runs\demo\result.mp4
```

## single 模式（仅初始参考，不更新记忆）

```powershell
python scripts/run_tracking.py --source 0 --memory-mode single
```

## 调整重捕获阈值（不建议，仅调试用）

```powershell
python scripts/run_tracking.py --source 0 --reid-threshold 0.70 --reid-margin 0.05
```

## 自定义权重路径

```powershell
python scripts/run_tracking.py `
  --source 0 `
  --yolo-weights D:\models\yolo26n.pt `
  --reid-weights D:\models\osnet_x1_0_msmt17.pth `
  --torchreid-path D:\third_party\deep-person-reid
```
