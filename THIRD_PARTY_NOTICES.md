# 第三方归属与许可证声明

本项目包含以下第三方代码或模型，各自许可证保留如下。**不得将第三方代码统一改为 MIT**。

## 1. YOLO（Ultralytics）

- **组件**：`yolo26n.pt` 检测器权重 + BoT-SORT/ByteTrack 跟踪器配置
- **来源**：https://github.com/ultralytics/ultralytics
- **许可证**：AGPL-3.0
- **配置文件**：`configs/botsort_reid.yaml`、`configs/bytetrack.yaml` 派生自 Ultralytics 官方默认配置

## 2. OSNet + torchreid（deep-person-reid）

- **组件**：OSNet x1.0 模型定义（`torchreid/models/osnet.py`）+ 数据变换（`torchreid/data/transforms.py`）
- **来源**：https://github.com/KaiyangZhou/deep-person-reid
- **版本**：1.4.0
- **许可证**：MIT
- **本项目中的使用**：`src/e1_encoder.py` 从 `deep-person-reid` 导入 `osnet_x1_0` 与 `build_transforms`

## 3. OSNet 预训练权重

- **组件**：`osnet_x1_0_msmt17_combineall_...pth`
- **来源**：deep-person-reid 官方模型库（MSMT17-combineall 训练）
- **许可证**：随 deep-person-reid（MIT）
- **放置位置**：`weights/osnet_x1_0_msmt17.pth`（不随仓库上传）

## 4. NumPy / OpenCV / SciPy / Pillow

- **许可证**：BSD / MIT（各包自带）
- 通过 `requirements.txt` 安装，不随仓库分发。

## 5. PyTorch / torchvision

- **来源**：https://pytorch.org/
- **许可证**：BSD-3-Clause

---

## 自写代码

以下文件为本项目自写代码，许可证**待决定**（发布前需确定）：

- `scripts/run_tracking.py`
- `src/memory_bank.py`
- `src/retention_strategies.py`
- `src/e1_encoder.py`（模型调用逻辑为自写，模型定义来自 torchreid）
- `src/reacquire_state_machine.py`
- `docs/`、`examples/` 下的文档

> **许可证待决定事项**：自写代码尚未选定开源许可证。在确定许可证之前，请勿将本仓库用于商业用途或再分发。建议选择与第三方组件兼容的许可证（如 AGPL-3.0 以兼容 Ultralytics，或 MIT 但需注意 AGPL 传染）。
