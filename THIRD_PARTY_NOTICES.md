# 第三方归属与许可证声明

本项目包含以下第三方代码或模型，各自许可证保留如下。**不得将第三方代码统一改为 MIT**，也不得将自写代码与第三方代码混为一谈。

## 逐文件来源与许可证

| 文件 | 来源 | 类型 | 许可证 |
|---|---|---|---|
| `scripts/run_tracking.py` | 本项目自写（派生自研究脚本 `person_similarity_v75.py`） | 自写 | 保持无 LICENSE（2026-12-11 决定，见 LICENSE_DECISION.md） |
| `src/memory_bank.py` | 本项目自写 | 自写 | 保持无 LICENSE |
| `src/retention_strategies.py` | 本项目自写 | 自写 | 保持无 LICENSE |
| `src/e1_encoder.py` | 本项目自写（模型调用逻辑为自写；OSNet 模型定义与数据变换来自 torchreid） | 自写 + 第三方导入 | 自写部分保持无 LICENSE；torchreid 为 MIT |
| `src/reacquire_state_machine.py` | 本项目自写 | 自写 | 保持无 LICENSE |
| `configs/botsort_reid.yaml` | 派生自 Ultralytics 官方 BoT-SORT 默认配置 | 第三方改写 | AGPL-3.0 |
| `configs/bytetrack.yaml` | 派生自 Ultralytics 官方 ByteTrack 默认配置 | 第三方改写 | AGPL-3.0 |

## 第三方组件详情

### 1. YOLO（Ultralytics）

- **组件**：`yolo26n.pt` 检测器权重 + BoT-SORT/ByteTrack 跟踪器配置
- **来源**：https://github.com/ultralytics/ultralytics
- **许可证**：AGPL-3.0
- **本项目中的使用**：`configs/botsort_reid.yaml`、`configs/bytetrack.yaml` 派生自 Ultralytics 官方默认配置；运行时通过 `ultralytics` 包调用 YOLO 与 BoT-SORT。

### 2. OSNet + torchreid（deep-person-reid）

- **组件**：OSNet x1.0 模型定义（`torchreid/models/osnet.py`）+ 数据变换（`torchreid/data/transforms.py`）
- **来源**：https://github.com/KaiyangZhou/deep-person-reid
- **固定 commit**：`f8cd150`
- **版本**：1.4.0
- **许可证**：MIT
- **本项目中的使用**：`src/e1_encoder.py` 从 `deep-person-reid` 导入 `osnet_x1_0` 与 `build_transforms`；模型定义本身属于 torchreid（MIT）。

### 3. OSNet 预训练权重

- **组件**：`osnet_x1_0_msmt17_combineall_...pth`
- **来源**：deep-person-reid 官方模型库（MSMT17-combineall 训练）
- **许可证**：随 deep-person-reid（MIT）
- **放置位置**：`weights/osnet_x1_0_msmt17.pth`（不随仓库上传）

### 4. NumPy / OpenCV / SciPy / Pillow

- **许可证**：BSD / MIT（各包自带）
- 通过 `requirements.txt` 安装，不随仓库分发。

### 5. PyTorch / torchvision

- **来源**：https://pytorch.org/
- **许可证**：BSD-3-Clause

---

## 自写代码

以下文件为本项目自写代码，**保持无 LICENSE**（所有者 2026-12-11 决定，见 LICENSE_DECISION.md）：

- `scripts/run_tracking.py`
- `src/memory_bank.py`
- `src/retention_strategies.py`
- `src/e1_encoder.py`（模型调用逻辑为自写，模型定义来自 torchreid）
- `src/reacquire_state_machine.py`
- `docs/`、`examples/` 下的文档

> **重要**：在确定自写代码许可证之前，请勿将本仓库用于商业用途或再分发。Ultralytics 的 AGPL-3.0 具有传染性，若整体分发需遵守 AGPL-3.0。
