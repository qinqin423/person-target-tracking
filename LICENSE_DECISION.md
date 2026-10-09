# 许可证决定（LICENSE_DECISION）

## 当前状态

本仓库的**自写代码尚未获得明确的开源许可证授权**。

## 无 LICENSE 的后果

如果仓库保持无 `LICENSE` 文件：

- GitHub 用户**只能查看**源代码；
- **不能默认复制、修改或分发**本仓库的自写代码；
- 这适用于 `scripts/`、`src/` 下的自写代码（`memory_bank.py`、`retention_strategies.py`、`e1_encoder.py`、`reacquire_state_machine.py`、`run_tracking.py`）。

第三方代码仍按其各自许可证使用（见 `THIRD_PARTY_NOTICES.md`）：

- Ultralytics（YOLO、BoT-SORT 配置）：AGPL-3.0
- torchreid（OSNet 模型定义）：MIT

## 后续可选方案

如果仓库所有者确认代码归属允许开源，可选择以下许可证之一：

| 方案 | 说明 |
|---|---|
| **MIT** | 宽松许可证，允许商业使用、修改、分发。但需注意 Ultralytics 的 AGPL-3.0 可能对整体分发产生约束。 |
| **AGPL-3.0** | 与 Ultralytics 组件一致，传染性强，要求衍生作品也开源。 |
| **保持无 LICENSE** | 仅允许查看，不允许复制/修改/分发。 |

## 需要人工决定

发布前需要由仓库所有者人工决定：

1. 是否为自写代码添加开源许可证；
2. 若添加，选择 MIT、AGPL-3.0 还是其他；
3. 是否接受 Ultralytics AGPL-3.0 对整体分发的约束。

**在决定作出之前，不自动生成 LICENSE 文件，不在 README 中声明任何许可证。**
