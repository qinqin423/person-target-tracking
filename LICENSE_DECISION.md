# 许可证决定（LICENSE_DECISION）

## 决定结果

**2026-12-11 由仓库所有者人工决定：保持无 LICENSE 文件。**

- 不生成本仓库的 `LICENSE` 文件；
- README 中不声明任何自写代码许可证；
- 此决定可由所有者随时推翻：如后续选择 MIT 或 AGPL-3.0，
  重新走一次决定流程并生成对应 LICENSE 文件即可。

## 无 LICENSE 的后果

本仓库保持无 `LICENSE` 文件：

- GitHub 用户**只能查看**源代码；
- **不能默认复制、修改或分发**本仓库的自写代码；
- 这适用于 `scripts/`、`src/` 下的自写代码（`memory_bank.py`、`retention_strategies.py`、`e1_encoder.py`、`reacquire_state_machine.py`、`run_tracking.py`）。

第三方代码仍按其各自许可证使用（见 `THIRD_PARTY_NOTICES.md`）：

- Ultralytics（YOLO、BoT-SORT 配置）：AGPL-3.0
- torchreid（OSNet 模型定义）：MIT

## 后续可选方案

如所有者日后改变决定，可选择以下许可证之一：

| 方案 | 说明 |
|---|---|
| **MIT** | 宽松许可证，允许商业使用、修改、分发。但需注意 Ultralytics 的 AGPL-3.0 可能对整体分发产生约束。 |
| **AGPL-3.0** | 与 Ultralytics 组件一致，传染性强，要求衍生作品也开源。 |
| **保持无 LICENSE**（当前决定） | 仅允许查看，不允许复制/修改/分发。 |
