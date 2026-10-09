# Changelog

## [1.0.0] - 2026-10-09

### 首次发布

基于 V6.16 diverse 多参考基线整理为可发布工程。

### 工程改动（不改算法决策逻辑）

1. **移除 `v71_common` 依赖**：`src/e1_encoder.py` 不再从研究脚本导入路径常量；模型权重路径与 torchreid 路径改为 CLI 参数（`--yolo-weights`、`--reid-weights`、`--torchreid-path`）。
2. **修复 640×480 硬编码**：
   - `scripts/run_tracking.py` 的 `gate_inside_ok` 边界判断：从写死的 `W_IMG=640, H_IMG=480` 改为从 `frame.shape` 取实际宽高。
   - `src/e1_encoder.py` 的 `safe_crop` 裁剪：clamp 上界从 `v71_common.W_IMG/H_IMG` 改为 `frame.shape` 实际宽高。
   - 效果：支持任意分辨率视频；640×480 输入下边界与裁剪结果与旧版一致；更大尺寸的合法框不再被截断。
3. **跟踪器配置路径化**：默认从 `configs/` 目录读取 `botsort_reid.yaml` / `bytetrack.yaml`，不再依赖运行时 cwd。
4. **权重路径检查**：启动时校验 YOLO/OSNet 权重与 torchreid 目录是否存在，给出明确错误信息。
5. **目录重组**：核心模块移至 `src/`，主入口移至 `scripts/run_tracking.py`，配置移至 `configs/`。

### 行为不变项

- 检测、跟踪、身份记忆、重捕获的全部阈值、分差、连续确认条件与 V6.16 diverse 一致；
- single / multi（prefix_multi + diverse）记忆语义不变；
- 重捕获状态机逻辑不变。

### 注意

发布版修复了分辨率硬编码，**不能直接沿用旧版本（固定 640×480）的性能指标**。
