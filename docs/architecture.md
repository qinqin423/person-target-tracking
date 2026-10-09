# 架构与状态机说明

## 模块分层

```
scripts/run_tracking.py（主循环）
    │
    ├── YOLO 检测（ultralytics）
    ├── BoT-SORT 跟踪（ultralytics tracker，含内部 ReID 关联）
    ├── src/e1_encoder.py（OSNet 外部身份 ReID）
    ├── src/memory_bank.py（身份原型记忆）
    ├── src/retention_strategies.py（原型保留策略）
    └── src/reacquire_state_machine.py（重捕获确认状态机）
```

## 状态机

主循环维护一个状态，核心状态与转换：

| 状态 | 含义 |
|---|---|
| SELECTING | 等待用户点击目标 / 等待初始化 |
| TRACKING | 正常跟踪目标，可收集记忆原型 |
| SEARCHING | 目标丢失，逐帧在候选中搜索 |
| REACQUIRED | 搜索到候选并通过连续确认，重新锁定 |

关键事件：
- `TARGET_LOST`：目标从画面消失，进入 SEARCHING
- `TARGET_REACQUIRED` / `SAME_ID_REACQUIRED`：候选通过连续确认，锁定
- `VIDEO_ENDED`：视频自然结束

## 重捕获确认逻辑

（见 `reacquire_state_machine.py`）

- 每 `--reid-interval` 帧对所有候选做一次 OSNet 特征比对；
- 最佳候选需满足：相似度 ≥ `--reid-threshold`，且与第二名分差 ≥ `--reid-margin`；
- 连续 `--reid-confirmations` 次通过（同一候选）才触发重捕获；
- 任何一次门控失败清零确认计数。

## multi 记忆行为

（见 `memory_bank.py` + `retention_strategies.py`）

1. 初始化时写入 p0（永久保留）；
2. TRACKING 阶段，对目标观测做质量门筛选（det_conf、框尺寸、画面内、sim_to_p0、连续跟踪）；
3. 通过质量门且与已有原型去重（余弦<0.92）后，由 `diverse` 策略决定是否写入；
4. **首次 TARGET_LOST 后冻结**，记忆只读不写；
5. 实际原型数 ≤ K（默认 4，含 p0），可能因质量门/去重不足 K。
