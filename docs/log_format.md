# 日志格式说明

所有日志写入 `--run-dir` 指定目录。

## frame_log.csv（逐帧）

| 字段 | 含义 |
|---|---|
| frame_index | 0-based 帧号 |
| state | 当前状态（TRACKING/SEARCHING/REACQUIRED/...） |
| event | 本帧事件（TARGET_LOST/TARGET_REACQUIRED/SAME_ID_REACQUIRED/空） |
| target_id | 当前锁定的 Track ID |
| target_box | 目标框 xyxy |
| det_conf | 检测置信度 |
| sim_to_memory | 与记忆的最佳相似度 |
| ... | 其他诊断列 |

## state_machine_log.csv（状态转移）

| 字段 | 含义 |
|---|---|
| frame_index | 帧号 |
| state | 转移后状态 |
| transition | 转移类型 |
| hits_before/hits_after | 重捕获确认计数 |
| reset_reason | 清零原因 |

## full_candidate_log.csv（搜索候选评分，每 interval 帧一次）

| 字段 | 含义 |
|---|---|
| frame_index | 帧号 |
| track_id | 候选 Track ID |
| sim | OSNet 相似度 |
| threshold_ok | 是否通过相似度阈值 |
| margin_ok | 是否通过分差 |
| gate_pass | 综合门控结果 |
| confirmations | 当前连续确认数 |
| accepted | 是否被最终接受 |

## memory_log.csv（记忆写入记录）

记录每个原型的写入/拒绝原因、来源帧、来源 Track ID。

## 其他文件

| 文件 | 内容 |
|---|---|
| params.json | 本次运行的全部参数 |
| run_summary.json | 运行摘要（帧数、事件统计、耗时） |
| obs_pool/*.npy | 目标观测特征池（仅 multi 模式） |
| completed.flag | 运行完成标记 |
