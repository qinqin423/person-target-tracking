# 冒烟测试报告

**测试日期**：2026-10-09
**测试性质**：工程冒烟测试，非性能实验。仅验证初始化、日志输出、结果视频与记忆行为。

## 测试条件

- **视频**：MOT17-05-FRCNN 前 60 帧（640×480，14 fps），仅用于功能验证
- **初始化**：`--select-frame 0 --select-point 53 244`
- **公共参数**：`--tracker bot --reid-threshold 0.65 --reid-margin 0.03 --reid-confirmations 3 --reid-interval 5`
- **权重**：使用原研究环境已有权重（显式路径传入）

## single 模式

**命令**：`--memory-mode single`

| 检查项 | 结果 |
|---|---|
| TARGET_SELECTED 事件 | ✅ 出现于 frame 0 |
| `frame_log.csv` | ✅ 61 帧记录 |
| `run_summary.json` | ✅ exit_reason = video_ended |
| 结果视频可读取 | ✅ 60 帧，640×480 |
| 最终原型数量 | ✅ 1 个（proto_0，符合 single 语义） |
| 正常退出 | ✅ video_ended |

## multi 模式

**命令**：`--memory-mode prefix_multi --memory-capacity 4 --retention-mode diverse`

| 检查项 | 结果 |
|---|---|
| TARGET_SELECTED 事件 | ✅ 出现于 frame 0 |
| `frame_log.csv` | ✅ 61 帧记录 |
| `run_summary.json` | ✅ exit_reason = video_ended |
| 结果视频可读取 | ✅ 60 帧，640×480 |
| 最终原型数量 | ✅ 3 个（proto_0/1/2，小于容量上限 4，符合预期） |
| obs_pool 特征数 | 43 个 |
| 正常退出 | ✅ video_ended |

## 结论

- single 与 multi 两种模式均能正常初始化、运行、退出。
- single 最终只保留 1 个身份原型，符合"固定单参考"语义。
- multi 建立了多参考记忆（3 个原型），实际数量小于容量上限 4（受质量门与去重限制），符合设计。
- 本次测试为 60 帧冒烟运行，**不构成性能实验**，不比较两种模式的算法优劣。
