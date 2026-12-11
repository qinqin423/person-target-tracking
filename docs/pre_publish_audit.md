# 发布前审计报告

**审计日期**：2026-10-09
**审计范围**：`release/person-target-tracking/`

## 1. Git 状态

| 检查项 | 结果 |
|---|---|
| 工作区干净 | ✅ 是 |
| 当前 commit | `6cd9219`（首次发布 v1.0） |
| 已跟踪文件数 | 16 |

## 2. 已跟踪文件清单

| 文件 | 大小 | 类型 |
|---|---|---|
| `.gitignore` | 543 B | 配置 |
| `CHANGELOG.md` | 1.6 KB | 文档 |
| `README.md` | 7.8 KB | 文档 |
| `RELEASE_CHECKLIST.md` | 1.5 KB | 文档 |
| `THIRD_PARTY_NOTICES.md` | 2.0 KB | 文档 |
| `configs/botsort_reid.yaml` | 1.4 KB | 第三方配置（AGPL-3.0） |
| `configs/bytetrack.yaml` | 643 B | 第三方配置（AGPL-3.0） |
| `docs/architecture.md` | 1.9 KB | 文档 |
| `docs/log_format.md` | 1.5 KB | 文档 |
| `examples/example_commands.md` | 1.1 KB | 文档 |
| `requirements.txt` | 619 B | 依赖 |
| `scripts/run_tracking.py` | 172 KB | 自写代码 |
| `src/e1_encoder.py` | 4.1 KB | 自写代码 |
| `src/memory_bank.py` | 14.7 KB | 自写代码 |
| `src/reacquire_state_machine.py` | 3.7 KB | 自写代码 |
| `src/retention_strategies.py` | 5.1 KB | 自写代码 |

**最大文件**：`scripts/run_tracking.py`（172 KB），为主程序源码，非权重/数据。

**未跟踪文件类型**：无（工作区干净）。`runs/`、`weights/`、`third_party/`、`*.mp4`、`*.pt`、`*.pth` 均在 `.gitignore` 中。

## 3. 敏感信息扫描

对所有已跟踪文本文件扫描以下模式：

| 扫描项 | 结果 |
|---|---|
| 本机绝对路径（`E:\`、`C:\Users`） | ✅ 未发现 |
| 用户名 / 个人目录 | ✅ 未发现 |
| GitHub token / API key / password / secret | ✅ 未发现 |
| MOT17 私人路径 | ✅ 未发现（README 仅提及 "MOT17-05 开发集" 作为研究背景，无具体路径） |
| `target_reference.jpg` / `target_feature.npy` 路径 | ✅ 仅作为运行时输出文件名出现（`run_dir / "target_reference.jpg"`），非泄漏路径 |

## 4. 代码来源核查

| 文件 | 来源 | 许可证 |
|---|---|---|
| `scripts/run_tracking.py` | 自写（派生自研究脚本） | 保持无 LICENSE |
| `src/memory_bank.py` | 自写 | 保持无 LICENSE |
| `src/retention_strategies.py` | 自写 | 保持无 LICENSE |
| `src/e1_encoder.py` | 自写（导入 torchreid 的 OSNet 模型定义） | 自写部分保持无 LICENSE；torchreid MIT |
| `src/reacquire_state_machine.py` | 自写 | 保持无 LICENSE |
| `configs/botsort_reid.yaml` | 派生自 Ultralytics 官方配置 | AGPL-3.0 |
| `configs/bytetrack.yaml` | 派生自 Ultralytics 官方配置 | AGPL-3.0 |

详见 `THIRD_PARTY_NOTICES.md`。

## 5. 许可证状态

- 自写代码：**保持无 LICENSE**（所有者 2026-12-11 人工决定，见 `LICENSE_DECISION.md`）。
- 第三方代码：按各自许可证（Ultralytics AGPL-3.0、torchreid MIT）。
- 不生成 `LICENSE` 文件（所有者明确选择）。

## 6. 分辨率硬编码修复验证

| 检查项 | 结果 |
|---|---|
| `gate_inside_ok` 使用 `frame.shape` | ✅ 已修复 |
| `e1_encoder.safe_crop` 使用 `frame.shape` | ✅ 已修复 |
| 640×480 输入行为与旧版一致 | ✅ 已验证 |
| 大尺寸（1280×720）合法框不截断 | ✅ 已验证 |

## 7. 依赖核查

| 检查项 | 结果 |
|---|---|
| torch/torchvision CUDA 安装方式单独说明 | ✅ README 第 5 节 |
| torchreid 未误写为 PyPI 包 | ✅ 明确要求源码安装 |
| deep-person-reid 固定 commit f8cd150 | ✅ README + THIRD_PARTY_NOTICES |
| 仅保留运行所需依赖 | ✅ requirements.txt |
| 测试版本标注为 tested | ✅ requirements.txt 注释 |

## 8. 全新克隆验证

| 检查项 | 结果 |
|---|---|
| `git clone` 后可运行 `--help` | ✅ 通过 |
| 显式路径 smoke run 不依赖原目录 | ✅ 通过 |
| README 默认目录结构与程序一致 | ✅ `weights/`、`third_party/`、`configs/` |

## 9. 冒烟测试

详见 `docs/smoke_test_report.md`。single 与 multi 模式均通过。

## 审计结论

技术条件满足公开 GitHub 仓库要求。自写代码许可证已决定：**保持无 LICENSE**（2026-12-11，见 `LICENSE_DECISION.md`）。
