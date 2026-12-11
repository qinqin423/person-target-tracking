# 发布检查清单

## 工程结构

- [x] 目录结构：README.md / requirements.txt / .gitignore / configs/ / src/ / scripts/ / docs/ / examples/
- [x] 主入口 `scripts/run_tracking.py` 支持摄像头、本地视频、single/multi、鼠标选点、指定初始化帧/坐标、日志目录、可选结果视频
- [x] 默认 tracker = bot，默认 memory_mode 可通过 CLI 切换

## 依赖与路径

- [x] `requirements.txt` 列出运行所需依赖（不含 torchreid，需源码安装）
- [x] torchreid 安装方式在 README 中明确说明
- [x] 模型权重路径可通过 CLI 参数指定，有默认位置
- [x] 启动时校验权重/配置文件存在性

## 分辨率修复

- [x] `gate_inside_ok` 不再写死 640×480，使用 `frame.shape`
- [x] `e1_encoder.safe_crop` 不再写死 640×480，使用 `frame.shape`
- [x] 640×480 输入下行为与旧版一致
- [x] 更大尺寸图像的合法框不被截断

## 文档

- [x] README 包含 8 个要求章节
- [x] README 包含 Mermaid 流程图
- [x] THIRD_PARTY_NOTICES.md 列出第三方代码与许可证
- [x] CHANGELOG.md 记录发布版改动
- [x] docs/architecture.md、docs/log_format.md
- [x] examples/example_commands.md

## 安全与合规

- [x] 不上传模型权重（.gitignore）
- [x] 不上传数据集/视频（.gitignore）
- [x] 不包含凭据/令牌/绝对机器路径
- [x] 自写代码许可证已由所有者决定：保持无 LICENSE（2026-12-11，见 LICENSE_DECISION.md）

## Git

- [ ] `git init` 初始化本地仓库
- [ ] `git status` 确认暂存内容无权重/数据集/大文件
- [ ] 首次提交
