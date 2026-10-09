# 指定行人跟踪与重捕获系统

> 指定目标行人的连续跟踪与丢失后跨 Track ID 重捕获。

**本项目是工程实现，不宣称论文创新或 SOTA。** 所有方法（YOLO 检测、BoT-SORT 跟踪、OSNet ReID、多参考记忆）均为已有技术的组合与工程化。

## 1. 项目解决什么问题

在单摄像头画面中，用户指定一名目标行人后，系统需要：

1. **持续跟踪**该目标，即使目标短暂被遮挡或离开画面；
2. 当目标**完全丢失**（画面中找不到）后，在后续帧中从所有候选行人里**重新识别并锁定**同一人；
3. 重捕获时**不被衣着相似的干扰者误导**。

本系统由四个独立模块协作完成（见第 2 节），不依赖任何数据集的 GT-ID 或离线缓存。

## 2. 各模块的作用

| 模块 | 作用 | 模型/方法 |
|---|---|---|
| **检测** | 逐帧检出画面中的所有行人框 | YOLO（yolo26n.pt），仅 `class=0`，`conf=0.5` |
| **跟踪** | 为每个检测框分配 Track ID，维持帧间关联 | BoT-SORT + 内部 ReID（用于数据关联、减少 ID 切换） |
| **身份记忆** | 保存目标行人的外观特征原型，用于后续身份比对 | single：仅初始参考 p0；multi：p0 + 多个合格原型（见第 7 节） |
| **重捕获** | 目标丢失后，在候选中用 OSNet 特征比对记忆，连续确认后锁定 | OSNet x1.0（外部 ReID，cuda:0，512 维 L2 归一化） |

**注意**：BoT-SORT 内部 ReID 与 OSNet 身份重捕获是**两套不同的模型**，不要混淆：
- BoT-SORT 内部 ReID 基于 YOLO 检测器特征，服务于**帧间数据关联**；
- OSNet 是本系统的**独立身份特征提取器**，服务于**丢失后的跨 Track ID 重捕获**。

## 3. 实际测试过的环境

> 以下为真实运行环境，未猜测 CPU 兼容性或其他 CUDA 版本。

| 项目 | 值 |
|---|---|
| 操作系统 | Windows 11 |
| Python | 3.x（`_env_e1` 虚拟环境） |
| GPU | NVIDIA CUDA 12.6 |
| torch | 2.14.0+cu126 |
| torchvision | 0.29.0+cu126 |
| ultralytics | 8.4.160 |
| opencv-python | 5.0.0.93 |
| torchreid | 1.4.0（deep-person-reid 源码） |
| ReID 设备 | `cuda:0`（OSNet 不支持 CPU 模式） |

## 4. 模型权重来源与放置

| 权重 | 来源 | 放置位置 |
|---|---|---|
| `yolo26n.pt` | YOLO 检测器权重（项目自有） | `weights/yolo26n.pt` |
| `osnet_x1_0_msmt17.pth` | OSNet x1.0，MSMT17-combineall 训练（4101 类） | `weights/osnet_x1_0_msmt17.pth` |
| `deep-person-reid/` | torchreid 1.4.0 源码（OSNet 模型定义） | `third_party/deep-person-reid/` |

权重文件**不随仓库上传**，请按 `THIRD_PARTY_NOTICES.md` 中的来源说明自行获取后放入上述目录。

## 5. 安装

```powershell
# 1. 创建虚拟环境（推荐 Python 3.10+）
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. 安装 torch（按你的 CUDA 版本，示例为 cu126）
pip install torch==2.14.0+cu126 torchvision==0.29.0+cu126 --index-url https://download.pytorch.org/whl/cu126

# 3. 安装其余依赖
pip install -r requirements.txt

# 4. 安装 torchreid（从源码，非 PyPI；固定 commit f8cd150）
git clone https://github.com/KaiyangZhou/deep-person-reid.git third_party/deep-person-reid
cd third_party/deep-person-reid
git checkout f8cd150
pip install -e .
cd ..\..
```

## 6. 运行

### 摄像头

```powershell
python scripts/run_tracking.py --source 0 --tracker bot --memory-mode prefix_multi
```

> **注意**：摄像头入口（`--source 0`）在本轮整理中**未实测**，仅通过代码审查确认入口存在。实际摄像头兼容性需用户自行验证。

### 本地视频（手动选点初始化）

```powershell
python scripts/run_tracking.py --source path\to\video.mp4 --output-video result.mp4
```

运行后在画面中**鼠标左键点击**目标行人即可初始化。

### 本地视频（指定初始化帧和坐标）

```powershell
python scripts/run_tracking.py `
  --source path\to\video.mp4 `
  --select-frame 100 --select-point 300 240 `
  --memory-mode prefix_multi `
  --output-video runs\demo\result.mp4 `
  --run-dir runs\demo
```

### 操作说明

| 操作 | 说明 |
|---|---|
| 鼠标左键点击 | 选择/重新选择目标行人 |
| `q` 或 `ESC` | 退出程序 |
| `r` | 重置目标（重新选择） |

退出后查看 `--run-dir` 下的日志：`frame_log.csv`（逐帧状态/事件/框）、`state_machine_log.csv`（状态转移）、`full_candidate_log.csv`（搜索候选评分）。

## 7. single 与 multi 的差别

| 特性 | single | multi（`prefix_multi` + `diverse`） |
|---|---|---|
| 记忆原型 | 仅初始参考 p0 | p0 + 最多 K-1 个额外原型 |
| 容量 K | 1（仅 p0） | 默认 4（含 p0） |
| p0 是否永久保留 | 是 | **是**，永不替换 |
| 额外原型接纳条件 | 无（不写入） | det_conf≥0.5、框完全在画面内、h≥50、w≥20、与 p0 相似度≥0.60、连续跟踪同一 Track |
| 去重 | 无 | 与已有原型余弦相似度≥0.92 则拒绝 |
| 何时停止更新 | 始终不更新 | **首次 TARGET_LOST 后冻结**，此后不再写入 |
| 实际原型数量 | 恒为 1 | **可能小于 K**（受质量门、去重和冻结时机限制） |

**重要**：multi 模式不是"持续在线学习"。原型只在**首次丢失前**的 TRACKING 阶段收集，首次丢失后记忆即冻结，重捕获阶段只读不写。

## 8. 已知失败情况

- **OSNet 仅支持 CUDA**：无 NVIDIA GPU 或 CUDA 不可用时无法运行（`--reid-device` 仅接受 `cuda`）。
- **衣着高度相似且视角重叠**：当干扰者与目标衣着几乎一致且站位重叠时，重捕获可能误锁干扰者。
- **目标长时间背对或严重遮挡**：OSNet 特征质量下降，可能无法通过连续确认。
- **低分辨率/远距小人**：检测框 h<50 或 w<20 的观测不会被接纳为记忆原型（质量门），可能导致 multi 退化为单参考。
- **首次丢失前原型不足**：若目标在收集到额外原型前就丢失，multi 实际等同于 single。

## 系统流程

```mermaid
flowchart TD
    A[输入帧] --> B[YOLO 检测行人]
    B --> C[BoT-SORT 关联 Track ID]
    C --> D{目标是否在跟踪?}
    D -->|是| E[TRACKING<br/>提取目标特征 → 更新记忆]
    E -->|目标消失| F[TARGET_LOST]
    F --> G[SEARCHING<br/>逐帧对所有候选做 OSNet 特征比对]
    G --> H{候选通过<br/>阈值+分差+连续3次确认?}
    H -->|否| G
    H -->|是| I[TARGET_REACQUIRED<br/>锁定候选 Track ID]
    I --> J[REACQUIRED → TRACKING]
    J --> E
    D -->|否 首次运行| K[等待用户点击目标]
    K --> L[SELECTING → 初始化 p0]
    L --> E
```

## 目录结构

```
person-target-tracking/
├── README.md
├── requirements.txt
├── .gitignore
├── CHANGELOG.md
├── THIRD_PARTY_NOTICES.md
├── RELEASE_CHECKLIST.md
├── configs/
│   ├── botsort_reid.yaml      # BoT-SORT + ReID 配置
│   └── bytetrack.yaml         # ByteTrack 配置
├── src/
│   ├── memory_bank.py          # 原型记忆（single/multi）
│   ├── retention_strategies.py # 保留策略（diverse/first/recent/random/single）
│   ├── e1_encoder.py           # OSNet 特征提取
│   └── reacquire_state_machine.py # 重捕获确认状态机
├── scripts/
│   └── run_tracking.py         # 主入口
├── docs/
│   ├── architecture.md         # 架构与状态机说明
│   └── log_format.md           # 日志字段说明
├── examples/
│   └── example_commands.md     # 常用命令示例
├── weights/                    # （自行放置，不上传）
└── third_party/                # （自行放置，不上传）
    └── deep-person-reid/
```

## 历史结果说明

本仓库的 multi（diverse）基线在 MOT17-05 开发集上验证过找回能力（原研究记录不在本仓库内）。该结果基于开发集，**不构成独立测试结论**，也不代表 diverse 优于 first/recent 等其他策略。发布版修复了 640×480 分辨率硬编码，**不能直接沿用旧版本的性能指标**；非 640×480 分辨率仅验证了裁剪与边界逻辑，尚未完成正式性能评测。
