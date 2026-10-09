import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

# 将 src/ 加入模块搜索路径（支持从 scripts/ 直接运行）
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# =========================================================
# 指定行人跟踪与重捕获系统（发布版 v1.0）
#
# 基线来源：V6.16 diverse（= V6.13 Q / prefix_multi 臂，逐字节等价）。
# 核心组件：
#   - 检测：YOLO（yolo26n.pt），仅行人，conf=0.5
#   - 跟踪：BoT-SORT + 内部 ReID（数据关联，减少 ID 切换）
#   - 身份记忆：single（固定 p0）/ multi（prefix_multi + diverse 保留策略）
#   - 重捕获：OSNet x1.0 外部 ReID，阈值 0.65、分差 0.03、连续 3 次确认
#
# 发布版相对研究脚本的改动（仅工程清理，不改算法决策）：
#   1. 移除对 v71_common 的依赖；模型路径与 torchreid 路径改为 CLI 参数。
#   2. 移除 640x480 硬编码：gate_inside_ok 与 e1_encoder.safe_crop
#      均改为从 frame.shape 取实际宽高，支持任意分辨率。
#   3. 跟踪器配置默认指向 configs/ 目录，不再依赖 cwd。
# 在线决策不读取任何 GT 或缓存特征。
# =========================================================

# =========================================================
# 0. 环境准备（必须在import ultralytics之前完成）
# =========================================================

# 0.1 关闭Ultralytics的自动安装行为（与冻结脚本一致）
os.environ["YOLO_AUTOINSTALL"] = "False"

import cv2
import numpy as np
from ultralytics import YOLO

from memory_bank import MemoryBank, QualityMemoryBank, validate_feature
from retention_strategies import apply_retention

# E1 OSNet 外部 ReID 后端（构造逻辑见 e1_encoder.py，逐字对齐
# score_candidates_osnet.py）；torchreid 经 e1_encoder 内 sys.path
# 插入 deep-person-reid 源码目录后导入。
from e1_encoder import build_e1, extract_e1_features

# =========================================================
# 0.2 torch CUDA 运行时目录加入 PATH（沿用冻结脚本做法）
# =========================================================

_torch_lib_dir = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
if _torch_lib_dir.exists():
    _torch_lib_str = str(_torch_lib_dir)
    if _torch_lib_str not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _torch_lib_str + ";" + os.environ.get("PATH", "")
        print(f"已添加torch CUDA运行时目录到PATH：{_torch_lib_str}")


# 鼠标最近一次点击的位置
clicked_point = None


def on_mouse(event, x, y, flags, param):
    """记录鼠标左键点击的位置。"""
    global clicked_point

    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_point = (x, y)
        print(f"点击位置：x={x}, y={y}")


def extract_reid_features(image, boxes_xyxy, encoder):
    """为多个xyxy人体框批量提取并L2归一化外部ReID特征（E1 OSNet）。

    与 v5frozen 同名函数同构：返回值逐框对齐（无效框为 None）。
    裁剪/预处理/归一化全部在 e1_encoder.extract_e1_features 内完成，
    与 E1 缓存生成代码一致。

    torch CUDA kernel 为异步提交：调用点用 perf_counter 计时时，
    必须在提取前后各做一次 cuda.synchronize() 才能计得真实 GPU 耗时
    （E0 的 ONNX session.run 自身阻塞同步，故原脚本无此语句）。
    sync 只影响计时口径，不改变任何输入/输出与决策逻辑。
    """

    if not boxes_xyxy:
        return []

    import torch as _torch_timing

    _torch_timing.cuda.synchronize()
    features = extract_e1_features(image, boxes_xyxy, encoder)
    _torch_timing.cuda.synchronize()
    return features


def compute_observation_quality(frame, box_xyxy, det_conf, temporal_value):
    """计算单帧观测的质量分量（不含identity_consistency，由调用方补齐）。

    - det_confidence：检测置信度，裁剪到[0,1]；
    - sharpness：人体裁剪灰度图Laplacian方差，var/(var+K)归一化；
    - completeness：人体框与画面的面积交比（越界/裁切越严重越低）；
    - temporal_value由调用方给出（跟踪目标用连续稳定帧数比例，
      搜索候选用track存活帧数比例），这里只做[0,1]裁剪。
    """

    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)

    if x2 > x1 and y2 > y1:
        box_area = (x2 - x1) * (y2 - y1)
        inter_w = max(0.0, min(x2, frame_width) - max(0.0, x1))
        inter_h = max(0.0, min(y2, frame_height) - max(0.0, y1))
        completeness = (inter_w * inter_h) / box_area
    else:
        completeness = 0.0

    crop_x1 = int(max(0.0, min(x1, frame_width - 1)))
    crop_y1 = int(max(0.0, min(y1, frame_height - 1)))
    crop_x2 = int(max(0.0, min(x2, frame_width)))
    crop_y2 = int(max(0.0, min(y2, frame_height)))

    sharpness = 0.0

    if crop_x2 > crop_x1 and crop_y2 > crop_y1:
        crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        sharpness = laplacian_var / (
            laplacian_var + args.quality_sharpness_k
        )

    det = min(max(float(det_conf), 0.0), 1.0)
    temporal = min(max(float(temporal_value), 0.0), 1.0)

    return {
        "det_confidence": det,
        "sharpness": sharpness,
        "completeness": min(max(completeness, 0.0), 1.0),
        "temporal_consistency": temporal,
    }


def weighted_quality_score(quality_components, identity_consistency):
    """按命令行权重合成质量分：

    q = w_det*det + w_sharp*sharp + w_complete*complete
        + w_temporal*temporal + w_identity*identity
    """

    return (
        args.quality_w_det * quality_components["det_confidence"]
        + args.quality_w_sharp * quality_components["sharpness"]
        + args.quality_w_complete * quality_components["completeness"]
        + args.quality_w_temporal
        * quality_components["temporal_consistency"]
        + args.quality_w_identity * identity_consistency
    )


# =========================================================
# 1. 读取命令行参数
# =========================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--tracker",
    choices=["byte", "bot"],
    default="bot",
    help="byte=ByteTrack，bot=BoT-SORT+ReID（默认，已验证基线）",
)

parser.add_argument(
    "--source",
    type=str,
    default="0",
    help='输入源："0"/"1"等纯数字为摄像头编号，其余为视频路径或流地址，默认0',
)

# ---- 模型与配置路径 ----
_REPO_ROOT = Path(__file__).resolve().parent.parent

parser.add_argument(
    "--yolo-weights",
    type=str,
    default=str(_REPO_ROOT / "weights" / "yolo26n.pt"),
    help="YOLO 检测器权重路径，默认 weights/yolo26n.pt",
)
parser.add_argument(
    "--reid-weights",
    type=str,
    default=str(_REPO_ROOT / "weights" / "osnet_x1_0_msmt17.pth"),
    help="OSNet ReID 权重路径，默认 weights/osnet_x1_0_msmt17.pth",
)
parser.add_argument(
    "--torchreid-path",
    type=str,
    default=str(_REPO_ROOT / "third_party" / "deep-person-reid"),
    help="deep-person-reid 源码目录（含 torchreid 包），默认 third_party/deep-person-reid",
)
parser.add_argument(
    "--tracker-config",
    type=str,
    default="",
    help="BoT-SORT/ByteTrack 配置文件路径；留空时按 --tracker 自动选择 configs/ 下默认配置",
)

parser.add_argument(
    "--log-file",
    type=str,
    default="logs/tracking_log.csv",
    help="逐帧实验日志CSV保存路径，默认logs/tracking_log.csv",
)

parser.add_argument(
    "--output-video",
    type=str,
    default="",
    help="可选：保存绘制结果视频的路径，默认不保存",
)

parser.add_argument(
    "--reid-threshold",
    type=float,
    default=0.25,
    help="重捕获最低ReID相似度，默认0.25",
)

parser.add_argument(
    "--reid-confirmations",
    type=int,
    default=3,
    help="重捕获需要连续确认的ReID次数，默认3",
)

parser.add_argument(
    "--reid-margin",
    type=float,
    default=0.07,
    help="多人时最佳候选与第二名的最小相似度差，默认0.07",
)

parser.add_argument(
    "--reid-interval",
    type=int,
    default=5,
    help="每隔多少帧运行一次独立ReID，默认5",
)

parser.add_argument(
    "--select-frame",
    type=int,
    default=None,
    help="固定视频自动选人帧号（从0开始），仅用于本地视频",
)

parser.add_argument(
    "--select-point",
    type=int,
    nargs=2,
    default=None,
    metavar=("X", "Y"),
    help="自动选人点击坐标，必须与--select-frame同时提供",
)

parser.add_argument(
    "--memory-mode",
    choices=["single", "prefix_multi", "prefix_minus"],
    default="single",
    help="single=固定单参考p0（V6.8基线）；"
    "prefix_multi=V6.11在线prefix_multi（V6.13 Q臂，全质量筛选）："
    "det_conf>=0.5/框在画面内/h>=50/w>=20/sim_to_p0>=0.60/连续跟踪，"
    "去冗余余弦<0.92，K=4含p0，p0永久，首失后冻结；"
    "prefix_minus=V6.13 Q-minus臂：其余完全相同，仅关闭上述4个观测质量门"
    "（连续Track结构门、去冗余、K=4、p0永久、首失冻结均保留）；默认single",
)

parser.add_argument(
    "--memory-capacity",
    type=int,
    default=5,
    help="多原型记忆最大容量K（含p0），默认5；起始默认值，未经实验标定",
)

# ---- V6.16：记忆保存策略（仅在 prefix_multi 采集块内分派）----
parser.add_argument(
    "--retention-mode",
    choices=["single", "first", "recent", "random", "diverse"],
    default="diverse",
    help="V6.16 记忆保存策略：diverse=V6.13 Q 原策略（默认，逐字节等价）；"
    "single=仅p0；first=最早3个合格观测；recent=最近3个(FIFO)；"
    "random=reservoir抽样3个（种子=random-seed-base+query-gt-id）",
)
parser.add_argument(
    "--query-gt-id",
    type=int,
    default=-1,
    help="V6.16：当前 query 的 GT ID（random 策略种子派生用），默认-1",
)
parser.add_argument(
    "--random-seed-base",
    type=int,
    default=20261007,
    help="V6.16：random 策略种子基数，默认20261007",
)

parser.add_argument(
    "--write-stable-frames",
    type=int,
    default=10,
    help="写入原型前同一目标ID需连续可见的稳定帧数，默认10；未经实验标定",
)

parser.add_argument(
    "--write-min-sim",
    type=float,
    default=0.60,
    help="写入下限：与更新前记忆的最高相似度下限，默认0.60；未经实验标定",
)

parser.add_argument(
    "--write-margin",
    type=float,
    default=0.10,
    help="写入分差：多人时目标分数相对其他人的最小差，默认0.10；未经实验标定",
)

parser.add_argument(
    "--write-min-interval",
    type=int,
    default=30,
    help="两次写入之间的最小帧间隔，默认30；未经实验标定",
)

parser.add_argument(
    "--write-dedup-thresh",
    type=float,
    default=0.85,
    help="去重阈值：与已有原型最高相似度达到该值则不写入，默认0.85；未经实验标定",
)

# ---- V3 quality模式参数（默认值未经实验标定，全部可配置并写入运行日志）----

parser.add_argument(
    "--verify-frames",
    type=int,
    default=15,
    help="quality模式：重捕获后VERIFYING验证窗口长度（帧），默认15",
)

parser.add_argument(
    "--quality-consensus-sim",
    type=float,
    default=0.60,
    help="quality模式：trusted原型共识票阈值，默认0.60与--write-min-sim一致（trusted级认同），未经gt53标定",
)

parser.add_argument(
    "--quality-min-votes",
    type=int,
    default=2,
    help="quality模式：正式身份确认所需的trusted共识票数，默认2",
)

parser.add_argument(
    "--quality-p0-strict-sim",
    type=float,
    default=0.60,
    help="quality模式：仅p0一个trusted原型时p0的严格门控相似度，默认0.60",
)

parser.add_argument(
    "--quality-min-score",
    type=float,
    default=0.5,
    help="quality模式：重捕获前TRACKING写入设为trusted所需的最低质量分，默认0.5；未经实验标定",
)

parser.add_argument(
    "--quality-w-det",
    type=float,
    default=0.2,
    help="质量分权重：检测置信度分量，默认0.2（等权，未标定）",
)

parser.add_argument(
    "--quality-w-sharp",
    type=float,
    default=0.2,
    help="质量分权重：清晰度分量，默认0.2（等权，未标定）",
)

parser.add_argument(
    "--quality-w-complete",
    type=float,
    default=0.2,
    help="质量分权重：完整性分量，默认0.2（等权，未标定）",
)

parser.add_argument(
    "--quality-w-temporal",
    type=float,
    default=0.2,
    help="质量分权重：时间一致性分量，默认0.2（等权，未标定）",
)

parser.add_argument(
    "--quality-w-identity",
    type=float,
    default=0.2,
    help="质量分权重：身份一致性分量，默认0.2（等权，未标定）",
)

parser.add_argument(
    "--quality-sharpness-k",
    type=float,
    default=500.0,
    help="清晰度归一化常数：sharpness=var/(var+K)，默认500；未经实验标定",
)

parser.add_argument(
    "--quality-temporal-window",
    type=int,
    default=10,
    help="时间一致性归一化窗口（帧）：temporal=min(1,稳定帧数/窗口)，默认10",
)

parser.add_argument(
    "--run-dir",
    type=str,
    default="",
    help="多原型实验输出目录（原型裁剪图+记忆更新日志），默认自动按时间戳生成",
)

parser.add_argument(
    "--reid-device",
    choices=["cpu", "cuda"],
    default="cuda",
    help="独立ReID推理设备：cpu=CPU对照，cuda=GPU（默认cuda）",
)

args = parser.parse_args()

if args.reid_confirmations < 1:
    parser.error("--reid-confirmations必须大于或等于1")

if args.reid_interval < 1:
    parser.error("--reid-interval必须大于或等于1")

# --select-frame和--select-point必须同时提供
if (args.select_frame is None) != (args.select_point is None):
    parser.error("--select-frame和--select-point必须同时提供")

if args.memory_capacity < 1:
    parser.error("--memory-capacity必须大于或等于1")

# 写入下限必须小于去重阈值，否则没有可写入区间
if args.write_min_sim >= args.write_dedup_thresh:
    parser.error("--write-min-sim必须小于--write-dedup-thresh")

# ---- V6.13 prefix_multi / prefix_minus 模式参数校验 ----
# Q 与 Q-minus 沿用 V6.9 质量筛选骨架（Q-minus 仅运行时关闭观测门），
# 无 VERIFYING/质量门参数
if args.memory_mode in ("prefix_multi", "prefix_minus"):
    pass  # 参数已由 argparse 与下方默认值保证


# =========================================================
# 1.1 解析输入源并读取视频元数据
# =========================================================

# 纯数字字符串按摄像头编号处理，其余按视频路径或流地址处理
if args.source.isdigit():
    track_source = int(args.source)
    is_camera_source = True
else:
    track_source = args.source
    is_camera_source = False

# 自动选人仅用于本地视频
if args.select_frame is not None and is_camera_source:
    parser.error("--select-frame/--select-point只用于本地视频")

if args.select_frame is not None and args.select_frame < 0:
    parser.error("--select-frame必须大于或等于0")

# 视频文件的FPS用于计算视频时间和保存输出视频
# 摄像头无法可靠获取FPS时，默认使用30
video_fps = 30.0

if not is_camera_source:
    metadata_capture = cv2.VideoCapture(track_source)

    if metadata_capture.isOpened():
        captured_fps = metadata_capture.get(cv2.CAP_PROP_FPS)
        metadata_capture.release()

        if captured_fps and captured_fps > 1e-3:
            video_fps = float(captured_fps)
        else:
            print("无法读取视频FPS，按30处理")
    else:
        print(f"警告：无法打开输入源：{track_source}")

print(
    f"输入源：{track_source}"
    f"（{'摄像头' if is_camera_source else '视频/流'}，FPS={video_fps:.2f}）"
)


# =========================================================
# 1.2 初始化CSV逐帧实验日志
# =========================================================

# memory相关分数均为“更新前记忆”的打分；
# memory_size也是本帧写入前的容量
CSV_FIELDS = [
    "frame_index",
    "video_time_sec",
    "state",
    "target_id",
    "candidate_id",
    "detection_conf",
    "target_similarity",
    "top1_id",
    "top1_similarity",
    "top2_id",
    "top2_similarity",
    "reacquire_hits",
    "reacquire_required",
    "event",
    "previous_target_id",
    "yolo_inference_ms",
    "reid_inference_ms",
    "reid_updated",
    "similarity_age_frames",
    "action",
    "frame_acquire_ms",
    "total_frame_ms",
    "processing_fps",
    "is_warmup",
    "memory_mode",
    "memory_size",
    "sim_eval_id",
    "target_sim_initial",
    "memory_best_sim",
    "memory_hit_proto_id",
    "memory_hit_proto_frame",
    "reid_device",
    "target_x1",
    "target_y1",
    "target_x2",
    "target_y2",
    # ---- V3 quality模式追加字段（single/multi模式下除verify_state外留空，
    #      保持旧字段与旧模式CSV完全兼容）----
    "verify_state",
    "verify_hits",
    "verify_required",
    "quality_score",
    "det_quality",
    "sharpness_quality",
    "completeness_quality",
    "temporal_quality",
    "identity_quality",
    "p0_similarity",
    "top2_proto_mean",
    "trusted_vote_count",
    "trusted_proto_count",
    "tentative_proto_count",
    "memory_update_allowed",
    "memory_update_reject_reason",
    "prototype_similarities",
]


def open_log_file(log_path_str):
    """创建父目录并打开CSV日志，写入表头。"""

    log_path = Path(log_path_str)

    # Windows路径可能包含中文或空格，pathlib可以正常处理
    if str(log_path.parent) not in ("", "."):
        log_path.parent.mkdir(parents=True, exist_ok=True)

    log_file = open(
        log_path,
        "w",
        encoding="utf-8-sig",
        newline="",
    )

    log_writer = csv.DictWriter(
        log_file,
        fieldnames=CSV_FIELDS,
    )
    log_writer.writeheader()
    log_file.flush()

    return log_file, log_writer


log_file, log_writer = open_log_file(args.log_file)
print(f"实验日志：{args.log_file}")


def write_log_row(row):
    """写入一行日志并立即flush，防止异常退出丢失数据。"""

    log_writer.writerow(row)
    log_file.flush()


# =========================================================
# 1.3 输出视频保存工具
# =========================================================

video_writer = None


def create_video_writer(output_path_str, frame_width, frame_height, fps):
    """按需创建VideoWriter，自动创建输出目录。"""

    output_path = Path(output_path_str)

    if str(output_path.parent) not in ("", "."):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    return cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (frame_width, frame_height),
    )


# =========================================================
# 1.4 多原型实验输出目录与记忆更新日志
# =========================================================

memory_log_file = None
memory_log_writer = None
run_dir = None

# quality模式的memory_log在V2字段后追加可信度信息字段
MEMORY_LOG_FIELDS_V2 = [
    "frame_index",
    "decision",
    "reason",
    "proto_id",
    "source_track_id",
    "pre_best_sim",
    "replaced_proto_id",
    "memory_size_after",
]

MEMORY_LOG_FIELDS_V3 = MEMORY_LOG_FIELDS_V2 + [
    "proto_trusted",
    "quality_score",
    "created_after_reacquire",
    "note",
]

# V6.13：prefix_multi(Q) / prefix_minus(Q-minus) 使用 V4 字段。
# 新增列全部为诊断记账，不参与任何决策：
#   gate_*_ok：各质量门对本帧观测的独立（shadow）判定结果，两臂都计算，
#              便于统计“每个门拒绝了多少观测”；
#   obs_gates_applied：True=Q（观测门实际生效），False=Q-minus（仅shadow）；
#   sim_to_p0_full/max_sim_existing_full：全精度（repr）余弦；
#   shadow_obs_reject_reason：若观测门生效，按 v71 同一优先级级联，
#              本观测会被哪个观测门拒绝（Q 臂即实际拒绝原因）。
MEMORY_LOG_FIELDS_V4 = MEMORY_LOG_FIELDS_V2 + [
    "gate_inside_frame_ok",
    "gate_min_size_ok",
    "gate_det_conf_ok",
    "gate_sim_p0_ok",
    "gate_continuous_track_ok",
    "obs_gates_applied",
    "sim_to_p0_full",
    "max_sim_existing_full",
    "shadow_obs_reject_reason",
]

if args.run_dir:
    run_dir = Path(args.run_dir)
elif args.memory_mode in ("prefix_multi", "prefix_minus"):
    # prefix 两臂自动生成 run 目录（需保存原型）；批处理始终显式 --run-dir
    run_dir = Path(
        "memory_runs"
    ) / f"run_{time.strftime('%Y%m%d_%H%M%S')}"

if run_dir is not None:
    run_dir.mkdir(parents=True, exist_ok=True)

    memory_log_file = open(
        run_dir / "memory_log.csv",
        "w",
        encoding="utf-8-sig",
        newline="",
    )

    if args.memory_mode == "single":
        # single无原型库更新：memory_log.csv只写V2表头、零数据行，
        # 另写NOT_APPLICABLE标记；不得伪造任何记忆事件。
        memory_log_writer = csv.DictWriter(
            memory_log_file, fieldnames=MEMORY_LOG_FIELDS_V2
        )
        memory_log_writer.writeheader()
        memory_log_file.flush()
        with open(
            run_dir / "MEMORY_LOG_NOT_APPLICABLE.flag",
            "w",
            encoding="utf-8",
        ) as _naf:
            _naf.write(
                "single模式无原型库更新；memory_log.csv仅含表头，"
                "零记忆事件（not_applicable，非伪造空数据）\n"
            )
    elif args.memory_mode in ("prefix_multi", "prefix_minus"):
        # V6.13 Q / Q-minus 统一使用 V4 诊断字段
        memory_log_writer = csv.DictWriter(
            memory_log_file, fieldnames=MEMORY_LOG_FIELDS_V4
        )
        memory_log_writer.writeheader()
        memory_log_file.flush()
    else:
        # quality/isolated 为脚本保留的历史模式，V6.13 不运行
        memory_log_writer = csv.DictWriter(
            memory_log_file, fieldnames=MEMORY_LOG_FIELDS_V3
        )
        memory_log_writer.writeheader()
        memory_log_file.flush()

    print(f"实验输出目录：{run_dir}")

    # 全部参数与运行配置写入params.json（所有模式一致，便于审计
    # 与param_hash核对；纯记账，不参与任何算法判断）
    with open(
        run_dir / "params.json",
        "w",
        encoding="utf-8",
    ) as _params_file:
        json.dump(
            vars(args),
            _params_file,
            indent=2,
            ensure_ascii=True,
        )
    print(f"运行参数已写入：{run_dir / 'params.json'}")

    # V6.7：目标参考图与初始特征 npy 写入本次独立 run 目录，
    # 不再写仓库根目录（仅输出路径变化，内容与原逻辑一致）。
    target_reference_path = str(run_dir / "target_reference.jpg")
    target_feature_path = str(run_dir / "target_feature.npy")


# V3.1诊断日志：每个ReID checkpoint记录全部候选人评分明细。
# 纯日志：不参与任何判断分支，不影响single/multi/quality的
# 算法结果与运行状态；仅在run_dir存在时创建。
#
# V6.13 日志修复（仅新增列 + 修正 p0_similarity 语义；决策代码不变）：
#   p0_similarity            —— 修复：真实 p0 余弦，全精度 repr
#                               （v71/v72 误写为 best_proto_source_frame）；
#   best_proto_id            —— 决策命中的原型 ID（新增单列）；
#   best_proto_source_frame  —— 决策命中原型的来源帧（新增单列）；
#   decision_best_sim_full   —— 实际用于阈值/margin 判定的全精度 max 分；
#   decision_sims_full       —— 决策时刻（本帧任何插入之前）对“评分时
#                               原型集合”的逐原型全精度余弦 JSON；
#   bank_proto_ids/bank_source_frames/bank_version —— 评分时原型集合快照；
#   prototype_similarities_post_write_4dp —— CSV写出时对当前库（可能已含
#                               同帧新原型）重算的 4dp 分，仅诊断分列，
#                               不得当作决策分数。
CANDIDATE_SCORING_FIELDS = [
    "frame_index",
    "state",
    "candidate_track_id",
    "target_id",
    "prototype_similarities",
    "p0_similarity",
    "max_trusted_similarity",
    "top2_proto_mean",
    "trusted_vote_count",
    "candidate_rank",
    "candidate_margin",
    "threshold_ok",
    "margin_ok",
    "consensus_ok",
    "det_confidence",
    "sharpness",
    "completeness",
    "temporal_consistency",
    "identity_consistency",
    "quality_score",
    "confirmation_count",
    "decision_reason",
    # ---- V6.13 修复列 ----
    "best_proto_id",
    "best_proto_source_frame",
    "decision_best_sim_full",
    "decision_sims_full",
    "bank_proto_ids",
    "bank_source_frames",
    "bank_version",
    "prototype_similarities_post_write_4dp",
]

candidate_scoring_file = None
candidate_scoring_writer = None

if run_dir is not None:
    candidate_scoring_file = open(
        run_dir / "candidate_scoring_log.csv",
        "w",
        encoding="utf-8-sig",
        newline="",
    )
    candidate_scoring_writer = csv.DictWriter(
        candidate_scoring_file,
        fieldnames=CANDIDATE_SCORING_FIELDS,
    )
    candidate_scoring_writer.writeheader()
    candidate_scoring_file.flush()


# =========================================================
# V6.15：完整候选日志（纯增量日志，不参与任何判断分支；
# 不修改任何既有日志字段、写入时机或在线决策路径）
# =========================================================
FULL_CANDIDATE_FIELDS = [
    "run_id",
    "query_gt_id",
    "frame_index",
    "gt_frame",
    "state_before_scoring",
    "state_after_scoring",
    "search_episode_id",
    "candidate_track_id",
    "x1", "y1", "x2", "y2",
    "box_width", "box_height",
    "box_source",
    "box_source_frame",
    "det_confidence",
    "feature_source_frame",
    "feature_reused",
    "bank_version",
    "bank_proto_ids",
    "bank_source_frames",
    "bank_K",
    "p0_similarity",
    "all_proto_sims_full",
    "best_score",
    "best_proto_id",
    "best_proto_source_frame",
    "candidate_rank",
    "frame_top1_score",
    "frame_top2_score",
    "frame_margin",
    "threshold_ok",
    "margin_ok",
    "confirmation_hits_after",
    "final_accept_this_frame",
    "missing_reason",
]

full_candidate_file = None
full_candidate_writer = None

if run_dir is not None:
    full_candidate_file = open(
        run_dir / "full_candidate_log.csv",
        "w",
        encoding="utf-8-sig",
        newline="",
    )
    full_candidate_writer = csv.DictWriter(
        full_candidate_file,
        fieldnames=FULL_CANDIDATE_FIELDS,
    )
    full_candidate_writer.writeheader()
    full_candidate_file.flush()


# ---- V6.16：合格观测池日志 + 完整特征落盘 ----
# 纯增量：仅 prefix_multi 臂在 q_pass（合格观测）时记录并 np.save 特征。
# 不参与任何判断分支；memory_log / run_summary 结构不变。
OBS_POOL_FIELDS = [
    "frame_index",
    "track_id",
    "x1",
    "y1",
    "x2",
    "y2",
    "det_conf",
    "sim_to_p0",
    "max_sim_existing",
    "pool_n",
    "retention_decision",
    "reason",
    "reservoir_j",
    "proto_ids_after",
    "feature_file",
]

obs_pool_file = None
obs_pool_writer = None
obs_pool_dir = None

if run_dir is not None:
    obs_pool_dir = run_dir / "obs_pool"
    obs_pool_dir.mkdir(parents=True, exist_ok=True)
    obs_pool_file = open(
        run_dir / "obs_pool_log.csv",
        "w",
        encoding="utf-8-sig",
        newline="",
    )
    obs_pool_writer = csv.DictWriter(
        obs_pool_file,
        fieldnames=OBS_POOL_FIELDS,
    )
    obs_pool_writer.writeheader()
    obs_pool_file.flush()


def write_memory_log(row):
    """写入一条记忆更新日志并flush。"""
    if memory_log_writer is None:
        return

    memory_log_writer.writerow(row)
    memory_log_file.flush()


# =========================================================
# 1b. 重捕获确认状态机（纯状态转移函数）
# =========================================================
# Protocol Deviation D2 修复：旧实现同候选门控失败时冻结hits，
# 违反"连续3次确认"规范。此函数统一在线与离线replay语义，
# 定义在独立模块 reacquire_state_machine.py 中，避免实现漂移。

from reacquire_state_machine import (
    update_reacquire_confirmation,
    REACQUIRE_TRANSITIONS,
)

# 状态机日志字段与文件
STATE_MACHINE_FIELDS = [
    "frame_index", "search_episode_id", "state", "transition",
    "best_candidate_id", "threshold_ok", "margin_ok", "gate_pass",
    "pending_id_before", "hits_before", "similarity_before",
    "pending_id_after", "hits_after", "similarity_after",
    "reset_reason", "confirmation_emitted",
]

state_machine_file = None
state_machine_writer = None
if run_dir is not None:
    state_machine_file = open(
        run_dir / "state_machine_log.csv",
        "w",
        encoding="utf-8-sig",
        newline="",
    )
    state_machine_writer = csv.DictWriter(
        state_machine_file,
        fieldnames=STATE_MACHINE_FIELDS,
    )
    state_machine_writer.writeheader()
    state_machine_file.flush()


def write_state_machine_log(row):
    if state_machine_writer is None:
        return
    state_machine_writer.writerow(row)
    state_machine_file.flush()


# search episode 计数器：每个TARGET_LOST开启新episode
search_episode_counter = 0


# =========================================================
# 2. 根据参数选择跟踪器
# =========================================================

_CONFIGS_DIR = _REPO_ROOT / "configs"

if args.tracker_config:
    tracker_config = args.tracker_config
elif args.tracker == "byte":
    tracker_config = str(_CONFIGS_DIR / "bytetrack.yaml")
    tracker_name = "ByteTrack"
else:
    # botsort_reid.yaml中with_reid: True，BoT-SORT内部关联使用ReID。
    # 该内部 ReID 基于 YOLO 检测器特征，用于数据关联、减少 ID 切换；
    # 与下方独立的 E1 OSNet 身份 ReID（cuda:0）是两套不同的模型，
    # 不要混淆两者的作用与设备配置。
    tracker_config = str(_CONFIGS_DIR / "botsort_reid.yaml")
    tracker_name = "BoT-SORT + ReID"

print(f"当前跟踪器：{tracker_name}（配置：{tracker_config}）")


# =========================================================
# 3. 加载YOLO和ReID模型
# =========================================================

# YOLO 检测器权重
_yolo_w = Path(args.yolo_weights)
if not _yolo_w.exists():
    raise FileNotFoundError(
        f"YOLO 权重不存在：{_yolo_w}\n"
        f"请通过 --yolo-weights 指定路径，或将权重放到 {_REPO_ROOT / 'weights'} 目录。"
    )
model = YOLO(str(_yolo_w))

# 独立外部 ReID 模型：E1 OSNet（仅 CUDA）。
# 构建/权重/预处理/归一化逐字对齐 V6.6 E1 缓存生成代码，
# fp16=False，float32，cuda:0。
if args.reid_device != "cuda":
    raise SystemExit(
        "OSNet 身份重捕获模块要求 --reid-device cuda（CUDA 实跑）。"
    )

import torch as _torch_e1

if not _torch_e1.cuda.is_available():
    raise RuntimeError(
        "CUDA 不可用：OSNet 身份重捕获模块要求在 cuda:0 上完成特征提取。"
    )

_reid_w = Path(args.reid_weights)
_torchreid_p = Path(args.torchreid_path)
if not _reid_w.exists():
    raise FileNotFoundError(
        f"OSNet 权重不存在：{_reid_w}\n"
        f"请通过 --reid-weights 指定路径。"
    )
if not _torchreid_p.exists():
    raise FileNotFoundError(
        f"deep-person-reid 源码目录不存在：{_torchreid_p}\n"
        f"请通过 --torchreid-path 指定路径。"
    )

e1_embed_fn, e1_ncls, e1_model = build_e1(
    weights_path=str(_reid_w),
    torchreid_path=str(_torchreid_p),
)
assert e1_ncls == 4101, f"E1 类别数异常：{e1_ncls} != 4101"
reid_encoder = e1_embed_fn

_e1_device_name = _torch_e1.cuda.get_device_name(0)
print(
    f"独立ReID推理后端：E1 OSNet-x1.0 MSMT17-combineall "
    f"(num_classes={e1_ncls})，设备 cuda:0（{_e1_device_name}），"
    f"float32，外部L2（GPU模式）"
)


# =========================================================
# 3.1 ReID正式预热（不写CSV、不动记忆、不影响状态机）
# =========================================================
# 目的：
# - CUDA：触发cuDNN/CUDA kernel的首次JIT编译与缓存加载
#   （E1 OSNet 为 torch 模型；预热同样经过 safe_crop+torchreid
#     test transform+model.forward+外部L2 的完整路径）
# 预热结果单独记录为cold_start_reid_ms，正式统计中排除预热。
# 预热使用合法尺寸的虚拟输入（480x640图像+1个虚拟框），
# 与正式推理走完全相同的extract_reid_features路径，
# 不写CSV、不写日志、不更新memory、不影响state machine。

REID_WARMUP_RUNS = 10  # 预热次数
cold_start_reid_ms = None  # 首次ReID调用（冷启动）耗时
reid_warmup_times = []     # 后续预热调用耗时（用于诊断）

_warmup_frame = np.zeros((480, 640, 3), dtype=np.uint8)
_warmup_box = [[200, 100, 440, 460]]  # xyxy格式，1个虚拟人框

for _warmup_i in range(REID_WARMUP_RUNS):
    _t0 = time.perf_counter()
    _ = extract_reid_features(
        _warmup_frame,
        _warmup_box,
        reid_encoder,
    )
    if args.reid_device == "cuda":
        # CUDA异步执行：必须同步才能拿到真实耗时
        import torch as _torch_sync
        _torch_sync.cuda.synchronize()
    _dt = (time.perf_counter() - _t0) * 1000.0
    if _warmup_i == 0:
        cold_start_reid_ms = _dt
    else:
        reid_warmup_times.append(_dt)

print(
    f"ReID预热完成：{REID_WARMUP_RUNS}次，"
    f"cold_start={cold_start_reid_ms:.2f}ms，"
    f"后续预热均值={sum(reid_warmup_times)/max(len(reid_warmup_times),1):.2f}ms"
)

# 正式统计：所有非预热的真实ReID调用耗时
reid_times_list = []


# =========================================================
# 4. 初始化目标身份状态
# =========================================================

# 当前锁定的临时跟踪ID
target_id = None

# 给人查看的目标参考图像
target_reference = None

# 给程序比较的初始身份特征（即记忆中的p0）
target_feature = None

# 身份记忆：每次新运行从空记忆开始，不加载其他实验的特征
# single/prefix_multi 均使用 MemoryBank（p0 + 普通原型，无 trusted 区分）
memory = MemoryBank(
    capacity=args.memory_capacity,
    feature_dim=512,
)

# 当前画面中每个Track ID与记忆的相似度（更新前打分）
similarity_by_id = {}

# 重捕获候选人的Track ID、连续确认次数和最近相似度
reacquire_candidate_id = None
reacquire_candidate_hits = 0
reacquire_candidate_similarity = None

# 重捕获成功后，用于短时间显示"旧ID -> 新ID"提示
reacquired_from_id = None
reacquired_banner_frames = 0

# 参考图像和身份特征的保存位置（V6.8：必须由 --run-dir 提供，
# 在上方 run_dir 块内改写到本次独立运行目录）
if run_dir is None:
    raise SystemExit("V6.8 实跑必须通过 --run-dir 指定独立运行目录。")
assert "target_reference_path" in dir() and "target_feature_path" in dir(), (
    "run_dir 已提供但参考图/特征路径未被重写"
)

# 外部 ReID 在 GPU 上运行；不必每一帧都计算
reid_interval = args.reid_interval
frame_counter = 0

# 重捕获规则阈值（默认值保持不变）
reid_threshold = args.reid_threshold
reid_confirmations = args.reid_confirmations
reid_margin = args.reid_margin

print(
    "重捕获参数："
    f"阈值={reid_threshold:.2f}，"
    f"连续确认={reid_confirmations}次，"
    f"多人分差={reid_margin:.2f}，"
    f"ReID间隔={reid_interval}帧"
)

print(
    f"记忆模式：{args.memory_mode}"
    + (
        f"，容量={args.memory_capacity}，"
        f"稳定帧数={args.write_stable_frames}，"
        f"写入下限={args.write_min_sim:.2f}，"
        f"写入分差={args.write_margin:.2f}，"
        f"最小间隔={args.write_min_interval}，"
        f"去重阈值={args.write_dedup_thresh:.2f}"
        if args.memory_mode == "multi"
        else (
            f"，容量={args.memory_capacity}，"
            f"验证窗口={args.verify_frames}帧，"
            f"共识阈值={args.quality_consensus_sim:.2f}，"
            f"共识票数={args.quality_min_votes}，"
            f"p0严格门控={args.quality_p0_strict_sim:.2f}，"
            f"trusted质量门={args.quality_min_score:.2f}，"
            f"权重(det/sharp/comp/temp/ident)="
            f"{args.quality_w_det:.2f}/{args.quality_w_sharp:.2f}/"
            f"{args.quality_w_complete:.2f}/"
            f"{args.quality_w_temporal:.2f}/"
            f"{args.quality_w_identity:.2f}"
            if args.memory_mode == "quality"
            else (
                f"，容量={args.memory_capacity}，"
                f"写入下限={args.write_min_sim:.2f}，"
                f"写入分差={args.write_margin:.2f}，"
                f"最小间隔={args.write_min_interval}，"
                f"去重阈值={args.write_dedup_thresh:.2f}，"
                f"trusted质量门={args.quality_min_score:.2f}，"
                f"重捕获后trusted冻结只写tentative（不升级）"
                if args.memory_mode == "isolated"
                else "（固定单参考，不在线更新）"
            )
        )
    )
)

# ---- V1基线状态 ----

# 目标是否处于丢失状态（已确认后消失，需要ReID重新验证才能恢复）
target_lost = False

# 上次执行独立ReID的帧编号，用于计算similarity_age_frames
last_reid_frame = -1

# 程序启动时间，摄像头日志的时间基准
program_start_time = time.perf_counter()

# 主窗口左下角显示的上一帧处理FPS
display_fps = 0.0

# 退出方式：""=未退出, "video_ended", "q_key", "auto_select_failed", "interrupted"
exit_reason = ""

# 预热帧数：前N帧标记为warmup，排除出稳定FPS统计
WARMUP_FRAMES = 10
stable_frame_count = 0
stable_start_time = None

# 自动选人状态
auto_select_done = False
auto_select_failed = False

# 最后一帧的状态和action，用于结束日志
last_state = "SELECTING"
last_action = ""

# V6.11 prefix_multi：上一帧 target_id（连续跟踪判定）
_prev_target_id = None

# ---- 多原型记忆写入状态 ----

# 同一目标ID连续可见的稳定帧数
stable_visible_frames = 0

# 上次写入原型的帧号
last_write_frame = -(10**9)

# ---- V6.11 prefix_multi 专用状态 ----
# prefix_multi：首次 TARGET_LOST 后永久冻结原型库，不再写入
prefix_frozen = False
prefix_has_first_loss = False
prefix_freeze_frame = None  # 冻结发生的 frame_index

# V6.16：保存策略状态（random 的 rng 与合格观测池计数）
retention_rng = (
    np.random.default_rng(args.random_seed_base + args.query_gt_id)
    if args.retention_mode == "random" else None
)
retention_pool_n = 0

# V6.13：prefix 两臂集合（Q=prefix_multi，Q-minus=prefix_minus）
PREFIX_MODES = ("prefix_multi", "prefix_minus")

# V6.13：原型库版本号（p0 建立=1，每接受一个非 p0 原型 +1）。
# 纯记账：候选日志保存评分时刻的 bank_version 与原型集合快照。
bank_version = 0

# V6.9 质量筛选与去冗余规则（在线可观测信号，禁用 GT/人工映射）
PREFIX_QUALITY = dict(
    det_conf_min=0.5,
    sim_to_p0_min=0.60,
    box_h_min=50,
    box_w_min=20,
    require_inside_frame=True,
    require_continuous_track=True,
    dedup_sim_max=0.92,
)
# 帧尺寸由实际输入决定（gate_inside_ok 内从 frame.shape 取宽高），
# 发布版不再写死 640x480。
# 原型采集额外开销（逐帧目标特征提取，非 ReID checkpoint）
prefix_collect_times = []


# ---- V3 quality模式状态 ----

# 是否处于VERIFYING验证窗口（重捕获成功后、进入TRACKING前）
verifying = False

# VERIFYING窗口内已稳定跟随的帧数
verify_hits = 0

# VERIFYING验证通过后需要执行的升级动作标记
verify_pass_pending = False

# 本次运行是否已发生过重捕获
# quality：决定VERIFYING；isolated：决定后续写入是tentative（trusted冻结）
has_reacquired_once = False

# isolated模式：重捕获后trusted记忆一次性冻结标记（只记一条冻结日志）
trusted_freeze_logged = False

# 每个Track ID首次出现的帧号（用于搜索候选的时间一致性估计）
track_first_seen = {}


# =========================================================
# 5. 启动检测和跟踪
# =========================================================

results = model.track(
    source=track_source,
    device=0,
    classes=[0],          # 只检测person类别
    conf=0.5,
    tracker=tracker_config,
    show=False,
    save=False,
    stream=True,
    verbose=False,
)


# =========================================================
# 6. 创建OpenCV窗口并绑定鼠标事件
# =========================================================

window_name = f"Robot Eye - {tracker_name}"
reference_window_name = "Target Reference"

cv2.namedWindow(window_name)
cv2.setMouseCallback(window_name, on_mouse)


# =========================================================
# 7. 逐帧处理（显式迭代器，修复计时）
# =========================================================

# 显式迭代器：在next()前开始计时，包含等待输入+预处理+检测+跟踪
results_iter = iter(results)

try:
    while True:

        # ---- 计时起点：获取本帧结果的耗时 ----
        # 包含等待输入、预处理、YOLO检测和跟踪
        frame_acquire_start = time.perf_counter()

        result = next(results_iter, None)

        frame_acquire_end = time.perf_counter()
        frame_acquire_ms = (
            (frame_acquire_end - frame_acquire_start) * 1000.0
        )

        # 视频文件自然播完
        if result is None:
            if not exit_reason:
                exit_reason = "video_ended"
            break

        # 摄像头偶发空帧保护
        if result.orig_img is None:
            print("当前帧读取失败，跳过")
            continue

        # 获取没有绘制检测框的原始画面
        frame = result.orig_img.copy()
        boxes = result.boxes

        frame_counter += 1

        # 日志帧编号从0开始
        frame_index = frame_counter - 1

        # 本帧的关键事件和重捕获前的旧ID，默认无事件
        event = ""
        previous_target_id = ""

        # 本帧虚拟控制指令（在后面的状态/绘制分支中赋值）
        action = ""

        # 本帧独立ReID特征提取的耗时，未运行时为0
        reid_inference_ms = 0.0

        # reid_updated表示“本帧执行了独立特征提取”，
        # 不作为允许累计重捕获确认次数的依据
        # （确认计数只在周期ReID块内部发生）
        reid_updated = False

        # 本帧周期ReID评分结果（选人帧无周期评分，为空）
        new_similarity_by_id = {}

        # V6.15：checkpoint 帧评分前快照（仅 full_candidate_log 使用，
        # 不参与任何判断分支）。非 checkpoint 帧保持 None。
        _fc_snapshot = None

        # 本帧目标的新鲜有效特征（用于多原型写入）
        fresh_target_feature = None

        # 本帧各Track ID的记忆打分明细（更新前）
        # tid -> (best_sim, p0_sim, proto_id, proto_source_frame)
        memory_eval_by_id = {}

        # 优先从Ultralytics读取YOLO纯推理耗时，读不到则留空
        # 注意：不重复叠加到frame_acquire_ms中
        yolo_inference_ms = ""
        speed_info = getattr(result, "speed", None)

        if isinstance(speed_info, dict):
            speed_inference = speed_info.get("inference")

            if speed_inference is not None:
                yolo_inference_ms = round(float(speed_inference), 2)

        # 当前帧的跟踪结果
        track_ids = []
        coordinates = []
        confidences = []

        if boxes is not None and boxes.id is not None:
            track_ids = boxes.id.int().cpu().tolist()
            coordinates = boxes.xyxy.int().cpu().tolist()
            confidences = boxes.conf.cpu().tolist()

        # quality/isolated模式：记录每个Track ID首次出现帧，
        # 用于搜索候选的时间一致性估计（不参与任何判定阈值）
        if args.memory_mode in ("quality", "isolated"):
            for track_id_item in track_ids:
                if track_id_item not in track_first_seen:
                    track_first_seen[track_id_item] = frame_index

        # =====================================================
        # 7.1 固定视频自动选人
        # =====================================================

        if (
            args.select_frame is not None
            and not auto_select_done
            and frame_index == args.select_frame
        ):
            # 复用鼠标选人的框匹配规则
            clicked_point = tuple(args.select_point)
            auto_select_done = True

        # =====================================================
        # 8. 根据鼠标点击/自动选人选择目标并建立身份记忆
        # =====================================================

        if clicked_point is not None:

            # 只有尚未选择目标时，点击才用于选择
            if target_id is None:
                click_x, click_y = clicked_point

                # 记录所有包含点击点的人体框
                hit_indices = []

                for i, (x1, y1, x2, y2) in enumerate(coordinates):
                    if x1 <= click_x <= x2 and y1 <= click_y <= y2:
                        hit_indices.append(i)

                if hit_indices:

                    # 如果多个框重叠，选择中心离点击位置最近的框
                    selected_index = min(
                        hit_indices,
                        key=lambda i: (
                            (
                                (coordinates[i][0] + coordinates[i][2])
                                / 2.0
                                - click_x
                            )
                            ** 2
                            + (
                                (coordinates[i][1] + coordinates[i][3])
                                / 2.0
                                - click_y
                            )
                            ** 2
                        ),
                    )

                    # 保存选中的原始检测框
                    original_target_box = coordinates[selected_index]
                    candidate_target_id = track_ids[selected_index]

                    # -------------------------------------------------
                    # 提取目标的初始ReID身份特征
                    # -------------------------------------------------

                    reid_start_time = time.perf_counter()

                    selected_features = extract_reid_features(
                        frame,
                        [original_target_box],
                        reid_encoder,
                    )

                    reid_inference_ms += (
                        time.perf_counter() - reid_start_time
                    ) * 1000.0

                    # 初次选人执行了特征提取，标记reid_updated
                    reid_updated = True
                    last_reid_frame = frame_index

                    candidate_feature = (
                        selected_features[0]
                        if selected_features
                        else None
                    )

                    if candidate_feature is not None:
                        # 特征提取成功，正式锁定目标
                        target_id = candidate_target_id
                        target_feature = candidate_feature

                        # 手动选择新目标时，清空旧的重捕获计数
                        (reacquire_candidate_id,
                         reacquire_candidate_hits,
                         reacquire_candidate_similarity,
                         _, _) = update_reacquire_confirmation(
                            reacquire_candidate_id,
                            reacquire_candidate_hits,
                            None, False, "manual_reset",
                        )
                        reacquired_from_id = None
                        reacquired_banner_frames = 0
                        target_lost = False
                        stable_visible_frames = 0

                        np.save(
                            target_feature_path,
                            target_feature,
                        )

                        # 建立身份记忆：p0永久保留，不更新、不替换
                        memory.reset()
                        if args.memory_mode in ("quality", "isolated"):
                            # p0质量分量（identity/temporal记1.0：
                            # p0是锚点，永久trusted，不受质量门约束）
                            p0_quality = compute_observation_quality(
                                frame,
                                original_target_box,
                                confidences[selected_index],
                                temporal_value=1.0,
                            )
                            p0_quality["identity_consistency"] = 1.0
                            p0_quality["quality_score"] = (
                                weighted_quality_score(
                                    p0_quality,
                                    1.0,
                                )
                            )
                            memory.set_initial(
                                candidate_feature,
                                frame_index,
                                candidate_target_id,
                                quality=p0_quality,
                            )
                            has_reacquired_once = False
                            verifying = False
                            verify_hits = 0
                            verify_pass_pending = False
                        else:
                            memory.set_initial(
                                candidate_feature,
                                frame_index,
                                candidate_target_id,
                            )
                            # V6.13：p0 建立，bank_version=1（纯记账）
                            bank_version = 1

                        # 特征与自身的相似度是1
                        similarity_by_id = {
                            target_id: 1.0,
                        }

                        print(
                            "目标身份特征建立成功，"
                            f"维度：{target_feature.shape}，"
                            f"已保存：{target_feature_path}"
                        )

                        # -------------------------------------------------
                        # 裁剪并保存目标参考图
                        # -------------------------------------------------

                        x1, y1, x2, y2 = original_target_box

                        frame_height, frame_width = frame.shape[:2]

                        # 限制坐标不能超出图像
                        x1 = max(0, min(x1, frame_width - 1))
                        x2 = max(0, min(x2, frame_width))
                        y1 = max(0, min(y1, frame_height - 1))
                        y2 = max(0, min(y2, frame_height))

                        if x2 > x1 and y2 > y1:

                            # 图像索引顺序是[y, x]
                            # 使用未绘制框和文字的原始图像裁剪
                            target_reference = frame[
                                y1:y2,
                                x1:x2,
                            ].copy()

                            saved_successfully = cv2.imwrite(
                                target_reference_path,
                                target_reference,
                            )

                            if saved_successfully:
                                print(
                                    "目标参考图像已保存："
                                    f"{target_reference_path}"
                                )
                            else:
                                print("目标参考图像保存失败")

                            # multi模式下把p0裁剪图保存进实验目录
                            if run_dir is not None:
                                cv2.imwrite(
                                    str(
                                        run_dir
                                        / f"proto_0_frame_{frame_index}"
                                        f"_track_{candidate_target_id}.jpg"
                                    ),
                                    target_reference,
                                )

                            # 显示目标参考图
                            cv2.imshow(
                                reference_window_name,
                                target_reference,
                            )

                        else:
                            target_reference = None
                            print("目标检测框无效，无法裁剪参考图像")

                        event = "TARGET_SELECTED"

                        print(
                            f"鼠标选中目标，锁定Track ID：{target_id}"
                        )

                    else:
                        # 特征提取失败，不进入已锁定状态
                        # 清理未完成的选择，允许重新选择
                        print("目标身份特征提取失败，未锁定目标")

                        if args.select_frame is not None:
                            # 自动评测选人失败，记录失败并停止
                            event = "SELECTION_FAILED"
                            auto_select_failed = True
                            exit_reason = "auto_select_failed"

                else:
                    print("没有点击到人体检测框，请重新点击")

                    if args.select_frame is not None:
                        # 自动选人未命中有效人体框
                        event = "SELECTION_FAILED"
                        auto_select_failed = True
                        exit_reason = "auto_select_failed"

            else:
                if args.select_frame is None:
                    print("当前已有锁定目标；如需更换，请先按R键")

            # 当前点击处理完毕
            clicked_point = None

        # 自动选人失败则停止评测
        if auto_select_failed:
            break

        # =====================================================
        # 8.1 候选消失保护：搜索阶段候选人消失则清零
        # =====================================================

        if (
            target_lost
            and reacquire_candidate_id is not None
            and reacquire_candidate_id not in track_ids
        ):
            _sm_before = (reacquire_candidate_id,
                          reacquire_candidate_hits,
                          reacquire_candidate_similarity)
            (reacquire_candidate_id,
             reacquire_candidate_hits,
             reacquire_candidate_similarity,
             _, _sm_reset) = update_reacquire_confirmation(
                reacquire_candidate_id,
                reacquire_candidate_hits,
                None, False, "candidate_vanished",
            )
            write_state_machine_log({
                "frame_index": frame_index,
                "search_episode_id": search_episode_counter,
                "state": state,
                "transition": "candidate_vanished",
                "best_candidate_id": "",
                "threshold_ok": "",
                "margin_ok": "",
                "gate_pass": False,
                "pending_id_before": _sm_before[0] if _sm_before[0] is not None else "",
                "hits_before": _sm_before[1],
                "similarity_before": _sm_before[2] if _sm_before[2] is not None else "",
                "pending_id_after": "",
                "hits_after": 0,
                "similarity_after": "",
                "reset_reason": _sm_reset,
                "confirmation_emitted": False,
            })

        # =====================================================
        # 8.2 目标丢失检测：已确认目标ID消失时进入丢失状态
        # =====================================================

        if (
            target_id is not None
            and not target_lost
            and target_id not in track_ids
        ):
            target_lost = True
            stable_visible_frames = 0

            # V6.11 prefix_multi：首次 TARGET_LOST 永久冻结原型库
            # V6.13：Q 与 Q-minus 均在首次 TARGET_LOST 冻结
            if args.memory_mode in PREFIX_MODES and not prefix_has_first_loss:
                prefix_frozen = True
                prefix_has_first_loss = True
                prefix_freeze_frame = frame_index
                write_memory_log({
                    "frame_index": frame_index,
                    "decision": "frozen",
                    "reason": "first_target_lost_prefix_freeze",
                    "proto_id": "",
                    "source_track_id": target_id if target_id is not None else "",
                    "pre_best_sim": "",
                    "replaced_proto_id": "",
                    "memory_size_after": memory.size,
                })
                print(
                    f"prefix_multi 原型库于 fi={frame_index} (GT{frame_index+1}) "
                    f"首次 TARGET_LOST 后永久冻结，原型数={memory.size}"
                )

            # D2修复：TARGET_LOST时显式清零重捕获确认状态，
            # 不再依赖"上一帧TRACKING已清零"
            _sm_before = (reacquire_candidate_id,
                          reacquire_candidate_hits,
                          reacquire_candidate_similarity)
            (reacquire_candidate_id,
             reacquire_candidate_hits,
             reacquire_candidate_similarity,
             _, _sm_reset) = update_reacquire_confirmation(
                reacquire_candidate_id,
                reacquire_candidate_hits,
                None, False, "target_lost",
            )
            # 开启新的search episode
            search_episode_counter += 1
            # D2: TARGET_LOST 始终写状态机日志（即使状态已干净），
            # 以保证 search_episode 边界可审计
            write_state_machine_log({
                "frame_index": frame_index,
                "search_episode_id": search_episode_counter,
                "state": state,
                "transition": "target_lost",
                "best_candidate_id": "",
                "threshold_ok": "",
                "margin_ok": "",
                "gate_pass": False,
                "pending_id_before": _sm_before[0] if _sm_before[0] is not None else "",
                "hits_before": _sm_before[1],
                "similarity_before": _sm_before[2] if _sm_before[2] is not None else "",
                "pending_id_after": "",
                "hits_after": 0,
                "similarity_after": "",
                "reset_reason": _sm_reset,
                "confirmation_emitted": False,
            })

            if event == "":
                event = "TARGET_LOST"

            # quality模式：VERIFYING期间跟随的track消失 = 验证失败，
            # 回滚到搜索状态；期间冻结未写，记忆不受影响
            if verifying:
                verify_hits_at_rollback = verify_hits
                verifying = False
                verify_hits = 0

                # V3新口径：验证窗口内track消失=验证失败，
                # 事件记VERIFY_FAILED而非TARGET_LOST
                if event == "TARGET_LOST":
                    event = "VERIFY_FAILED"

                write_memory_log(
                    {
                        "frame_index": frame_index,
                        "decision": "rollback",
                        "reason": "verify_failed_track_vanished",
                        "proto_id": "",
                        "source_track_id": target_id,
                        "pre_best_sim": "",
                        "replaced_proto_id": "",
                        "memory_size_after": memory.size,
                        "proto_trusted": "",
                        "quality_score": "",
                        "created_after_reacquire": "",
                        "note": f"verify_hits={verify_hits_at_rollback}",
                    }
                )
                print("VERIFYING验证失败：候选Track消失，回滚搜索状态")

            print(
                f"目标Track ID {target_id} 丢失，"
                f"进入搜索状态"
            )

        # =====================================================
        # 9. 每隔若干帧计算当前所有人的身份相似度
        # =====================================================

        if (
            target_feature is not None
            and coordinates
            and frame_counter % reid_interval == 0
        ):
            # V6.15：评分前快照（纯日志）。state 口径与 13.1 节一致：
            # SELECTING / SEARCHING / LOST / TRACKING；checkpoint 块入口
            # 处不可能已有本帧 REACQUIRED 事件（接受在本块内发生）。
            _fc_pre_state = (
                "SELECTING" if target_id is None else (
                    ("SEARCHING" if reacquire_candidate_id is not None
                     else "LOST")
                    if target_lost else (
                        "TRACKING" if target_id in track_ids else "LOST"
                    )
                )
            )
            _fc_snapshot = {
                "state_before": _fc_pre_state,
                "tracks": [
                    (int(t), [int(v) for v in b], float(c))
                    for t, b, c in zip(track_ids, coordinates, confidences)
                ],
            }

            # 一次性批量提取当前所有人的特征
            reid_start_time = time.perf_counter()

            current_features = extract_reid_features(
                frame,
                coordinates,
                reid_encoder,
            )

            reid_inference_ms += (
                time.perf_counter() - reid_start_time
            ) * 1000.0
            reid_updated = True
            last_reid_frame = frame_index

            new_similarity_by_id = {}

            for track_id_item, feature in zip(
                track_ids,
                current_features,
            ):
                if feature is None:
                    continue

                if args.memory_mode in ("quality", "isolated"):
                    # V3/isolated：只允许trusted原型参与正式评分；
                    # tentative原型相似度仅记录，不参与匹配
                    # （isolated重捕获决策因此只用trusted原型，
                    #   与V2 multi的区别是重捕获后新写入不参与评分）
                    score_result = memory.score(
                        feature,
                        args.quality_consensus_sim,
                    )

                    if score_result is None:
                        continue

                    best_sim = score_result["max_trusted_sim"]

                    new_similarity_by_id[track_id_item] = best_sim
                    memory_eval_by_id[track_id_item] = score_result
                else:
                    # 与更新前记忆比较：single只比p0，multi取所有原型最大值
                    match_result = memory.match(feature)

                    if match_result is None:
                        continue

                    (
                        best_sim,
                        best_proto_id,
                        best_proto_frame,
                        p0_sim,
                    ) = match_result

                    new_similarity_by_id[track_id_item] = best_sim
                    # V6.13：保存“决策时刻（本帧任何原型插入之前）”的评分
                    # 快照——实际原型集合 + 逐原型全精度余弦 + bank_version。
                    # 决策仍只使用上方 memory.match 返回的 best_sim
                    # （本快照纯日志，不参与任何判断）。
                    _snap_feat = validate_feature(
                        feature, memory.feature_dim
                    )
                    _snap_sims = [
                        float(np.clip(
                            np.dot(p["feature"], _snap_feat),
                            -1.0,
                            1.0,
                        ))
                        for p in memory.prototypes
                    ]
                    memory_eval_by_id[track_id_item] = {
                        "best_sim": best_sim,
                        "p0_sim": p0_sim,
                        "best_proto_id": best_proto_id,
                        "best_proto_frame": best_proto_frame,
                        "sims_full": _snap_sims,
                        "bank_proto_ids": [
                            p["proto_id"] for p in memory.prototypes
                        ],
                        "bank_source_frames": [
                            p["source_frame"] for p in memory.prototypes
                        ],
                        "bank_version": bank_version,
                    }

                # 记录目标的新鲜有效特征，供多原型写入使用
                if track_id_item == target_id:
                    fresh_target_feature = feature

            similarity_by_id = new_similarity_by_id

            # -------------------------------------------------
            # 旧Track ID消失后，利用ReID寻找返回的新Track ID
            # target_lost为True时，无论旧ID还是新ID出现
            # 都必须经过ReID阈值、多人分差和连续确认规则
            # 只有本帧重新提取的有效特征才能增加确认次数
            # -------------------------------------------------

            if target_lost:

                # 相似度从高到低排列，第一名是最可能的目标
                ranked_candidates = sorted(
                    similarity_by_id.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )

                if ranked_candidates:
                    best_id, best_similarity = ranked_candidates[0]

                    # 只有一个候选人时，不存在第二名竞争者
                    if len(ranked_candidates) == 1:
                        margin_ok = True
                    else:
                        second_similarity = ranked_candidates[1][1]
                        margin_ok = (
                            best_similarity - second_similarity
                            >= reid_margin
                        )

                    threshold_ok = (
                        best_similarity >= reid_threshold
                    )

                    # V3共识规则：trusted原型投票（或仅p0时的严格门控）
                    consensus_ok = True
                    consensus_reason = ""

                    if threshold_ok and args.memory_mode == "quality":
                        consensus_ok, consensus_reason = (
                            memory.consensus_pass(
                                memory_eval_by_id[best_id],
                                args.quality_min_votes,
                                args.quality_p0_strict_sim,
                            )
                        )

                    # 缓存相似度不得增加确认次数：
                    # 本分支只在reid_updated的帧执行
                    _sm_before = (reacquire_candidate_id,
                                  reacquire_candidate_hits,
                                  reacquire_candidate_similarity)
                    gate_pass = bool(
                        threshold_ok and margin_ok and consensus_ok)
                    (reacquire_candidate_id,
                     reacquire_candidate_hits,
                     reacquire_candidate_similarity,
                     _sm_emitted,
                     _sm_reset) = update_reacquire_confirmation(
                        reacquire_candidate_id,
                        reacquire_candidate_hits,
                        best_id,
                        gate_pass,
                        "gate_check",
                        similarity=reacquire_candidate_similarity,
                        best_similarity=best_similarity,
                        reid_confirmations=reid_confirmations,
                    )
                    write_state_machine_log({
                        "frame_index": frame_index,
                        "search_episode_id": search_episode_counter,
                        "state": state,
                        "transition": "gate_check",
                        "best_candidate_id": best_id,
                        "threshold_ok": threshold_ok,
                        "margin_ok": margin_ok,
                        "gate_pass": gate_pass,
                        "pending_id_before": _sm_before[0] if _sm_before[0] is not None else "",
                        "hits_before": _sm_before[1],
                        "similarity_before": _sm_before[2] if _sm_before[2] is not None else "",
                        "pending_id_after": reacquire_candidate_id if reacquire_candidate_id is not None else "",
                        "hits_after": reacquire_candidate_hits,
                        "similarity_after": reacquire_candidate_similarity if reacquire_candidate_similarity is not None else "",
                        "reset_reason": _sm_reset,
                        "confirmation_emitted": _sm_emitted,
                    })

                    if gate_pass:

                        event = "CANDIDATE_CONFIRMED"

                        print(
                            "重捕获候选："
                            f"ID={best_id}，"
                            f"相似度={best_similarity:.3f}，"
                            f"确认={reacquire_candidate_hits}/"
                            f"{reid_confirmations}"
                        )

                        # 连续达到指定次数后，才正式把目标绑定到新ID
                        if _sm_emitted:
                            old_target_id = target_id

                            # V3 quality新口径：3/3确认只表示候选进入
                            # 验证窗口，不构成最终重捕获成功；
                            # TARGET_REACQUIRED延迟到VERIFY_PASSED帧记录
                            if args.memory_mode == "quality":
                                event = "VERIFY_STARTED"
                            elif best_id == old_target_id:
                                event = "SAME_ID_REACQUIRED"
                            else:
                                event = "TARGET_REACQUIRED"

                            previous_target_id = old_target_id
                            target_id = best_id
                            target_lost = False
                            stable_visible_frames = 0

                            reacquired_from_id = old_target_id
                            reacquired_banner_frames = 60

                            if args.memory_mode == "quality":
                                # V3：重捕获后不立即进入TRACKING，
                                # 先进入VERIFYING验证窗口；
                                # 期间冻结全部记忆写入，验证通过后才恢复
                                verifying = True
                                verify_hits = 0
                                verify_pass_pending = False
                                has_reacquired_once = True

                                print(
                                    f"候选确认完成，进入VERIFYING验证窗口："
                                    f"{args.verify_frames}帧，"
                                    f"期间冻结记忆写入"
                                )

                            elif args.memory_mode == "isolated":
                                # isolated：无VERIFYING，3/3确认即最终重捕获；
                                # 从此刻起trusted记忆永久冻结，
                                # 后续观测只允许写入tentative（不升级、
                                # 不参与重捕获评分、不替换trusted）
                                has_reacquired_once = True

                                print(
                                    "目标重捕获成功（isolated）："
                                    f"Track ID {old_target_id} -> "
                                    f"Track ID {target_id}，"
                                    f"相似度={best_similarity:.3f}；"
                                    "trusted记忆已冻结，"
                                    "后续写入仅tentative"
                                )

                            else:
                                print(
                                    "目标重捕获成功："
                                    f"Track ID {old_target_id} -> "
                                    f"Track ID {target_id}，"
                                    f"相似度={best_similarity:.3f}"
                                )

                            # 不在此处清零hits：延迟到CSV写入后，
                            # 用 transition='reacquired' 显式清零

                    # gate_pass=False 已由纯函数清零，无需额外处理

                else:
                    # 无有效候选人
                    _sm_before = (reacquire_candidate_id,
                                  reacquire_candidate_hits,
                                  reacquire_candidate_similarity)
                    (reacquire_candidate_id,
                     reacquire_candidate_hits,
                     reacquire_candidate_similarity,
                     _, _sm_reset) = update_reacquire_confirmation(
                        reacquire_candidate_id,
                        reacquire_candidate_hits,
                        None, False, "no_candidate",
                    )
                    write_state_machine_log({
                        "frame_index": frame_index,
                        "search_episode_id": search_episode_counter,
                        "state": state,
                        "transition": "no_candidate",
                        "best_candidate_id": "",
                        "threshold_ok": "",
                        "margin_ok": "",
                        "gate_pass": False,
                        "pending_id_before": _sm_before[0] if _sm_before[0] is not None else "",
                        "hits_before": _sm_before[1],
                        "similarity_before": _sm_before[2] if _sm_before[2] is not None else "",
                        "pending_id_after": "",
                        "hits_after": 0,
                        "similarity_after": "",
                        "reset_reason": _sm_reset,
                        "confirmation_emitted": False,
                    })

            elif (
                target_id is not None
                and target_id in track_ids
                and not target_lost
            ):
                # 正常跟踪，不需要保留搜索阶段的候选计数
                _sm_before = (reacquire_candidate_id,
                              reacquire_candidate_hits,
                              reacquire_candidate_similarity)
                (reacquire_candidate_id,
                 reacquire_candidate_hits,
                 reacquire_candidate_similarity,
                 _, _sm_reset) = update_reacquire_confirmation(
                    reacquire_candidate_id,
                    reacquire_candidate_hits,
                    None, False, "tracking",
                )
                if _sm_before[1] != 0:
                    write_state_machine_log({
                        "frame_index": frame_index,
                        "search_episode_id": search_episode_counter,
                        "state": state,
                        "transition": "tracking",
                        "best_candidate_id": "",
                        "threshold_ok": "",
                        "margin_ok": "",
                        "gate_pass": False,
                        "pending_id_before": _sm_before[0] if _sm_before[0] is not None else "",
                        "hits_before": _sm_before[1],
                        "similarity_before": _sm_before[2] if _sm_before[2] is not None else "",
                        "pending_id_after": "",
                        "hits_after": 0,
                        "similarity_after": "",
                        "reset_reason": _sm_reset,
                        "confirmation_emitted": False,
                    })

                # V3：VERIFYING期间的验证checkpoint——
                # 跟随的候选必须保持在场、相似度过现有阈值、
                # 且相对其他候选的分差过现有margin；
                # 共识规则已在重捕获准入时把关，此处验证稳定性。
                # 任一checkpoint失败即回滚到LOST/SEARCHING。
                if verifying:
                    verify_sim = similarity_by_id.get(target_id)

                    verify_others = [
                        s
                        for tid_item, s in similarity_by_id.items()
                        if tid_item != target_id
                    ]

                    verify_threshold_ok = (
                        verify_sim is not None
                        and verify_sim >= reid_threshold
                    )

                    verify_margin_ok = (
                        not verify_others
                        or verify_sim - max(verify_others)
                        >= reid_margin
                    )

                    if not (
                        verify_threshold_ok and verify_margin_ok
                    ):
                        verifying = False
                        verify_hits = 0
                        target_lost = True
                        stable_visible_frames = 0

                        if event == "":
                            event = "VERIFY_FAILED"

                        write_memory_log(
                            {
                                "frame_index": frame_index,
                                "decision": "rollback",
                                "reason": (
                                    "verify_failed_identity_check"
                                ),
                                "proto_id": "",
                                "source_track_id": target_id,
                                "pre_best_sim": (
                                    round(verify_sim, 4)
                                    if verify_sim is not None
                                    else ""
                                ),
                                "replaced_proto_id": "",
                                "memory_size_after": memory.size,
                                "proto_trusted": "",
                                "quality_score": "",
                                "created_after_reacquire": "",
                                "note": (
                                    f"threshold_ok={verify_threshold_ok},"
                                    f"margin_ok={verify_margin_ok}"
                                ),
                            }
                        )

                        print(
                            "VERIFYING验证失败：身份检查未通过，"
                            "回滚搜索状态"
                        )

        # =====================================================
        # 9.1 清理已消失ID的相似度缓存
        # 避免消失后返回时复用旧值
        # =====================================================

        similarity_by_id = {
            k: v
            for k, v in similarity_by_id.items()
            if k in track_ids
        }

        # =====================================================
        # 9.2 多原型记忆写入（先打分后写入，禁止用自身比较确认）
        # 仅在multi模式且全部条件满足时写入
        # =====================================================

        # 本帧写入前的记忆容量（CSV记录更新前口径）
        memory_size_pre = memory.size

        # LOST、SEARCHING、REACQUIRED当帧不写入（multi/quality共用）
        tracking_ok = (
            target_id is not None
            and not target_lost
            and target_id in track_ids
            and event
            not in ("TARGET_REACQUIRED", "SAME_ID_REACQUIRED")
        )

        if args.memory_mode in PREFIX_MODES and memory.size > 0 and not prefix_frozen:

            # prefix_multi(Q) / prefix_minus(Q-minus)：逐帧评估 TRACKING
            # 观测（与 V6.9 观测频率一致，不限于每 5 帧 ReID checkpoint）。
            # ReID checkpoint 帧复用 fresh_target_feature；其余帧单独提取
            # 目标特征（计入采集开销）。两臂的采集范围/时序完全一致。
            if tracking_ok and target_id in track_ids:
                target_index = track_ids.index(target_id)
                target_box = coordinates[target_index]
                target_conf = confidences[target_index]

                # 获取本帧目标特征
                if reid_updated and fresh_target_feature is not None:
                    feat = fresh_target_feature
                    extra_extract = False
                else:
                    _t0 = time.perf_counter()
                    feats = extract_reid_features(
                        frame, [target_box], reid_encoder,
                    )
                    _dt = (time.perf_counter() - _t0) * 1000.0
                    prefix_collect_times.append(_dt)
                    reid_inference_ms += _dt
                    feat = feats[0] if feats else None
                    extra_extract = True

                if feat is not None:
                    # ---- V6.9 质量筛选（在线可观测信号）----
                    bx1, by1, bx2, by2 = target_box
                    box_h = by2 - by1
                    box_w = bx2 - bx1

                    # V6.13：5 个门独立（shadow）判定，两臂都计算，
                    # 仅用于 memory_log 诊断列；决策另按下列 q_pass 口径。
                    # 发布版：边界判断使用实际帧尺寸，不写死 640x480。
                    _fh, _fw = frame.shape[:2]
                    gate_inside_ok = (
                        bx1 > 0 and by1 > 0
                        and bx2 < _fw and by2 < _fh
                    )
                    gate_size_ok = (
                        box_h >= PREFIX_QUALITY["box_h_min"]
                        and box_w >= PREFIX_QUALITY["box_w_min"]
                    )
                    gate_conf_ok = (
                        float(target_conf)
                        >= PREFIX_QUALITY["det_conf_min"]
                    )
                    # sim_to_p0：两臂都计算（纯诊断+Q臂门控），与 v71
                    # 通过前 3 门后再算的是同一个点积，无副作用
                    p0_sim = float(
                        np.dot(feat, memory.prototypes[0]["feature"])
                    )
                    gate_simp0_ok = (
                        p0_sim >= PREFIX_QUALITY["sim_to_p0_min"]
                    )
                    # 连续跟踪：与前一帧 target_id 相同（结构门，两臂保留）
                    prev_target = _prev_target_id  # 见 §13 末尾赋值
                    gate_cont_ok = prev_target == target_id

                    # shadow：4 个观测门按 v71 同一优先级级联的首个拒绝
                    # 原因（仅观测门，不含连续Track结构门）
                    if not gate_inside_ok:
                        shadow_obs_reason = "box_touches_boundary"
                    elif not gate_size_ok:
                        shadow_obs_reason = "box_too_small"
                    elif not gate_conf_ok:
                        shadow_obs_reason = "low_det_conf"
                    elif not gate_simp0_ok:
                        shadow_obs_reason = "low_sim_to_p0"
                    else:
                        shadow_obs_reason = ""

                    if args.memory_mode == "prefix_multi":
                        # Q 臂：与 v71 完全相同的级联顺序与判定
                        # inside -> size -> conf -> sim_to_p0 -> continuous
                        obs_gates_applied = True
                        q_pass = (
                            gate_inside_ok and gate_size_ok
                            and gate_conf_ok and gate_simp0_ok
                            and gate_cont_ok
                        )
                        if not gate_inside_ok:
                            q_reason = "box_touches_boundary"
                        elif not gate_size_ok:
                            q_reason = "box_too_small"
                        elif not gate_conf_ok:
                            q_reason = "low_det_conf"
                        elif not gate_simp0_ok:
                            q_reason = "low_sim_to_p0"
                        elif not gate_cont_ok:
                            q_reason = "track_not_continuous"
                        else:
                            q_reason = ""
                    else:
                        # Q-minus 臂：仅关闭 4 个观测质量门；
                        # 连续 Track 结构门保留
                        obs_gates_applied = False
                        q_pass = gate_cont_ok
                        q_reason = (
                            "" if gate_cont_ok else "track_not_continuous"
                        )

                    new_proto_id = ""
                    replaced_id = ""
                    max_sim_full = ""
                    if not q_pass:
                        decision = "rejected"
                        reason = q_reason
                        pre_best_sim = round(p0_sim, 4)
                    elif args.memory_mode != "prefix_multi":
                        # Q-minus 臂：保持旧行为（0.92 去重 + 容量满拒绝，
                        # 与 V6.13 相同的 inline 逻辑，不经 retention 分派）
                        sims = [float(np.dot(feat, p["feature"]))
                                for p in memory.prototypes]
                        max_sim = max(sims)
                        max_sim_full = repr(float(max_sim))
                        pre_best_sim = round(max_sim, 4)
                        if max_sim >= PREFIX_QUALITY["dedup_sim_max"]:
                            decision = "rejected"
                            reason = "duplicate"
                        elif memory.size >= memory.capacity:
                            decision = "rejected"
                            reason = "capacity_full"
                        else:
                            # 写入原型（K 含 p0，未满则追加）
                            new_proto_id, replaced_proto_id = memory.insert(
                                feat, frame_index, target_id,
                            )
                            if new_proto_id is not None:
                                decision = "accepted"
                                reason = "v69_quality_and_dedup_pass"
                                replaced_id = (replaced_proto_id
                                               if replaced_proto_id is not None
                                               else "")
                                last_write_frame = frame_index
                                # V6.13：原型库版本 +1（纯记账）
                                bank_version += 1
                                # 保存原型来源人体裁剪图
                                fh, fw = frame.shape[:2]
                                cx1 = max(0, min(bx1, fw - 1))
                                cx2 = max(0, min(bx2, fw))
                                cy1 = max(0, min(by1, fh - 1))
                                cy2 = max(0, min(by2, fh))
                                if cx2 > cx1 and cy2 > cy1:
                                    cv2.imwrite(
                                        str(run_dir
                                            / f"proto_{new_proto_id}"
                                            f"_frame_{frame_index}"
                                            f"_track_{target_id}.jpg"),
                                        frame[cy1:cy2, cx1:cx2],
                                    )
                                print(
                                    f"{args.memory_mode} 原型写入："
                                    f"proto_{new_proto_id}，"
                                    f"帧={frame_index}(GT{frame_index+1})，"
                                    f"Track={target_id}，"
                                    f"sim_to_p0={p0_sim:.4f}，"
                                    f"max_sim_to_existing={max_sim:.4f}"
                                )
                            else:
                                decision = "rejected"
                                reason = "invalid_feature"
                    else:
                        # ---- V6.16：prefix_multi 臂按 retention-mode 分派 ----
                        # diverse 与旧 Q 逐字节等价（0.92 去重 -> 容量满拒绝
                        # -> 追加写入）；其余策略只改"合格观测如何入库"，
                        # 不改观测门、不改候选评分、不改状态机。
                        sims = [float(np.dot(feat, p["feature"]))
                                for p in memory.prototypes]
                        max_sim = max(sims)
                        max_sim_full = repr(float(max_sim))
                        pre_best_sim = round(max_sim, 4)
                        _ret = apply_retention(
                            args.retention_mode,
                            memory,
                            feat,
                            frame_index,
                            target_id,
                            rng=retention_rng,
                            pool_n=retention_pool_n,
                            dedup_sim_max=PREFIX_QUALITY["dedup_sim_max"],
                        )
                        retention_pool_n = _ret["pool_n"]
                        decision = _ret["decision"]
                        reason = _ret["reason"]
                        new_proto_id = _ret["new_proto_id"]
                        replaced_id = _ret["replaced_proto_id"]

                        # 合格观测池日志 + 完整特征落盘（纯增量，
                        # 不影响任何在线判断）
                        if obs_pool_writer is not None:
                            _feat_name = (
                                f"obs_f{frame_index:04d}_t{target_id}.npy"
                            )
                            np.save(
                                str(obs_pool_dir / _feat_name),
                                np.asarray(feat, dtype=np.float32),
                            )
                            obs_pool_writer.writerow({
                                "frame_index": frame_index,
                                "track_id": target_id,
                                "x1": bx1,
                                "y1": by1,
                                "x2": bx2,
                                "y2": by2,
                                "det_conf": repr(float(target_conf)),
                                "sim_to_p0": repr(float(p0_sim)),
                                "max_sim_existing": max_sim_full,
                                "pool_n": retention_pool_n,
                                "retention_decision": decision,
                                "reason": reason,
                                "reservoir_j": _ret["reservoir_j"],
                                "proto_ids_after": json.dumps([
                                    p["proto_id"]
                                    for p in memory.prototypes
                                ]),
                                "feature_file": _feat_name,
                            })
                            obs_pool_file.flush()

                        if new_proto_id != "":
                            # 写入原型成功（各策略相同的后处理）
                            new_proto_id = int(new_proto_id)
                            last_write_frame = frame_index
                            # V6.13：原型库版本 +1（纯记账）
                            bank_version += 1
                            # 保存原型来源人体裁剪图
                            fh, fw = frame.shape[:2]
                            cx1 = max(0, min(bx1, fw - 1))
                            cx2 = max(0, min(bx2, fw))
                            cy1 = max(0, min(by1, fh - 1))
                            cy2 = max(0, min(by2, fh))
                            if cx2 > cx1 and cy2 > cy1:
                                cv2.imwrite(
                                    str(run_dir
                                        / f"proto_{new_proto_id}"
                                        f"_frame_{frame_index}"
                                        f"_track_{target_id}.jpg"),
                                    frame[cy1:cy2, cx1:cx2],
                                )
                            print(
                                f"{args.memory_mode}/{args.retention_mode}"
                                f" 原型写入："
                                f"proto_{new_proto_id}，"
                                f"帧={frame_index}(GT{frame_index+1})，"
                                f"Track={target_id}，"
                                f"sim_to_p0={p0_sim:.4f}，"
                                f"max_sim_to_existing={max_sim:.4f}"
                            )
                        if _ret["replaced_proto_id"] != "":
                            replaced_id = int(_ret["replaced_proto_id"])

                    write_memory_log({
                        "frame_index": frame_index,
                        "decision": decision,
                        "reason": reason,
                        "proto_id": new_proto_id,
                        "source_track_id": target_id,
                        "pre_best_sim": pre_best_sim,
                        "replaced_proto_id": replaced_id,
                        "memory_size_after": memory.size,
                        # ---- V6.13 V4 诊断列（不参与任何决策）----
                        "gate_inside_frame_ok": gate_inside_ok,
                        "gate_min_size_ok": gate_size_ok,
                        "gate_det_conf_ok": gate_conf_ok,
                        "gate_sim_p0_ok": gate_simp0_ok,
                        "gate_continuous_track_ok": gate_cont_ok,
                        "obs_gates_applied": obs_gates_applied,
                        "sim_to_p0_full": repr(float(p0_sim)),
                        "max_sim_existing_full": max_sim_full,
                        "shadow_obs_reject_reason": shadow_obs_reason,
                    })

        elif args.memory_mode in ("quality", "isolated") and memory.size > 0:

            # isolated：重捕获后trusted记忆永久冻结，一次性记录冻结事件；
            # 之后所有写入尝试按正常条件评估但只写tentative
            # （trusted_eligible因has_reacquired_once恒为False）
            if (
                args.memory_mode == "isolated"
                and has_reacquired_once
                and not trusted_freeze_logged
            ):
                trusted_freeze_logged = True
                write_memory_log(
                    {
                        "frame_index": frame_index,
                        "decision": "frozen",
                        "reason": "trusted_memory_frozen_after_reacquire",
                        "proto_id": "",
                        "source_track_id": target_id,
                        "pre_best_sim": "",
                        "replaced_proto_id": "",
                        "memory_size_after": memory.size,
                        "proto_trusted": "",
                        "quality_score": "",
                        "created_after_reacquire": "",
                        "note": (
                            "isolated：首次TARGET_REACQUIRED后"
                            "trusted永久冻结，后续观测仅写tentative"
                        ),
                    }
                )

            if verifying:
                # VERIFYING期间冻结全部记忆写入（记录冻结事件）
                if (
                    tracking_ok
                    and reid_updated
                    and fresh_target_feature is not None
                ):
                    write_memory_log(
                        {
                            "frame_index": frame_index,
                            "decision": "frozen",
                            "reason": "verifying_freeze",
                            "proto_id": "",
                            "source_track_id": target_id,
                            "pre_best_sim": "",
                            "replaced_proto_id": "",
                            "memory_size_after": memory.size,
                            "proto_trusted": "",
                            "quality_score": "",
                            "created_after_reacquire": "",
                            "note": (
                                f"verify_hits={verify_hits}/"
                                f"{args.verify_frames}"
                            ),
                        }
                    )

            elif (
                tracking_ok
                and reid_updated
                and fresh_target_feature is not None
            ):
                # 只与trusted记忆比较（tentative原型不参与评分）
                quality_pre_score = memory.score(
                    fresh_target_feature,
                    args.quality_consensus_sim,
                )

                if quality_pre_score is not None:
                    pre_best_sim = quality_pre_score["max_trusted_sim"]

                    # 多人时目标相对其他人的分差（trusted评分口径）
                    other_sims = [
                        s
                        for tid, s in similarity_by_id.items()
                        if tid != target_id
                    ]

                    # 质量分量：时间一致性用连续稳定帧比例
                    temporal_norm = min(
                        1.0,
                        stable_visible_frames
                        / args.quality_temporal_window,
                    )

                    target_index = track_ids.index(target_id)

                    quality_components = compute_observation_quality(
                        frame,
                        coordinates[target_index],
                        confidences[target_index],
                        temporal_value=temporal_norm,
                    )

                    identity_consistency = quality_pre_score[
                        "top2_mean_trusted"
                    ]

                    quality_score_value = weighted_quality_score(
                        quality_components,
                        identity_consistency,
                    )

                    # 重捕获后的观测一律tentative；
                    # 重捕获前的TRACKING写入通过质量门才可trusted
                    trusted_eligible = (
                        not has_reacquired_once
                        and quality_score_value
                        >= args.quality_min_score
                    )

                    source_state_value = (
                        "TRACKING_PRE_LOSS"
                        if not has_reacquired_once
                        else (
                            "TRACKING_POST_VERIFY"
                            if args.memory_mode == "quality"
                            else "TRACKING_POST_REACQUIRE"
                        )
                    )

                    # 依次检查写入条件，记录第一个不满足的原因
                    if (
                        stable_visible_frames
                        < args.write_stable_frames
                    ):
                        decision = "rejected"
                        reason = "unstable_track"
                        new_proto_id = ""
                        replaced_id = ""

                    elif pre_best_sim < args.write_min_sim:
                        decision = "rejected"
                        reason = "below_write_threshold"
                        new_proto_id = ""
                        replaced_id = ""

                    elif (
                        other_sims
                        and pre_best_sim - max(other_sims)
                        < args.write_margin
                    ):
                        decision = "rejected"
                        reason = "margin_fail"
                        new_proto_id = ""
                        replaced_id = ""

                    elif (
                        frame_index - last_write_frame
                        < args.write_min_interval
                    ):
                        decision = "rejected"
                        reason = "interval_too_short"
                        new_proto_id = ""
                        replaced_id = ""

                    elif pre_best_sim >= args.write_dedup_thresh:
                        decision = "rejected"
                        reason = "duplicate"
                        new_proto_id = ""
                        replaced_id = ""

                    else:
                        quality_full = dict(quality_components)
                        quality_full["identity_consistency"] = (
                            identity_consistency
                        )
                        quality_full["p0_similarity"] = (
                            quality_pre_score["p0_sim"]
                        )
                        quality_full["quality_score"] = (
                            quality_score_value
                        )

                        (
                            new_proto_id,
                            replaced_proto_id,
                        ) = memory.insert(
                            fresh_target_feature,
                            frame_index,
                            target_id,
                            trusted=trusted_eligible,
                            source_state=source_state_value,
                            created_after_reacquire=(
                                has_reacquired_once
                            ),
                            quality=quality_full,
                        )

                        if new_proto_id is not None:
                            decision = "accepted"
                            reason = (
                                "all_conditions_met_trusted"
                                if trusted_eligible
                                else "all_conditions_met_tentative"
                            )
                            replaced_id = (
                                replaced_proto_id
                                if replaced_proto_id is not None
                                else ""
                            )
                            last_write_frame = frame_index

                            # 保存原型来源人体裁剪图（原始未绘制图像）
                            bx1, by1, bx2, by2 = coordinates[
                                target_index
                            ]
                            fh, fw = frame.shape[:2]
                            bx1 = max(0, min(bx1, fw - 1))
                            bx2 = max(0, min(bx2, fw))
                            by1 = max(0, min(by1, fh - 1))
                            by2 = max(0, min(by2, fh))

                            if bx2 > bx1 and by2 > by1:
                                cv2.imwrite(
                                    str(
                                        run_dir
                                        / (
                                            f"proto_{new_proto_id}"
                                            f"_frame_{frame_index}"
                                            f"_track_{target_id}"
                                            + (
                                                "_trusted"
                                                if trusted_eligible
                                                else "_tentative"
                                            )
                                            + ".jpg"
                                        )
                                    ),
                                    frame[by1:by2, bx1:bx2],
                                )

                            print(
                                f"原型写入：proto_{new_proto_id}"
                                f"（{'trusted' if trusted_eligible else 'tentative'}），"
                                f"帧={frame_index}，"
                                f"Track ID={target_id}，"
                                f"质量分={quality_score_value:.3f}，"
                                f"写入前trusted最高相似度={pre_best_sim:.3f}"
                                + (
                                    f"，替换proto_{replaced_id}"
                                    if replaced_id != ""
                                    else ""
                                )
                            )
                        elif not any(
                            not p["trusted"]
                            for p in memory.prototypes
                        ) and memory.capacity > 1:
                            decision = "rejected"
                            reason = "no_replaceable_slot"
                            new_proto_id = ""
                            replaced_id = ""
                        else:
                            decision = "rejected"
                            reason = "invalid_feature"
                            new_proto_id = ""
                            replaced_id = ""

                    write_memory_log(
                        {
                            "frame_index": frame_index,
                            "decision": decision,
                            "reason": reason,
                            "proto_id": new_proto_id,
                            "source_track_id": target_id,
                            "pre_best_sim": round(pre_best_sim, 4),
                            "replaced_proto_id": replaced_id,
                            "memory_size_after": memory.size,
                            "proto_trusted": (
                                trusted_eligible
                                if decision == "accepted"
                                else ""
                            ),
                            "quality_score": round(
                                quality_score_value, 4
                            ),
                            "created_after_reacquire": (
                                has_reacquired_once
                            ),
                            "note": (
                                f"votes="
                                f"{quality_pre_score['trusted_vote_count']}"
                                f"/trusted="
                                f"{quality_pre_score['trusted_proto_count']}"
                            ),
                        }
                    )

        # =====================================================
        # 9.3 正常连续跟踪时累计稳定帧数
        # =====================================================

        if (
            target_id is not None
            and not target_lost
            and target_id in track_ids
        ):
            stable_visible_frames += 1

        # =====================================================
        # 10. 显示所有人与目标的身份相似度
        # =====================================================

        if target_feature is not None:

            for track_id_item, box in zip(
                track_ids,
                coordinates,
            ):
                similarity = similarity_by_id.get(track_id_item)

                if similarity is None:
                    continue

                x1, y1, x2, y2 = box

                # 紫色细框表示正在进行身份比较
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 255),
                    1,
                )

                # 将相似度文字放在框的下方
                text_y = min(
                    y2 + 25,
                    frame.shape[0] - 10,
                )

                cv2.putText(
                    frame,
                    f"ID:{track_id_item}  SIM:{similarity:.3f}",
                    (x1, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 0, 255),
                    2,
                )

        # =====================================================
        # 11. 尚未选择目标：显示所有候选人
        # =====================================================

        if target_id is None:

            for track_id_item, coordinates_item, confidence in zip(
                track_ids,
                coordinates,
                confidences,
            ):
                x1, y1, x2, y2 = coordinates_item

                # 橙色表示尚未选中的候选目标
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 165, 255),
                    2,
                )

                cv2.putText(
                    frame,
                    f"ID:{track_id_item}  CONF:{confidence:.2f}",
                    (x1, max(y1 - 10, 30)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 165, 255),
                    2,
                )

            cv2.putText(
                frame,
                "CLICK A PERSON TO SELECT",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 165, 255),
                2,
            )

        # =====================================================
        # 12. 目标存在且未丢失：正常跟踪显示
        # =====================================================

        elif not target_lost and target_id in track_ids:

            index = track_ids.index(target_id)

            x1, y1, x2, y2 = coordinates[index]
            confidence = confidences[index]

            # 获取画面尺寸
            frame_height, frame_width = frame.shape[:2]

            # 计算画面中心
            frame_center_x = frame_width // 2

            # 计算目标框中心
            target_center_x = (x1 + x2) // 2
            target_center_y = (y1 + y2) // 2

            # 目标中心相对于画面中心的水平误差
            error_x = target_center_x - frame_center_x

            # 将画面宽度的12%设置为中央死区
            dead_zone = int(frame_width * 0.12)

            # 根据水平误差生成虚拟控制指令
            if error_x < -dead_zone:
                action = "TURN LEFT"
                action_color = (0, 165, 255)

            elif error_x > dead_zone:
                action = "TURN RIGHT"
                action_color = (0, 165, 255)

            else:
                action = "CENTERED"
                action_color = (0, 255, 0)

            # 绘制目标绿色框
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3,
            )

            # 绘制目标中心点
            cv2.circle(
                frame,
                (target_center_x, target_center_y),
                8,
                (0, 0, 255),
                -1,
            )

            # 绘制中央死区左边界
            cv2.line(
                frame,
                (frame_center_x - dead_zone, 0),
                (frame_center_x - dead_zone, frame_height),
                (255, 255, 0),
                2,
            )

            # 绘制中央死区右边界
            cv2.line(
                frame,
                (frame_center_x + dead_zone, 0),
                (frame_center_x + dead_zone, frame_height),
                (255, 255, 0),
                2,
            )

            # 获取当前目标的ReID相似度
            target_similarity = similarity_by_id.get(target_id)

            if target_similarity is None:
                target_text = (
                    f"TARGET ID:{target_id}  "
                    f"CONF:{confidence:.2f}"
                )
            else:
                target_text = (
                    f"TARGET ID:{target_id}  "
                    f"CONF:{confidence:.2f}  "
                    f"SIM:{target_similarity:.3f}"
                )

            # 显示目标信息
            cv2.putText(
                frame,
                target_text,
                (x1, max(y1 - 10, 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )

            # 显示控制指令
            cv2.putText(
                frame,
                f"{action}  ERROR:{error_x}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                action_color,
                2,
            )

            # 重捕获成功后显示约2秒提示
            if (
                reacquired_from_id is not None
                and reacquired_banner_frames > 0
            ):
                cv2.putText(
                    frame,
                    (
                        f"REACQUIRED: {reacquired_from_id} "
                        f"-> {target_id}"
                    ),
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (0, 255, 255),
                    2,
                )

                reacquired_banner_frames -= 1

                if reacquired_banner_frames == 0:
                    reacquired_from_id = None

        # =====================================================
        # 13. 目标丢失：显示LOST和STOP，不输出转向指令
        # =====================================================

        else:
            cv2.putText(
                frame,
                f"TARGET {target_id} LOST - SEARCHING",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (0, 0, 255),
                2,
            )

            # 未确认身份时显示STOP，不输出左右转向
            cv2.putText(
                frame,
                "STOP",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
            )

            # 已经有候选人通过一次或多次判断时，显示确认进度
            if (
                reacquire_candidate_id is not None
                and reacquire_candidate_similarity is not None
            ):
                cv2.putText(
                    frame,
                    (
                        f"CANDIDATE ID:{reacquire_candidate_id}  "
                        f"SIM:{reacquire_candidate_similarity:.3f}  "
                        f"CONFIRM:{reacquire_candidate_hits}/"
                        f"{reid_confirmations}"
                    ),
                    (30, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.70,
                    (0, 255, 255),
                    2,
                )

        # =====================================================
        # 13.1 判断本帧状态并生成日志字段
        # =====================================================

        if target_id is None:
            state = "SELECTING"

        elif target_lost:
            # 目标丢失，不因target_id in track_ids就覆盖为TRACKING
            if reacquire_candidate_id is not None:
                state = "SEARCHING"
            else:
                state = "LOST"
            action = "STOP"

        elif target_id in track_ids:
            if event == "VERIFY_STARTED":
                # V3新口径：3/3确认完成，进入验证窗口（tentative跟随）
                state = "REACQUIRED"
            elif event in ("TARGET_REACQUIRED", "SAME_ID_REACQUIRED"):
                if args.memory_mode == "quality":
                    # V3：quality下TARGET_REACQUIRED仅在VERIFY_PASSED帧
                    # 发出，验证已通过，直接进入TRACKING
                    state = "TRACKING"
                else:
                    state = "REACQUIRED"
            else:
                state = "TRACKING"
            # action已在绘制分支中赋值为TURN LEFT/RIGHT/CENTERED

        else:
            # target_id不在track_ids但未标记lost（不应发生，防御性处理）
            state = "LOST"
            action = "STOP"

        # V3：VERIFYING窗口逐帧推进（稳定跟随计数）。
        # checkpoint级的身份检查在第9节已完成；
        # 这里只累计在场帧数，达到窗口长度即验证通过。
        if verifying:
            if target_lost or target_id not in track_ids:
                # 防御性回滚（正常路径已在8.2/第9节处理）
                verifying = False
                verify_hits = 0
                if event == "":
                    event = "VERIFY_FAILED"
            else:
                verify_hits += 1

                if verify_hits >= args.verify_frames:
                    if event == "":
                        # V3新口径：验证通过后才记录最终重捕获事件
                        event = "TARGET_REACQUIRED"
                    verify_pass_pending = True

        # 当前目标或重捕获候选的YOLO置信度
        detection_conf = ""

        if (
            not target_lost
            and target_id is not None
            and target_id in track_ids
        ):
            detection_conf = confidences[track_ids.index(target_id)]
        elif (
            reacquire_candidate_id is not None
            and reacquire_candidate_id in track_ids
        ):
            detection_conf = confidences[
                track_ids.index(reacquire_candidate_id)
            ]

        # 本帧记录的目标/重捕获候选框坐标（xyxy，用于CSV与离线评测）
        # 跟踪中=锁定目标框；丢失搜索中=当前候选框；其余为空
        log_target_box = None

        if (
            not target_lost
            and target_id is not None
            and target_id in track_ids
        ):
            log_target_box = coordinates[track_ids.index(target_id)]
        elif (
            reacquire_candidate_id is not None
            and reacquire_candidate_id in track_ids
        ):
            log_target_box = coordinates[
                track_ids.index(reacquire_candidate_id)
            ]

        # 当前锁定目标与身份记忆的相似度（可能为缓存值）
        target_similarity = ""

        if target_id is not None and target_id in similarity_by_id:
            target_similarity = similarity_by_id[target_id]

        # 当前画面中ReID相似度排名前二的候选
        top1_id = ""
        top1_similarity = ""
        top2_id = ""
        top2_similarity = ""

        visible_similarities = [
            (track_id_item, similarity_by_id[track_id_item])
            for track_id_item in track_ids
            if track_id_item in similarity_by_id
        ]

        if visible_similarities:
            visible_similarities.sort(
                key=lambda item: item[1],
                reverse=True,
            )

            top1_id, top1_similarity = visible_similarities[0]

            if len(visible_similarities) > 1:
                top2_id, top2_similarity = visible_similarities[1]

        # similarity_age_frames：所记录目标相似度距上次有效计算的帧数
        similarity_age_frames = ""

        if (
            target_id is not None
            and target_id in similarity_by_id
            and last_reid_frame >= 0
        ):
            similarity_age_frames = frame_index - last_reid_frame

        # 记忆打分日志：明确这些分数属于哪个Track ID
        # 跟踪中评估目标；搜索中评估当前候选人；均为更新前打分
        sim_eval_id = ""
        target_sim_initial = ""
        memory_best_sim = ""
        memory_hit_proto_id = ""
        memory_hit_proto_frame = ""

        eval_id = None

        if (
            not target_lost
            and target_id is not None
            and target_id in memory_eval_by_id
        ):
            eval_id = target_id
        elif (
            target_lost
            and reacquire_candidate_id is not None
            and reacquire_candidate_id in memory_eval_by_id
        ):
            eval_id = reacquire_candidate_id

        if eval_id is not None:
            if args.memory_mode in ("quality", "isolated"):
                eval_score = memory_eval_by_id[eval_id]
                eval_best = eval_score["max_trusted_sim"]
                eval_p0 = eval_score["p0_sim"]
                eval_proto_id = eval_score["best_proto_id"]
                eval_proto_frame = eval_score["best_proto_frame"]
            else:
                # V6.13：非 quality 分支的评分缓存为决策时刻快照字典
                _eval_snap = memory_eval_by_id[eval_id]
                eval_best = _eval_snap["best_sim"]
                eval_p0 = _eval_snap["p0_sim"]
                eval_proto_id = _eval_snap["best_proto_id"]
                eval_proto_frame = _eval_snap["best_proto_frame"]

            sim_eval_id = eval_id
            memory_best_sim = round(eval_best, 4)
            target_sim_initial = round(eval_p0, 4)
            memory_hit_proto_id = eval_proto_id
            memory_hit_proto_frame = eval_proto_frame

        # ---- V3 quality/isolated模式追加日志列（single/multi保持空值兼容）----
        verify_state_col = ""
        verify_hits_col = ""
        verify_required_col = ""
        quality_score_col = ""
        det_quality_col = ""
        sharpness_quality_col = ""
        completeness_quality_col = ""
        temporal_quality_col = ""
        identity_quality_col = ""
        p0_similarity_col = ""
        top2_proto_mean_col = ""
        trusted_vote_count_col = ""
        trusted_proto_count_col = ""
        tentative_proto_count_col = ""
        memory_update_allowed_col = ""
        memory_update_reject_reason_col = ""
        prototype_similarities_col = ""

        if args.memory_mode in ("quality", "isolated"):
            # verify_state：V3状态机状态
            # isolated无VERIFYING（verifying恒False），状态退化为
            # SELECTING/LOST/SEARCHING/REACQUIRED/TRACKING
            if target_id is None:
                verify_state_col = "SELECTING"
            elif verifying and verify_hits >= args.verify_frames:
                # VERIFY_PASSED帧（event=TARGET_REACQUIRED）标记
                verify_state_col = "VERIFY_PASSED"
            elif verifying:
                verify_state_col = "VERIFYING"
            elif target_lost:
                verify_state_col = (
                    "SEARCHING"
                    if reacquire_candidate_id is not None
                    else "LOST"
                )
            elif event in ("TARGET_REACQUIRED", "SAME_ID_REACQUIRED"):
                verify_state_col = "REACQUIRED"
            else:
                verify_state_col = "TRACKING"

            verify_hits_col = verify_hits
            verify_required_col = args.verify_frames

            # 记忆写入许可状态（本帧口径）
            if verifying:
                memory_update_allowed_col = False
                memory_update_reject_reason_col = "verifying_freeze"
            elif target_lost or target_id not in track_ids:
                memory_update_allowed_col = False
                memory_update_reject_reason_col = (
                    "searching_write_forbidden"
                )
            elif event in (
                "TARGET_REACQUIRED",
                "SAME_ID_REACQUIRED",
            ):
                memory_update_allowed_col = False
                memory_update_reject_reason_col = (
                    "reacquire_frame_write_forbidden"
                )
            elif (
                tracking_ok
                and reid_updated
                and fresh_target_feature is not None
            ):
                memory_update_allowed_col = True
            elif target_id is not None:
                memory_update_allowed_col = False
                memory_update_reject_reason_col = (
                    "no_fresh_feature_this_frame"
                )

            # 评分明细与质量分量（仅ReID checkpoint帧有新鲜打分）
            if eval_id is not None:
                eval_score = memory_eval_by_id[eval_id]

                p0_similarity_col = round(eval_score["p0_sim"], 4)
                top2_proto_mean_col = round(
                    eval_score["top2_mean_trusted"], 4
                )
                trusted_vote_count_col = eval_score[
                    "trusted_vote_count"
                ]
                trusted_proto_count_col = eval_score[
                    "trusted_proto_count"
                ]
                tentative_proto_count_col = eval_score[
                    "tentative_proto_count"
                ]
                prototype_similarities_col = json.dumps(
                    {
                        str(pid): round(sim, 4)
                        for pid, sim in eval_score[
                            "prototype_similarities"
                        ].items()
                    }
                )

                # 质量分量：跟随中目标用连续稳定帧，
                # 搜索候选用track存活帧
                if (
                    not target_lost
                    and eval_id == target_id
                    and target_id in track_ids
                ):
                    temporal_value = min(
                        1.0,
                        stable_visible_frames
                        / args.quality_temporal_window,
                    )
                else:
                    eval_age = (
                        frame_index
                        - track_first_seen.get(eval_id, frame_index)
                        + 1
                    )
                    temporal_value = min(
                        1.0,
                        eval_age / args.quality_temporal_window,
                    )

                if eval_id in track_ids:
                    eval_index = track_ids.index(eval_id)

                    log_quality = compute_observation_quality(
                        frame,
                        coordinates[eval_index],
                        confidences[eval_index],
                        temporal_value=temporal_value,
                    )

                    identity_for_log = eval_score["top2_mean_trusted"]

                    quality_score_col = round(
                        weighted_quality_score(
                            log_quality,
                            identity_for_log,
                        ),
                        4,
                    )
                    det_quality_col = round(
                        log_quality["det_confidence"], 4
                    )
                    sharpness_quality_col = round(
                        log_quality["sharpness"], 4
                    )
                    completeness_quality_col = round(
                        log_quality["completeness"], 4
                    )
                    temporal_quality_col = round(
                        log_quality["temporal_consistency"], 4
                    )
                    identity_quality_col = round(
                        identity_for_log, 4
                    )

        # 视频时间：文件按FPS换算，摄像头按程序运行时间
        if is_camera_source:
            video_time_sec = (
                time.perf_counter() - program_start_time
            )
        else:
            video_time_sec = frame_index / video_fps

        # 记录最后一帧的状态和action
        last_state = state
        last_action = action

        # =====================================================
        # 13.2 左下角显示状态和上一帧FPS
        # =====================================================

        frame_height, frame_width = frame.shape[:2]

        is_warmup = frame_index < WARMUP_FRAMES

        # quality/isolated模式：显示V3状态机状态
        display_state = (
            verify_state_col
            if args.memory_mode in ("quality", "isolated")
            and verify_state_col
            else state
        )

        cv2.putText(
            frame,
            f"STATE: {display_state}",
            (30, frame_height - 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        # quality模式：VERIFYING期间显示验证进度
        if args.memory_mode == "quality" and verifying:
            cv2.putText(
                frame,
                f"VERIFY {verify_hits}/{args.verify_frames}",
                (30, frame_height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 200, 255),
                2,
            )

        cv2.putText(
            frame,
            f"FPS: {display_fps:.1f}",
            (30, frame_height - 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        # =====================================================
        # 13.3 可选：保存绘制完成的视频
        # =====================================================

        if args.output_video:
            if video_writer is None:
                video_writer = create_video_writer(
                    args.output_video,
                    frame_width,
                    frame_height,
                    video_fps,
                )

                if video_writer.isOpened():
                    print(f"输出视频：{args.output_video}")
                else:
                    print(f"无法创建输出视频：{args.output_video}")

            if video_writer is not None and video_writer.isOpened():
                video_writer.write(frame)

        # 显示最终画面
        cv2.imshow(window_name, frame)

        # 获取键盘输入
        key = cv2.waitKey(1) & 0xFF

        # 按R清除目标并重新选择
        if key == ord("r"):
            had_reference = target_reference is not None

            target_id = None
            target_reference = None
            target_feature = None
            similarity_by_id = {}
            clicked_point = None
            (reacquire_candidate_id,
             reacquire_candidate_hits,
             reacquire_candidate_similarity,
             _, _) = update_reacquire_confirmation(
                reacquire_candidate_id,
                reacquire_candidate_hits,
                None, False, "manual_reset",
            )
            reacquired_from_id = None
            reacquired_banner_frames = 0
            target_lost = False
            last_reid_frame = -1
            stable_visible_frames = 0

            # V3 quality状态重置
            verifying = False
            verify_hits = 0
            verify_pass_pending = False
            has_reacquired_once = False
            track_first_seen = {}

            # 清除当前身份记忆，不删除历史实验文件
            memory.reset()

            if had_reference:
                try:
                    cv2.destroyWindow(reference_window_name)
                except cv2.error:
                    pass

            event = "TARGET_RESET"
            state = "SELECTING"
            action = ""

            # 同步清空本帧日志中的目标和候选字段
            detection_conf = ""
            target_similarity = ""
            top1_id = ""
            top1_similarity = ""
            top2_id = ""
            top2_similarity = ""
            previous_target_id = ""
            similarity_age_frames = ""
            sim_eval_id = ""
            target_sim_initial = ""
            memory_best_sim = ""
            memory_hit_proto_id = ""
            memory_hit_proto_frame = ""

            # V3 quality追加列同步清空
            verify_state_col = ""
            verify_hits_col = ""
            verify_required_col = ""
            quality_score_col = ""
            det_quality_col = ""
            sharpness_quality_col = ""
            completeness_quality_col = ""
            temporal_quality_col = ""
            identity_quality_col = ""
            p0_similarity_col = ""
            top2_proto_mean_col = ""
            trusted_vote_count_col = ""
            trusted_proto_count_col = ""
            tentative_proto_count_col = ""
            memory_update_allowed_col = ""
            memory_update_reject_reason_col = ""
            prototype_similarities_col = ""

            last_state = state
            last_action = action

            print("已清除目标图像和身份特征，请重新选择")

        # =====================================================
        # 13.4 本帧处理耗时（不包含当前行CSV写入）
        # =====================================================

        total_frame_ms = (
            time.perf_counter() - frame_acquire_start
        ) * 1000.0

        processing_fps = (
            1000.0 / total_frame_ms if total_frame_ms > 0 else 0.0
        )

        display_fps = processing_fps

        # 正式ReID统计：本帧若执行了ReID，则记录耗时（预热已在上文排除）
        if reid_updated:
            reid_times_list.append(reid_inference_ms)

        # 稳定FPS统计：排除前WARMUP_FRAMES帧的预热
        if not is_warmup:
            if stable_start_time is None:
                stable_start_time = frame_acquire_start
            stable_frame_count += 1

        # =====================================================
        # 13.5 写入本帧CSV日志
        # =====================================================

        write_log_row(
            {
                "frame_index": frame_index,
                "video_time_sec": round(video_time_sec, 4),
                "state": state,
                "target_id": (
                    target_id if target_id is not None else ""
                ),
                "candidate_id": (
                    reacquire_candidate_id
                    if reacquire_candidate_id is not None
                    else ""
                ),
                "detection_conf": (
                    round(float(detection_conf), 4)
                    if detection_conf != ""
                    else ""
                ),
                "target_similarity": (
                    round(float(target_similarity), 4)
                    if target_similarity != ""
                    else ""
                ),
                "top1_id": top1_id,
                "top1_similarity": (
                    round(float(top1_similarity), 4)
                    if top1_similarity != ""
                    else ""
                ),
                "top2_id": top2_id,
                "top2_similarity": (
                    round(float(top2_similarity), 4)
                    if top2_similarity != ""
                    else ""
                ),
                # 重捕获成功时保留最终确认次数
                # 不因清零后日志看不到最终确认结果
                "reacquire_hits": reacquire_candidate_hits,
                "reacquire_required": reid_confirmations,
                "event": event,
                "previous_target_id": previous_target_id,
                "yolo_inference_ms": yolo_inference_ms,
                "reid_inference_ms": round(reid_inference_ms, 3),
                "reid_updated": reid_updated,
                "similarity_age_frames": similarity_age_frames,
                "action": action,
                "frame_acquire_ms": round(frame_acquire_ms, 3),
                "total_frame_ms": round(total_frame_ms, 3),
                "processing_fps": round(processing_fps, 2),
                "is_warmup": is_warmup,
                "memory_mode": args.memory_mode,
                "memory_size": memory_size_pre,
                "sim_eval_id": sim_eval_id,
                "target_sim_initial": target_sim_initial,
                "memory_best_sim": memory_best_sim,
                "memory_hit_proto_id": memory_hit_proto_id,
                "memory_hit_proto_frame": memory_hit_proto_frame,
                "reid_device": args.reid_device,
                "target_x1": (
                    int(log_target_box[0]) if log_target_box else ""
                ),
                "target_y1": (
                    int(log_target_box[1]) if log_target_box else ""
                ),
                "target_x2": (
                    int(log_target_box[2]) if log_target_box else ""
                ),
                "target_y2": (
                    int(log_target_box[3]) if log_target_box else ""
                ),
                # ---- V3 quality模式追加列 ----
                "verify_state": verify_state_col,
                "verify_hits": verify_hits_col,
                "verify_required": verify_required_col,
                "quality_score": quality_score_col,
                "det_quality": det_quality_col,
                "sharpness_quality": sharpness_quality_col,
                "completeness_quality": completeness_quality_col,
                "temporal_quality": temporal_quality_col,
                "identity_quality": identity_quality_col,
                "p0_similarity": p0_similarity_col,
                "top2_proto_mean": top2_proto_mean_col,
                "trusted_vote_count": trusted_vote_count_col,
                "trusted_proto_count": trusted_proto_count_col,
                "tentative_proto_count": tentative_proto_count_col,
                "memory_update_allowed": memory_update_allowed_col,
                "memory_update_reject_reason": (
                    memory_update_reject_reason_col
                ),
                "prototype_similarities": prototype_similarities_col,
            }
        )

        # V6.15：完整候选日志写出（纯增量日志，不参与任何判断分支）。
        # 覆盖 checkpoint 帧全部在场 track（含特征提取失败/未评分者），
        # 候选框一律取自本帧 tracker 输出快照（_fc_snapshot），
        # 不借用 frame_log 中旧目标框；坐标为原始视频像素 int xyxy。
        # 日志写入异常不静默吞掉：任由异常抛出终止运行。
        if (
            full_candidate_writer is not None
            and reid_updated
            and _fc_snapshot is not None
        ):
            _fc_scored = sorted(
                new_similarity_by_id.items(),
                key=lambda item: item[1],
                reverse=True,
            )
            _fc_rank = {
                tid_item: rank
                for rank, (tid_item, _) in enumerate(_fc_scored, start=1)
            }
            _fc_top1 = _fc_scored[0][1] if _fc_scored else None
            _fc_top2 = (
                _fc_scored[1][1] if len(_fc_scored) > 1 else None
            )
            _fc_is_accept_frame = event in (
                "TARGET_REACQUIRED", "SAME_ID_REACQUIRED",
            )

            for _fc_tid, _fc_box, _fc_conf in _fc_snapshot["tracks"]:
                row = {k: "" for k in FULL_CANDIDATE_FIELDS}
                row["run_id"] = os.environ.get("V75_RUN_ID", "")
                row["query_gt_id"] = os.environ.get("V75_QUERY_GT_ID", "")
                row["frame_index"] = frame_index
                row["gt_frame"] = frame_index + 1
                row["state_before_scoring"] = _fc_snapshot["state_before"]
                row["state_after_scoring"] = state
                row["search_episode_id"] = search_episode_counter
                row["candidate_track_id"] = _fc_tid
                row["x1"], row["y1"], row["x2"], row["y2"] = _fc_box
                row["box_width"] = _fc_box[2] - _fc_box[0]
                row["box_height"] = _fc_box[3] - _fc_box[1]
                row["box_source"] = "tracker_track_object"
                row["box_source_frame"] = frame_index
                row["det_confidence"] = repr(float(_fc_conf))
                row["feature_source_frame"] = frame_index
                row["feature_reused"] = False
                row["confirmation_hits_after"] = reacquire_candidate_hits
                row["final_accept_this_frame"] = bool(
                    _fc_is_accept_frame and _fc_tid == target_id
                )

                _fc_sim = new_similarity_by_id.get(_fc_tid)
                if _fc_sim is None:
                    row["missing_reason"] = "feature_extract_failed"
                else:
                    row["best_score"] = repr(float(_fc_sim))
                    row["candidate_rank"] = _fc_rank[_fc_tid]
                    row["frame_top1_score"] = (
                        repr(float(_fc_top1))
                        if _fc_top1 is not None else ""
                    )
                    row["frame_top2_score"] = (
                        repr(float(_fc_top2))
                        if _fc_top2 is not None else ""
                    )
                    row["frame_margin"] = (
                        repr(float(_fc_top1 - _fc_top2))
                        if _fc_top2 is not None else ""
                    )
                    row["threshold_ok"] = bool(
                        _fc_sim >= args.reid_threshold
                    )
                    row["margin_ok"] = (
                        True
                        if _fc_top2 is None
                        else bool(
                            _fc_sim - _fc_top2 >= args.reid_margin
                        )
                    )
                    match_d = memory_eval_by_id.get(_fc_tid)
                    if match_d is None:
                        row["missing_reason"] = "eval_snapshot_missing"
                    elif args.memory_mode in ("quality", "isolated"):
                        row["missing_reason"] = (
                            "unexpected_eval_snapshot_type"
                        )
                    else:
                        # 决策时刻（写入前）快照：与 candidate_scoring_log
                        # 的 decision_* 列同一份数据
                        row["p0_similarity"] = repr(
                            float(match_d["p0_sim"])
                        )
                        row["all_proto_sims_full"] = json.dumps(
                            {
                                str(pid): repr(float(s))
                                for pid, s in zip(
                                    match_d["bank_proto_ids"],
                                    match_d["sims_full"],
                                )
                            }
                        )
                        row["best_proto_id"] = match_d["best_proto_id"]
                        row["best_proto_source_frame"] = match_d[
                            "best_proto_frame"
                        ]
                        row["bank_version"] = match_d["bank_version"]
                        row["bank_proto_ids"] = json.dumps(
                            match_d["bank_proto_ids"]
                        )
                        row["bank_source_frames"] = json.dumps(
                            match_d["bank_source_frames"]
                        )
                        row["bank_K"] = len(match_d["bank_proto_ids"])

                full_candidate_writer.writerow(row)

            full_candidate_file.flush()

        # V3.1：ReID checkpoint帧记录全部候选人评分（纯诊断日志，
        # 只读重算，不参与任何判断分支）
        if candidate_scoring_writer is not None and reid_updated:
            ranked_scoring = sorted(
                new_similarity_by_id.items(),
                key=lambda item: item[1],
                reverse=True,
            )
            rank_by_id = {
                tid_item: rank
                for rank, (tid_item, _) in enumerate(
                    ranked_scoring, start=1)
            }
            others_max = (
                ranked_scoring[1][1]
                if len(ranked_scoring) > 1
                else None
            )

            for tid_item, sim_item in new_similarity_by_id.items():
                scoring_row = {k: "" for k in CANDIDATE_SCORING_FIELDS}
                scoring_row["frame_index"] = frame_index
                scoring_row["state"] = state
                scoring_row["candidate_track_id"] = tid_item
                scoring_row["target_id"] = (
                    target_id if target_id is not None else ""
                )
                scoring_row["candidate_rank"] = rank_by_id[tid_item]
                scoring_row["threshold_ok"] = (
                    sim_item >= args.reid_threshold
                )
                scoring_row["margin_ok"] = (
                    True
                    if others_max is None
                    else sim_item - others_max >= args.reid_margin
                )

                # 全原型相似度（quality/isolated用评分缓存，single/multi只读重算）
                if args.memory_mode in ("quality", "isolated"):
                    score_d = memory_eval_by_id.get(tid_item)
                    if score_d is not None:
                        scoring_row["prototype_similarities"] = json.dumps(
                            {
                                str(pid): round(s, 4)
                                for pid, s in score_d[
                                    "prototype_similarities"
                                ].items()
                            }
                        )
                        scoring_row["p0_similarity"] = round(
                            score_d["p0_sim"], 4
                        )
                        scoring_row["max_trusted_similarity"] = round(
                            score_d["max_trusted_sim"], 4
                        )
                        scoring_row["top2_proto_mean"] = round(
                            score_d["top2_mean_trusted"], 4
                        )
                        scoring_row["trusted_vote_count"] = score_d[
                            "trusted_vote_count"
                        ]
                        # consensus_ok仅quality适用；
                        # isolated确认不使用共识门，该列留空
                        if args.memory_mode == "quality":
                            consensus_ok_item, _ = memory.consensus_pass(
                                score_d,
                                args.quality_min_votes,
                                args.quality_p0_strict_sim,
                            )
                            scoring_row["consensus_ok"] = consensus_ok_item
                else:
                    # V6.13：决策分数一律取自评分时刻快照（同帧写入之前）。
                    # match_d 为快照字典（见评分循环），不再使用任何写入后
                    # 重算值充当决策分。
                    match_d = memory_eval_by_id.get(tid_item)
                    if match_d is not None:
                        # 4dp 兼容列（只读展示；门控不使用该列）
                        scoring_row["max_trusted_similarity"] = round(
                            match_d["best_sim"], 4
                        )
                        # 修复：真实 p0 余弦（全精度 repr；
                        # v71/v72 此列误写为 best_proto_source_frame）
                        scoring_row["p0_similarity"] = repr(
                            float(match_d["p0_sim"])
                        )
                        scoring_row["best_proto_id"] = match_d[
                            "best_proto_id"
                        ]
                        scoring_row["best_proto_source_frame"] = match_d[
                            "best_proto_frame"
                        ]
                        scoring_row["decision_best_sim_full"] = repr(
                            float(match_d["best_sim"])
                        )
                        scoring_row["decision_sims_full"] = json.dumps(
                            {
                                str(pid): repr(float(s))
                                for pid, s in zip(
                                    match_d["bank_proto_ids"],
                                    match_d["sims_full"],
                                )
                            }
                        )
                        scoring_row["bank_proto_ids"] = json.dumps(
                            match_d["bank_proto_ids"]
                        )
                        scoring_row["bank_source_frames"] = json.dumps(
                            match_d["bank_source_frames"]
                        )
                        scoring_row["bank_version"] = match_d[
                            "bank_version"
                        ]
                        # 决策时刻原型集合的 4dp 可读视图（同一份快照）
                        scoring_row["prototype_similarities"] = json.dumps(
                            {
                                str(pid): round(float(s), 4)
                                for pid, s in zip(
                                    match_d["bank_proto_ids"],
                                    match_d["sims_full"],
                                )
                            }
                        )
                    feat_item = None
                    if tid_item in track_ids:
                        feat_item = current_features[
                            track_ids.index(tid_item)
                        ]
                    feat_v = validate_feature(
                        feat_item, memory.feature_dim
                    ) if feat_item is not None else None
                    # 写入后重算（可能已包含同帧新原型）：单列保存并明确
                    # 标注 post_write，仅诊断用，绝不冒充决策分数。
                    if feat_v is not None and memory.prototypes:
                        scoring_row[
                            "prototype_similarities_post_write_4dp"
                        ] = json.dumps(
                            {
                                str(p["proto_id"]): round(
                                    float(np.clip(
                                        np.dot(p["feature"], feat_v),
                                        -1.0,
                                        1.0,
                                    )),
                                    4,
                                )
                                for p in memory.prototypes
                            }
                        )

                # 质量分量（quality/isolated；与13.1同口径）
                if args.memory_mode in ("quality", "isolated"):
                    if tid_item in track_ids:
                        idx_item = track_ids.index(tid_item)

                        if (
                            not target_lost
                            and tid_item == target_id
                        ):
                            temporal_item = min(
                                1.0,
                                stable_visible_frames
                                / args.quality_temporal_window,
                            )
                        else:
                            age_item = (
                                frame_index
                                - track_first_seen.get(
                                    tid_item, frame_index
                                )
                                + 1
                            )
                            temporal_item = min(
                                1.0,
                                age_item / args.quality_temporal_window,
                            )

                        q_item = compute_observation_quality(
                            frame,
                            coordinates[idx_item],
                            confidences[idx_item],
                            temporal_value=temporal_item,
                        )
                        ident_item = (
                            round(score_d["top2_mean_trusted"], 4)
                            if score_d is not None
                            else 0.0
                        )
                        scoring_row["det_confidence"] = round(
                            q_item["det_confidence"], 4
                        )
                        scoring_row["sharpness"] = round(
                            q_item["sharpness"], 4
                        )
                        scoring_row["completeness"] = round(
                            q_item["completeness"], 4
                        )
                        scoring_row["temporal_consistency"] = round(
                            q_item["temporal_consistency"], 4
                        )
                        scoring_row["identity_consistency"] = ident_item
                        scoring_row["quality_score"] = round(
                            weighted_quality_score(q_item, ident_item),
                            4,
                        )

                # 确认进度与决策原因（描述性，不影响判断）
                if target_lost and tid_item == reacquire_candidate_id:
                    scoring_row["confirmation_count"] = (
                        reacquire_candidate_hits
                    )
                    if args.memory_mode == "quality":
                        gates_item = (
                            scoring_row["threshold_ok"]
                            and scoring_row["margin_ok"]
                            and scoring_row["consensus_ok"]
                        )
                    else:
                        # single/multi无共识门，确认条件=阈值+分差
                        gates_item = (
                            scoring_row["threshold_ok"]
                            and scoring_row["margin_ok"]
                        )
                    if gates_item and (
                        reacquire_candidate_hits >= reid_confirmations
                    ):
                        scoring_row["decision_reason"] = (
                            "top_candidate_confirmed"
                        )
                    elif gates_item:
                        scoring_row["decision_reason"] = (
                            f"gate_pass_hits_{reacquire_candidate_hits}"
                        )
                    else:
                        scoring_row["decision_reason"] = (
                            "top_candidate_gate_failed"
                        )
                elif (
                    event == "VERIFY_STARTED"
                    and tid_item == target_id
                ):
                    scoring_row["decision_reason"] = (
                        "entered_verify_window"
                    )
                    scoring_row["confirmation_count"] = (
                        reacquire_candidate_hits
                    )
                elif (
                    args.memory_mode == "quality"
                    and event == "TARGET_REACQUIRED"
                    and tid_item == target_id
                ):
                    scoring_row["decision_reason"] = "verify_passed"
                elif (not target_lost) and tid_item == target_id:
                    scoring_row["decision_reason"] = (
                        "current_target_scoring"
                    )
                else:
                    scoring_row["decision_reason"] = "scored_only"

                candidate_scoring_writer.writerow(scoring_row)

            candidate_scoring_file.flush()

        # 重捕获候选确认完成后清理候选状态（延迟到CSV写入后，
        # 以便日志保留最终hits）
        if event in (
            "TARGET_REACQUIRED",
            "SAME_ID_REACQUIRED",
            "VERIFY_STARTED",
        ):
            (reacquire_candidate_id,
             reacquire_candidate_hits,
             reacquire_candidate_similarity,
             _, _) = update_reacquire_confirmation(
                reacquire_candidate_id,
                reacquire_candidate_hits,
                None, False, "reacquired",
            )

        # V3：VERIFYING通过（在CSV行写入后执行升级动作）——
        # 通过第二段稳定观察的tentative原型升级为trusted
        if verify_pass_pending:
            verify_pass_pending = False
            verifying = False
            verify_hits = 0

            promoted_ids = memory.promote_tentative(
                target_id,
                frame_index,
            )

            for promoted_id in promoted_ids:
                write_memory_log(
                    {
                        "frame_index": frame_index,
                        "decision": "promoted",
                        "reason": "second_stable_observation",
                        "proto_id": promoted_id,
                        "source_track_id": target_id,
                        "pre_best_sim": "",
                        "replaced_proto_id": "",
                        "memory_size_after": memory.size,
                        "proto_trusted": True,
                        "quality_score": "",
                        "created_after_reacquire": True,
                        "note": (
                            f"VERIFYING通过({args.verify_frames}帧)，"
                            f"tentative升级为trusted"
                        ),
                    }
                )

            if promoted_ids:
                print(
                    f"VERIFYING通过（已记录TARGET_REACQUIRED）："
                    f"tentative原型升级为trusted："
                    f"{[f'proto_{p}' for p in promoted_ids]}"
                )
            else:
                print(
                    "VERIFYING通过（已记录TARGET_REACQUIRED）："
                    "进入TRACKING"
                    "（无可升级的tentative原型）"
                )

        # V6.11 prefix_multi：记录本帧 target_id 供下一帧连续跟踪判定
        _prev_target_id = target_id

        # 按Q退出
        if key == ord("q"):
            exit_reason = "q_key"
            break


except KeyboardInterrupt:
    exit_reason = "interrupted"
    print("\n收到中断信号，正在退出...")

except Exception as e:
    exit_reason = "exception"
    print(f"运行异常：{e}")
    raise

finally:
    # =====================================================
    # 14. 关闭日志、视频和所有OpenCV窗口
    # =====================================================

    # ---- 稳定运行FPS汇总（真实wall-clock，不用视频时长估算）----
    # 用处理帧数÷对应实际经过时间计算，不取逐帧FPS算术平均
    print("=" * 60)
    print("运行汇总")
    print("=" * 60)
    print(f"source_fps（输入视频标称FPS）: {video_fps:.2f}")

    if stable_frame_count > 0 and stable_start_time is not None:
        stable_end_time = time.perf_counter()
        stable_elapsed_sec = stable_end_time - stable_start_time
        stable_fps = stable_frame_count / stable_elapsed_sec
        avg_frame_ms = (stable_elapsed_sec * 1000.0) / stable_frame_count
        print(
            f"processing_fps（实际处理吞吐量，排除前{WARMUP_FRAMES}预热帧）: "
            f"{stable_fps:.2f}"
        )
        print(f"average_frame_ms（稳定帧平均耗时）: {avg_frame_ms:.2f}")
        print(
            f"  统计范围: {stable_frame_count}帧 / "
            f"{stable_elapsed_sec:.2f}s（wall-clock）"
        )
    else:
        print(
            f"稳定帧数不足，无法计算processing_fps"
            f"（预热帧={WARMUP_FRAMES}）"
        )

    # ---- ReID耗时统计（排除预热，仅统计正式推理）----
    print("-" * 60)
    print("ReID耗时统计（已排除预热）")
    print("-" * 60)
    print(f"cold_start_reid_ms（首次调用，含JIT/缓存加载）: "
          f"{cold_start_reid_ms:.2f}")

    if reid_times_list:
        import statistics as _stats
        _sorted = sorted(reid_times_list)
        _n = len(_sorted)
        _p95_idx = max(0, int(_n * 0.95 + 0.5) - 1)
        _p95 = _sorted[_p95_idx]
        print(f"正式ReID调用次数: {_n}")
        print(f"  mean:   {_stats.mean(_sorted):.2f} ms")
        print(f"  median: {_stats.median(_sorted):.2f} ms")
        print(f"  P95:    {_p95:.2f} ms")
        print(f"  min:    {_sorted[0]:.2f} ms")
        print(f"  max:    {_sorted[-1]:.2f} ms")
    else:
        print("正式ReID调用次数: 0（本视频未触发任何ReID推理）")
    print("=" * 60)

    # ---- 结束日志：区分文件自然结束、按Q退出和异常中止 ----
    # 保留真实最后状态，不因target_id非空就写TRACKING

    if exit_reason == "auto_select_failed":
        # 选人失败已在循环内记录，不再重复
        pass
    else:
        if exit_reason == "video_ended":
            final_event = "VIDEO_ENDED"
            # D2: 视频结束时显式清零状态机
            (reacquire_candidate_id,
             reacquire_candidate_hits,
             reacquire_candidate_similarity,
             _, _) = update_reacquire_confirmation(
                reacquire_candidate_id,
                reacquire_candidate_hits,
                None, False, "video_ended",
            )
        elif exit_reason == "q_key":
            final_event = "QUIT"
        elif exit_reason == "interrupted":
            final_event = "INTERRUPTED"
        else:
            final_event = "EXIT"

        # 检查自动选人是否未到达
        if (
            args.select_frame is not None
            and not auto_select_done
            and not auto_select_failed
        ):
            print(
                f"警告：视频在帧{frame_counter - 1}结束，"
                f"未到达自动选人帧{args.select_frame}"
            )

        # 使用last_state作为真实最后状态
        try:
            write_log_row(
                {
                    "frame_index": frame_counter,
                    "video_time_sec": (
                        round(
                            time.perf_counter()
                            - program_start_time,
                            4,
                        )
                        if is_camera_source
                        else round(
                            frame_counter / video_fps, 4
                        )
                    ),
                    "state": last_state,
                    "target_id": (
                        target_id
                        if target_id is not None
                        else ""
                    ),
                    "candidate_id": (
                        reacquire_candidate_id
                        if reacquire_candidate_id is not None
                        else ""
                    ),
                    "detection_conf": "",
                    "target_similarity": "",
                    "top1_id": "",
                    "top1_similarity": "",
                    "top2_id": "",
                    "top2_similarity": "",
                    "reacquire_hits": 0,
                    "reacquire_required": reid_confirmations,
                    "event": final_event,
                    "previous_target_id": "",
                    "yolo_inference_ms": "",
                    "reid_inference_ms": 0,
                    "reid_updated": False,
                    "similarity_age_frames": "",
                    "action": last_action,
                    "frame_acquire_ms": "",
                    "total_frame_ms": "",
                    "processing_fps": "",
                    "is_warmup": False,
                    "memory_mode": args.memory_mode,
                    "memory_size": memory.size,
                    "sim_eval_id": "",
                    "target_sim_initial": "",
                    "memory_best_sim": "",
                    "memory_hit_proto_id": "",
                    "memory_hit_proto_frame": "",
                    "reid_device": args.reid_device,
                    "target_x1": "",
                    "target_y1": "",
                    "target_x2": "",
                    "target_y2": "",
                    "verify_state": "",
                    "verify_hits": "",
                    "verify_required": "",
                    "quality_score": "",
                    "det_quality": "",
                    "sharpness_quality": "",
                    "completeness_quality": "",
                    "temporal_quality": "",
                    "identity_quality": "",
                    "p0_similarity": "",
                    "top2_proto_mean": "",
                    "trusted_vote_count": "",
                    "trusted_proto_count": "",
                    "tentative_proto_count": "",
                    "memory_update_allowed": "",
                    "memory_update_reject_reason": "",
                    "prototype_similarities": "",
                }
            )
        except Exception:
            pass

    # ---- 无论何种方式退出都正确关闭CSV ----
    try:
        log_file.close()
    except Exception:
        pass

    # ---- 关闭记忆更新日志 ----
    if memory_log_file is not None:
        try:
            memory_log_file.close()
        except Exception:
            pass

    # ---- 关闭候选人评分诊断日志 ----
    if candidate_scoring_file is not None:
        try:
            candidate_scoring_file.close()
        except Exception:
            pass

    # ---- V6.15：关闭完整候选日志 ----
    if full_candidate_file is not None:
        try:
            full_candidate_file.close()
        except Exception:
            pass

    # ---- V6.16：关闭合格观测池日志 ----
    if obs_pool_file is not None:
        try:
            obs_pool_file.close()
        except Exception:
            pass

    if state_machine_file is not None:
        try:
            state_machine_file.close()
        except Exception:
            pass

    # ---- 释放输出视频 ----
    if video_writer is not None:
        try:
            video_writer.release()
        except Exception:
            pass

    # ---- 关闭结果生成器 ----
    try:
        results_iter.close()
    except Exception:
        pass

    # ---- V6.11：保存运行摘要 JSON ----
    try:
        import statistics as _stats2
        _reid_mean = (_stats2.mean(reid_times_list)
                      if reid_times_list else None)
        _collect_mean = (_stats2.mean(prefix_collect_times)
                         if prefix_collect_times else None)
        _proto_list = []
        for _p in memory.prototypes:
            _proto_list.append({
                "proto_id": _p.get("proto_id"),
                "source_frame": _p.get("source_frame"),
                "source_track_id": _p.get("source_track_id"),
            })
        _summary = {
            "memory_mode": args.memory_mode,
            "v613_arm": (
                "q" if args.memory_mode == "prefix_multi"
                else ("q_minus" if args.memory_mode == "prefix_minus"
                      else args.memory_mode)
            ),
            "v613_obs_quality_gates_applied": (
                args.memory_mode == "prefix_multi"
            ),
            "exit_reason": exit_reason,
            "stable_fps": (stable_fps if stable_frame_count > 0
                           and stable_start_time is not None else None),
            "avg_frame_ms": (avg_frame_ms if stable_frame_count > 0
                             and stable_start_time is not None else None),
            "cold_start_reid_ms": cold_start_reid_ms,
            "reid_call_count": len(reid_times_list),
            "reid_mean_ms": _reid_mean,
            "prefix_collect_call_count": len(prefix_collect_times),
            "prefix_collect_mean_ms": _collect_mean,
            "memory_capacity": memory.capacity,
            "memory_size": memory.size,
            "prefix_frozen": prefix_frozen,
            "prefix_freeze_frame": prefix_freeze_frame,
            "prefix_freeze_gt_frame": (prefix_freeze_frame + 1
                                       if prefix_freeze_frame is not None
                                       else None),
            "prototypes": _proto_list,
            "bank_version": bank_version,
        }
        if run_dir is not None:
            (run_dir / "run_summary.json").write_text(
                json.dumps(_summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"运行摘要已保存：{run_dir / 'run_summary.json'}")
    except Exception as _e:
        print(f"运行摘要保存失败：{_e}")

    # ---- 关闭所有OpenCV窗口 ----
    cv2.destroyAllWindows()
