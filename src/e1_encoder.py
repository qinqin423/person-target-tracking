# -*- coding: utf-8 -*-
"""E1 OSNet 外部 ReID 后端。

与 score_candidates_osnet.py 逐字对齐：
- 权重：OSNet x1.0（torchreid 1.4.0，MSMT17-combineall，4101 类）；
  torch.load(weights_only=False) -> 去 module. 前缀 -> 键集合/形状断言 ->
  load_state_dict -> eval().to("cuda:0")；
- 裁剪：整数 bbox 像素区域 frame[y1:y2, x1:x2]，坐标先 clamp 到
  实际帧尺寸（safe_crop，由 frame.shape 取得宽高，不写死分辨率）；
- 预处理：build_transforms(height=256, width=128,
  transforms="random_flip") 的 test 分支（Resize256x128+ToTensor+
  ImageNet 归一化），BGR->RGB 经 PIL.Image.fromarray(c[:,:,::-1])；
- 归一化：model(x) 得到 512 维 float32 后在外部做 L2（<=1e-12 -> None）；
- 精度：全 float32，不使用 fp16；CUDA 设备 cuda:0。

在线脚本以 extract_e1_features(frame, boxes_xyxy, embed) 调用，
返回值与 v5frozen.extract_reid_features 同构（逐框一个特征或 None，
顺序与输入框严格对齐）。
"""
import sys
from collections import OrderedDict
from pathlib import Path


def build_e1(weights_path, torchreid_path):
    """构建 E1 OSNet 嵌入函数。

    Args:
        weights_path: OSNet 权重 .pth 文件路径。
        torchreid_path: deep-person-reid 源码目录（含 torchreid 包）。

    Returns:
        (embed, ncls, model)
    """
    torchreid_path = str(Path(torchreid_path).resolve())
    if torchreid_path not in sys.path:
        sys.path.insert(0, torchreid_path)

    import torch
    from torchreid.models.osnet import osnet_x1_0
    from torchreid.data.transforms import build_transforms

    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    clean = OrderedDict((k[7:] if k.startswith("module.") else k, v)
                        for k, v in sd.items())
    ncls = int(clean["classifier.weight"].shape[0])
    model = osnet_x1_0(num_classes=ncls, pretrained=False, loss="softmax")
    msd = model.state_dict()
    assert set(clean) == set(msd), "E1 张量键集合不匹配"
    assert all(tuple(clean[k].shape) == tuple(msd[k].shape)
               for k in clean), "E1 张量形状冲突"
    model.load_state_dict(clean)
    model.eval().to("cuda:0")
    _tr, te = build_transforms(height=256, width=128,
                               transforms="random_flip")

    @torch.no_grad()
    def embed(bgr_crops):
        import numpy as np
        from PIL import Image
        ts = [te(Image.fromarray(cr[:, :, ::-1])) for cr in bgr_crops]
        if not ts:
            return []
        x = torch.stack(ts, 0).to("cuda:0")
        v = model(x).cpu().numpy().astype(np.float32)
        n = np.linalg.norm(v, axis=1, keepdims=True)
        return [None if ni <= 1e-12 else (v[i] / n[i]).reshape(-1)
                for i, ni in enumerate(n)]

    return embed, ncls, model


def safe_crop(frame, box):
    """按整数 bbox 裁剪帧，坐标 clamp 到实际帧尺寸。

    frame.shape = (H, W, C)；宽高由帧本身决定，不写死。
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    cx1 = max(0, min(int(x1), w))
    cy1 = max(0, min(int(y1), h))
    cx2 = max(0, min(int(x2), w))
    cy2 = max(0, min(int(y2), h))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return frame[cy1:cy2, cx1:cx2]


def extract_e1_features(frame, boxes_xyxy, embed):
    """与 v5frozen.extract_reid_features 同构的在线接口。

    boxes_xyxy: 跟踪输出的整数 xyxy（.int().tolist()）。
    返回 list[None|np.ndarray(512,float32,L2=1)]，与输入框一一对应。
    无效/空裁剪对应 None（调用方 zip(track_ids, feats) 时跳过，
    与 E0 在线路径行为一致）。
    """
    if not boxes_xyxy:
        return []
    crops = []
    for box in boxes_xyxy:
        crops.append(safe_crop(frame, box))
    feats = embed([cr for cr in crops if cr is not None])
    out = []
    fi = 0
    for cr in crops:
        if cr is None:
            out.append(None)
        else:
            out.append(feats[fi])
            fi += 1
    return out
