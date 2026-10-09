# -*- coding: utf-8 -*-
"""V6.16 记忆保存策略模块（纯函数式分派）。

五种策略共享同一合格观测池（调用方保证只在 q_pass 且特征有效时调用）：
- single ：仅 p0，任何观测不写入；
- first  ：最早 3 个合格观测填满额外槽位后不再写入；
- recent ：MemoryBank.insert 自带"满时替换最早非 p0 原型"= FIFO；
- random ：reservoir sampling（K-1=3 槽），rng 由调用方提供；
- diverse：与 V6.13 Q/prefix_multi 逐字节等价（0.92 去重 + 容量满拒绝，
           无替换），decision/reason 字符串必须与旧实现完全一致。

p0 永不替换。所有策略返回统一字典；只有 diverse 的字符串被行为一致性
核对依赖，其余策略字符串仅作诊断。
"""
import numpy as np


def _accept(memory, feat, frame_index, track_id):
    return memory.insert(feat, frame_index, track_id)


def apply_retention(mode, memory, feat, frame_index, track_id,
                    rng=None, pool_n=0, dedup_sim_max=0.92):
    """对一条合格观测应用保存策略。

    返回 dict：
      decision/reason       —— memory_log 口径
      new_proto_id          —— 接受时为新 proto_id，否则 ""
      replaced_proto_id     —— 发生替换时为旧 proto_id，否则 ""
      pool_n                —— 更新后的合格观测计数
      reservoir_j           —— random 的抽签结果（未抽签为 ""）
    """
    out = {"decision": "", "reason": "", "new_proto_id": "",
           "replaced_proto_id": "", "pool_n": pool_n + 1,
           "reservoir_j": ""}

    if mode == "single":
        out["decision"] = "rejected"
        out["reason"] = "retention_single_p0_only"
        return out

    if mode == "first":
        if memory.size >= memory.capacity:
            out["decision"] = "rejected"
            out["reason"] = "retention_first_full"
            return out
        nid, rid = _accept(memory, feat, frame_index, track_id)
        if nid is None:
            out["decision"] = "rejected"
            out["reason"] = "invalid_feature"
        else:
            out["decision"] = "accepted"
            out["reason"] = "retention_first"
            out["new_proto_id"] = nid
        return out

    if mode == "recent":
        # MemoryBank.insert 满时自动替换最早加入的非 p0 原型（FIFO）
        nid, rid = _accept(memory, feat, frame_index, track_id)
        if nid is None:
            out["decision"] = "rejected"
            out["reason"] = "invalid_feature"
        else:
            out["decision"] = "accepted"
            out["reason"] = "retention_recent_fifo"
            out["new_proto_id"] = nid
            out["replaced_proto_id"] = rid if rid is not None else ""
        return out

    if mode == "random":
        n_slots = memory.capacity - 1  # p0 独占 1 槽
        if memory.size < memory.capacity:
            nid, rid = _accept(memory, feat, frame_index, track_id)
            if nid is None:
                out["decision"] = "rejected"
                out["reason"] = "invalid_feature"
            else:
                out["decision"] = "accepted"
                out["reason"] = "retention_reservoir_fill"
                out["new_proto_id"] = nid
            return out
        j = int(rng.integers(0, out["pool_n"]))
        out["reservoir_j"] = j
        if j < n_slots:
            victim = memory.prototypes[1 + j]
            memory.prototypes.remove(victim)
            nid, rid = _accept(memory, feat, frame_index, track_id)
            if nid is None:
                out["decision"] = "rejected"
                out["reason"] = "invalid_feature"
            else:
                out["decision"] = "accepted"
                out["reason"] = "retention_reservoir_replace"
                out["new_proto_id"] = nid
                out["replaced_proto_id"] = victim["proto_id"]
        else:
            out["decision"] = "rejected"
            out["reason"] = "retention_reservoir_skip"
        return out

    if mode == "diverse":
        # 与 V6.13 Q/prefix_multi 逐字节等价：0.92 去重 -> 容量满拒绝 ->
        # 追加写入；无替换。decision/reason 字符串不得改动。
        sims = [float(np.dot(feat, p["feature"]))
                for p in memory.prototypes]
        max_sim = max(sims)
        if max_sim >= dedup_sim_max:
            out["decision"] = "rejected"
            out["reason"] = "duplicate"
            return out
        if memory.size >= memory.capacity:
            out["decision"] = "rejected"
            out["reason"] = "capacity_full"
            return out
        nid, rid = _accept(memory, feat, frame_index, track_id)
        if nid is None:
            out["decision"] = "rejected"
            out["reason"] = "invalid_feature"
        else:
            out["decision"] = "accepted"
            out["reason"] = "v69_quality_and_dedup_pass"
            out["new_proto_id"] = nid
            out["replaced_proto_id"] = rid if rid is not None else ""
        return out

    raise ValueError(f"未知 retention mode: {mode}")
