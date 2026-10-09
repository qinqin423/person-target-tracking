"""
重捕获确认状态机：纯状态转移函数。

Protocol Deviation D2 修复：
旧 person_similarity.py 实现在"同候选门控失败"时冻结 hits，
违反预登记的"连续3次确认"规范。此模块统一在线执行与离线 replay
的语义，避免两个实现漂移。

严格语义：
- gate_pass=True:
    same candidate -> hits += 1
    new candidate  -> pending_id = best_id, hits = 1
- gate_pass=False:
    无论候选是否变化 -> pending_id=None, hits=0, similarity=None
- 以下事件显式清零:
    no_candidate, candidate_vanished, target_lost, enter_searching,
    reacquired, manual_reset, video_ended, tracking
- hits >= reid_confirmations -> emitted=True（调用方执行重捕获动作并
  写 CSV 后，再用 transition='reacquired' 显式清零）
"""

REACQUIRE_TRANSITIONS = (
    "gate_check",          # 正常 ReID checkpoint，有 best_id
    "no_candidate",        # 无有效候选
    "candidate_vanished",  # 候选从 tracks 中消失
    "target_lost",         # TARGET_LOST 事件
    "enter_searching",     # 进入 SEARCHING 状态
    "reacquired",          # TARGET_REACQUIRED / SAME_ID / VERIFY_STARTED 已发出
    "manual_reset",        # 手动选择目标或 R 键重置
    "video_ended",         # 视频结束
    "tracking",            # TRACKING 状态（不累积搜索计数）
)

# 显式清零类转换
_RESET_TRANSITIONS = frozenset((
    "no_candidate", "candidate_vanished", "target_lost",
    "enter_searching", "reacquired", "manual_reset",
    "video_ended", "tracking",
))


def update_reacquire_confirmation(
    pending_id,
    hits,
    best_id,
    gate_pass,
    transition,
    similarity=None,
    best_similarity=None,
    reid_confirmations=3,
):
    """
    重捕获确认的纯状态转移函数。

    Args:
        pending_id: 当前候选 ID 或 None
        hits: 当前连续确认次数
        best_id: 本次 checkpoint 的最佳候选 ID（无候选时为 None）
        gate_pass: threshold + margin + consensus 是否全部通过
        transition: 转换类型，见 REACQUIRE_TRANSITIONS
        similarity: 当前缓存的候选相似度（可为 None）
        best_similarity: 本次 checkpoint 的最佳相似度（可为 None）
        reid_confirmations: 触发重捕获的确认次数阈值

    Returns:
        (pending_id, hits, similarity, emitted, reset_reason)
        - emitted: True 表示达到 reid_confirmations，应触发重捕获
        - reset_reason: 非空字符串表示本次转换执行了清零及原因
    """
    emitted = False
    reset_reason = ""

    if transition in _RESET_TRANSITIONS:
        return None, 0, None, emitted, transition

    if transition != "gate_check":
        # 未知转换：保守清零
        return None, 0, None, emitted, "unknown_transition"

    # ---- gate_check ----
    if gate_pass:
        if pending_id == best_id:
            new_hits = hits + 1
            new_id = best_id
        else:
            # 候选变化（或首次通过）：从 1 开始
            new_id = best_id
            new_hits = 1
        new_sim = (
            best_similarity if best_similarity is not None else similarity
        )
        if new_hits >= reid_confirmations:
            emitted = True
            # 不立即清零：调用方执行重捕获并写 CSV 后，
            # 用 transition='reacquired' 清零
            return new_id, new_hits, new_sim, True, ""
        return new_id, new_hits, new_sim, False, ""
    else:
        # 门控失败：无论候选是否变化，一律清零
        # （修复旧实现"同候选失败时冻结 hits"的 BUG）
        return None, 0, None, False, "gate_failed"
