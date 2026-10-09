"""V2基础多原型身份记忆模块。

设计约束：
- single模式：仅使用p0固定参考，不在线更新（与V1基线行为一致）。
- multi模式：p0永久保留，允许按规则写入/替换后续原型。
- 所有特征做L2归一化，并检查维度、有限值和非零范数。
- 匹配规则：与所有原型计算余弦相似度，取最大值。
- 打分必须先于写入：调用方先match完成身份判断，再决定是否insert。
- 本模块不含清晰度/完整性等质量评分，是基础对照方法，
  不宣称能彻底防止身份污染。
"""

import numpy as np


def validate_feature(feature, expected_dim=512):
    """校验并L2归一化特征。无效时返回None。

    检查项：非None、维度正确、全部为有限值、范数非零。
    """

    if feature is None:
        return None

    arr = np.asarray(feature, dtype=np.float32).reshape(-1)

    if arr.shape[0] != expected_dim:
        return None

    if not np.all(np.isfinite(arr)):
        return None

    norm = np.linalg.norm(arr)

    if norm <= 1e-12:
        return None

    return arr / norm


class MemoryBank:
    """原型集合 M={p0,p1,...}。

    - p0：初始参考，永久保留，不更新、不替换。
    - 容量上限为K；超过容量时替换最早加入的非初始原型。
    - K=1时只保留p0，拒绝一切写入。
    """

    def __init__(self, capacity=5, feature_dim=512):
        if capacity < 1:
            raise ValueError("capacity必须大于或等于1")

        self.capacity = capacity
        self.feature_dim = feature_dim

        # 每个原型：proto_id / feature / source_frame / source_track_id / added_frame
        self.prototypes = []
        self._next_proto_id = 0

    @property
    def size(self):
        return len(self.prototypes)

    @property
    def initial_feature(self):
        """p0特征，未初始化时返回None。"""

        if not self.prototypes:
            return None
        return self.prototypes[0]["feature"]

    def set_initial(self, feature, frame_index, track_id):
        """设置初始参考p0。返回proto_id，特征无效时返回None。"""

        feat = validate_feature(feature, self.feature_dim)
        if feat is None:
            return None

        self.prototypes = [
            {
                "proto_id": self._next_proto_id,
                "feature": feat,
                "source_frame": frame_index,
                "source_track_id": track_id,
                "added_frame": frame_index,
            }
        ]
        self._next_proto_id += 1

        return self.prototypes[0]["proto_id"]

    def match(self, feature):
        """与所有原型比较，取最大余弦相似度。

        返回 (best_sim, best_proto_id, best_source_frame, p0_sim)；
        特征无效或记忆为空时返回None。
        本方法只读，不会修改记忆。
        """

        feat = validate_feature(feature, self.feature_dim)

        if feat is None or not self.prototypes:
            return None

        sims = [
            float(
                np.clip(
                    np.dot(p["feature"], feat),
                    -1.0,
                    1.0,
                )
            )
            for p in self.prototypes
        ]

        best_index = int(np.argmax(sims))
        best = self.prototypes[best_index]

        # 第一个原型即p0
        p0_sim = sims[0]

        return (
            sims[best_index],
            best["proto_id"],
            best["source_frame"],
            p0_sim,
        )

    def insert(self, feature, frame_index, track_id):
        """写入新原型。

        调用方必须已用更新前的记忆完成打分和写入条件判断。
        超过容量时替换最早加入的非初始原型；p0永不被替换。
        K=1时拒绝写入。

        返回 (proto_id, replaced_proto_id)；
        拒绝或特征无效时返回 (None, None)。
        """

        feat = validate_feature(feature, self.feature_dim)

        if feat is None:
            return None, None

        if self.capacity <= 1:
            return None, None

        if not self.prototypes:
            # 防御性处理：未初始化p0时不允许写入
            return None, None

        replaced_proto_id = None

        if len(self.prototypes) >= self.capacity:
            # 替换最早加入的非初始原型（p0不参与替换）
            victim = min(
                self.prototypes[1:],
                key=lambda p: p["added_frame"],
            )
            replaced_proto_id = victim["proto_id"]
            self.prototypes.remove(victim)

        proto = {
            "proto_id": self._next_proto_id,
            "feature": feat,
            "source_frame": frame_index,
            "source_track_id": track_id,
            "added_frame": frame_index,
        }
        self.prototypes.append(proto)
        self._next_proto_id += 1

        return proto["proto_id"], replaced_proto_id

    def reset(self):
        """清空记忆（例如按R重新选人）。不删除任何历史实验文件。"""

        self.prototypes = []
        self._next_proto_id = 0


class QualityMemoryBank:
    """V3质量感知可信多原型身份记忆（--memory-mode quality专用）。

    与V2 MemoryBank的关键差异：
    - 每个原型携带可信度与来源信息：trusted/tentative、质量分、来源状态、
      是否产生于重捕获之后（created_after_reacquire）等。
    - p0永久trusted且不可被替换。
    - 评分（重捕获与写入打分）只允许trusted原型参与；
      tentative原型仅记录，不参与任何评分。
    - 写入的trusted/tentative属性由调用方决定：
      重捕获前的正常TRACKING写入可为trusted（需通过质量门），
      任何重捕获之后的观测一律先写入tentative。
    - tentative原型只有在"第二段稳定观察"（其来源track再次通过完整
      VERIFYING验证）后，由调用方调用promote_tentative升级为trusted。
    - 容量淘汰只替换最早写入的tentative原型，绝不替换p0与trusted原型。
    - 本模块不做图像质量计算，各质量分量由调用方计算后传入。
    - 打分必须先于写入：调用方先score完成身份判断，再决定是否insert。
    """

    def __init__(self, capacity=5, feature_dim=512):
        if capacity < 1:
            raise ValueError("capacity必须大于或等于1")

        self.capacity = capacity
        self.feature_dim = feature_dim

        # 每个原型包含完整可信度与来源元数据（见insert/set_initial）
        self.prototypes = []
        self._next_proto_id = 0

    @property
    def size(self):
        return len(self.prototypes)

    @property
    def initial_feature(self):
        """p0特征，未初始化时返回None。"""

        if not self.prototypes:
            return None
        return self.prototypes[0]["feature"]

    def set_initial(
        self,
        feature,
        frame_index,
        track_id,
        quality=None,
    ):
        """设置初始参考p0。p0永久trusted。特征无效时返回None。

        quality为调用方计算的质量分量字典（可缺省，缺省分量记0）。
        """

        feat = validate_feature(feature, self.feature_dim)
        if feat is None:
            return None

        q = quality or {}

        self.prototypes = [
            {
                "proto_id": self._next_proto_id,
                "feature": feat,
                "source_frame": frame_index,
                "source_track_id": track_id,
                "source_state": "SELECTING",
                "created_after_reacquire": False,
                "trusted": True,
                "quality_score": float(q.get("quality_score", 0.0)),
                "p0_similarity": 1.0,
                "trusted_consensus": True,
                "det_confidence": float(q.get("det_confidence", 0.0)),
                "completeness": float(q.get("completeness", 0.0)),
                "sharpness": float(q.get("sharpness", 0.0)),
                "temporal_consistency": float(
                    q.get("temporal_consistency", 0.0)
                ),
                "identity_consistency": float(
                    q.get("identity_consistency", 1.0)
                ),
                "added_frame": frame_index,
            }
        ]
        self._next_proto_id += 1

        return self.prototypes[0]["proto_id"]

    def score(self, feature, consensus_sim):
        """对全部原型计算相似度，返回评分明细（只读，不修改记忆）。

        - 正式评分（max_trusted_sim）只由trusted原型参与；
        - prototype_similarities包含全部原型（含tentative），仅作记录；
        - trusted_vote_count为相似度>=consensus_sim的trusted原型数量。

        特征无效或记忆为空时返回None。
        """

        feat = validate_feature(feature, self.feature_dim)

        if feat is None or not self.prototypes:
            return None

        sims_all = {}
        sims_trusted = []

        for p in self.prototypes:
            sim = float(
                np.clip(np.dot(p["feature"], feat), -1.0, 1.0)
            )
            sims_all[p["proto_id"]] = sim

            if p["trusted"]:
                sims_trusted.append((sim, p))

        if not sims_trusted:
            # 防御性处理：p0恒为trusted，正常不会发生
            return None

        sims_trusted.sort(key=lambda item: item[0], reverse=True)

        best_sim, best_proto = sims_trusted[0]

        # trusted相似度top2均值（只有p0时等于p0相似度）
        if len(sims_trusted) >= 2:
            top2_mean = (
                sims_trusted[0][0] + sims_trusted[1][0]
            ) / 2.0
        else:
            top2_mean = sims_trusted[0][0]

        trusted_vote_count = sum(
            1 for sim, _ in sims_trusted if sim >= consensus_sim
        )

        return {
            "max_trusted_sim": best_sim,
            "best_proto_id": best_proto["proto_id"],
            "best_proto_frame": best_proto["source_frame"],
            "p0_sim": sims_all[self.prototypes[0]["proto_id"]],
            "top2_mean_trusted": top2_mean,
            "trusted_vote_count": trusted_vote_count,
            "trusted_proto_count": len(sims_trusted),
            "tentative_proto_count": len(self.prototypes)
            - len(sims_trusted),
            "prototype_similarities": sims_all,
        }

    def consensus_pass(self, score, min_votes, p0_strict_sim):
        """可信原型共识规则。

        - trusted原型数>=2：至少min_votes个trusted原型达到共识阈值；
        - 只有p0一个trusted原型：p0必须通过更严格门控p0_strict_sim。

        返回 (是否通过, 原因字符串)。
        """

        if score["trusted_proto_count"] <= 1:
            ok = score["p0_sim"] >= p0_strict_sim
            return ok, ("p0_strict_ok" if ok else "p0_strict_fail")

        ok = score["trusted_vote_count"] >= min_votes
        return ok, ("consensus_ok" if ok else "consensus_fail")

    def insert(
        self,
        feature,
        frame_index,
        track_id,
        trusted=False,
        source_state="",
        created_after_reacquire=False,
        quality=None,
    ):
        """写入新原型（trusted或tentative由调用方指定）。

        调用方必须已用更新前的trusted记忆完成打分和写入条件判断。
        超过容量时替换最早写入的tentative原型；
        p0与trusted原型绝不参与替换；无可替换槽位时拒绝。

        返回 (proto_id, replaced_proto_id)；
        拒绝或特征无效时返回 (None, None)。
        """

        feat = validate_feature(feature, self.feature_dim)

        if feat is None:
            return None, None

        if self.capacity <= 1:
            return None, None

        if not self.prototypes:
            # 防御性处理：未初始化p0时不允许写入
            return None, None

        replaced_proto_id = None

        if len(self.prototypes) >= self.capacity:
            tentative_protos = [
                p for p in self.prototypes if not p["trusted"]
            ]

            if not tentative_protos:
                # 只剩p0与trusted原型，无槽位可替换
                return None, None

            victim = min(
                tentative_protos,
                key=lambda p: p["added_frame"],
            )
            replaced_proto_id = victim["proto_id"]
            self.prototypes.remove(victim)

        q = quality or {}

        proto = {
            "proto_id": self._next_proto_id,
            "feature": feat,
            "source_frame": frame_index,
            "source_track_id": track_id,
            "source_state": source_state,
            "created_after_reacquire": created_after_reacquire,
            "trusted": bool(trusted),
            "quality_score": float(q.get("quality_score", 0.0)),
            "p0_similarity": float(q.get("p0_similarity", 0.0)),
            "trusted_consensus": bool(trusted),
            "det_confidence": float(q.get("det_confidence", 0.0)),
            "completeness": float(q.get("completeness", 0.0)),
            "sharpness": float(q.get("sharpness", 0.0)),
            "temporal_consistency": float(
                q.get("temporal_consistency", 0.0)
            ),
            "identity_consistency": float(
                q.get("identity_consistency", 0.0)
            ),
            "added_frame": frame_index,
        }
        self.prototypes.append(proto)
        self._next_proto_id += 1

        return proto["proto_id"], replaced_proto_id

    def promote_tentative(self, source_track_id, frame_index):
        """将指定来源track的tentative原型升级为trusted。

        调用时机：该来源track重新经历丢失后，再次通过完整
        VERIFYING验证（即获得"第二段稳定观察"）时。

        返回本次升级的proto_id列表。
        """

        promoted = []

        for p in self.prototypes:
            if (
                not p["trusted"]
                and p["source_track_id"] == source_track_id
            ):
                p["trusted"] = True
                p["trusted_consensus"] = True
                p["added_frame"] = frame_index
                promoted.append(p["proto_id"])

        return promoted

    def reset(self):
        """清空记忆（例如按R重新选人）。不删除任何历史实验文件。"""

        self.prototypes = []
        self._next_proto_id = 0
