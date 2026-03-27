"""归因分析核心模块 - Shapley值计算"""
import pandas as pd
import numpy as np
import logging
import math
from typing import Dict, List, Tuple, Optional
from itertools import combinations

logger = logging.getLogger(__name__)

# 三个环节名称
PLAYERS = ["order", "encoding", "audit"]
N_PLAYERS = 3


def compute_shapley_attribution(
    merged_df: pd.DataFrame,
    n_samples: int = 100,
    random_state: int = 42
) -> pd.DataFrame:
    """
    计算每笔拒付的三环节Shapley值归因

    Args:
        merged_df: 合并后的数据框（含特征和标签）
        n_samples: Monte Carlo采样次数
        random_state: 随机种子

    Returns:
        attribution_df: 每条记录的Shapley值归因结果
    """
    logger.info("开始Shapley值归因计算...")

    np.random.seed(random_state)

    # 筛选有拒付的记录
    rejection_df = merged_df[merged_df["has_rejection"] == 1].copy()
    if len(rejection_df) == 0:
        logger.warning("没有拒付记录，归因结果全为0")
        return _empty_attribution_result(merged_df)

    logger.info(f"对 {len(rejection_df)} 笔拒付记录进行归因分析...")

    # 提取三环节特征
    order_features = _extract_order_features(rejection_df)
    encoding_features = _extract_encoding_features(rejection_df)
    audit_features = _extract_audit_features(rejection_df)

    # 构建联合特征矩阵
    n_records = len(rejection_df)

    # 计算每笔拒付的Shapley值
    shapley_values = np.zeros((n_records, N_PLAYERS))

    for i in range(n_records):
        if i % 50 == 0:
            logger.info(f"  归因进度: {i}/{n_records}")

        v_order = order_features[i]
        v_enc = encoding_features[i]
        v_audit = audit_features[i]

        shapley_values[i] = _compute_single_shapley(
            v_order, v_enc, v_audit, n_samples
        )

    # 构建归因结果DataFrame
    attribution_df = pd.DataFrame(
        shapley_values,
        columns=["order_shapley", "encoding_shapley", "audit_shapley"],
        index=rejection_df.index
    )

    # 归一化（确保三环节之和=1）
    row_sums = attribution_df.sum(axis=1)
    attribution_df = attribution_df.div(row_sums, axis=0).fillna(1/3)

    # 合并到原数据
    result = rejection_df.copy()
    for col in attribution_df.columns:
        result[col] = attribution_df[col]

    # 合并未拒付记录（归因为0）
    non_rejection = merged_df[merged_df["has_rejection"] == 0].copy()
    for col in ["order_shapley", "encoding_shapley", "audit_shapley"]:
        non_rejection[col] = 0.0

    final_df = pd.concat([result, non_rejection], axis=0)
    final_df = final_df.sort_index()

    _log_attribution_summary(final_df)
    logger.info("Shapley值归因计算完成")
    return final_df


def _extract_order_features(df: pd.DataFrame) -> np.ndarray:
    """提取医嘱环节风险特征"""
    risk_col = "order_risk_score" if "order_risk_score" in df.columns else "diagnosis_completeness"

    features = []
    for _, row in df.iterrows():
        # 使用多个特征综合计算医嘱环节风险
        order_risk = row.get("order_risk_score", 0.5)
        diag_complete = row.get("diagnosis_completeness", 1.0)
        surgery_rate = row.get("surgery_coding_rate", 1.0)

        # 综合风险值 (0-1, 越高问题越大)
        risk = 1 - (diag_complete * surgery_rate * (1 - order_risk * 0.5))
        risk = max(0.0, min(1.0, risk))
        features.append(risk)

    return np.array(features)


def _extract_encoding_features(df: pd.DataFrame) -> np.ndarray:
    """提取编码环节风险特征"""
    features = []
    for _, row in df.iterrows():
        enc_risk = row.get("encoding_risk_score", 0.5)
        enc_complete = row.get("encoding_completeness", 1.0)
        drg_success = row.get("drg_grouping_success", 0.5)

        risk = 1 - (enc_complete * (1 - enc_risk * 0.5) * drg_success)
        risk = max(0.0, min(1.0, risk))
        features.append(risk)

    return np.array(features)


def _extract_audit_features(df: pd.DataFrame) -> np.ndarray:
    """提取审核环节风险特征"""
    features = []
    for _, row in df.iterrows():
        audit_severity = row.get("audit_severity", 0.5)
        reject_ratio = row.get("reject_amount_ratio", 0.0)

        # 审核严格度（被拒得多不一定是审核问题，也可能是前端问题）
        # 这里用宽松度作为审核环节的"贡献"
        audit_risk = audit_severity * 0.5 + reject_ratio * 0.5
        features.append(audit_risk)

    return np.array(features)


def _compute_single_shapley(v1: float, v2: float, v3: float, n_samples: int) -> np.ndarray:
    """
    计算单个记录的Shapley值
    使用Monte Carlo近似方法

    合作博弈构建:
    - 基础风险向量: (v1, v2, v3) 分别代表医嘱/编码/审核三环节的风险水平
    - 价值函数: v(S) = sum(v_i for i in S) * (|S|/3)^0.5
      (子联盟越大，价值越接近实际风险总和，用平方根体现边际递减)
    - 最终归一化: phi / sum(phi)
    """
    total_risk = v1 + v2 + v3

    # 防止除零或总风险为0
    if total_risk < 1e-6:
        return np.array([1.0, 1.0, 1.0]) / 3.0

    def v(S_mask):
        """联盟价值函数"""
        coalition_risk = sum(val for i, val in enumerate([v1, v2, v3]) if S_mask[i])
        coalition_size = sum(S_mask)
        if coalition_size == 0:
            return 0.0
        # 规模因子: 单人联盟不打折, 联盟越大边际贡献越分散
        scale = (coalition_size / N_PLAYERS) ** 0.5
        return coalition_risk * scale

    shapley = np.zeros(N_PLAYERS)

    for _ in range(n_samples):
        # 随机排列决定计算顺序
        perm = np.random.permutation(N_PLAYERS)

        for i, idx in enumerate(perm):
            # 构建包含当前玩家的联盟
            S_with = [False] * N_PLAYERS
            for j in range(i + 1):
                S_with[perm[j]] = True

            # 构建不包含当前玩家的联盟
            S_without = [False] * N_PLAYERS
            for j in range(i):
                S_without[perm[j]] = True

            # 边际贡献
            marginal = v(S_with) - v(S_without)

            # Shapley权重
            s = sum(S_with) - 1  # 当前玩家加入前联盟大小
            weight = (math.factorial(s) * math.factorial(N_PLAYERS - s - 1)) / math.factorial(N_PLAYERS)

            shapley[idx] += marginal * weight

    # 归一化: 三环节贡献之和=1
    total = shapley.sum()
    if total > 0:
        shapley = shapley / total
    else:
        shapley = np.array([1.0, 1.0, 1.0]) / 3.0

    return shapley


def _log_attribution_summary(df: pd.DataFrame):
    """记录归因结果摘要"""
    rejection_df = df[df["has_rejection"] == 1]
    if len(rejection_df) == 0:
        return

    order_avg = rejection_df["order_shapley"].mean()
    enc_avg = rejection_df["encoding_shapley"].mean()
    audit_avg = rejection_df["audit_shapley"].mean()

    logger.info(f"归因结果均值 - 医嘱环节: {order_avg:.3f}, 编码环节: {enc_avg:.3f}, 审核环节: {audit_avg:.3f}")


def _empty_attribution_result(df: pd.DataFrame) -> pd.DataFrame:
    """返回空的归因结果"""
    result = df.copy()
    for col in ["order_shapley", "encoding_shapley", "audit_shapley"]:
        result[col] = 0.0
    return result


def compute_confidence_intervals(
    df: pd.DataFrame,
    n_bootstrap: int = 100,
    confidence_level: float = 0.95
) -> Dict:
    """
    计算归因结果的Bootstrap置信区间

    Args:
        df: 含归因结果的数据框
        n_bootstrap: Bootstrap重采样次数
        confidence_level: 置信水平

    Returns:
        ci_dict: 各环节的置信区间
    """
    rejection_df = df[df["has_rejection"] == 1]
    if len(rejection_df) < 10:
        return {p: (0.33, 0.34) for p in PLAYERS}

    alpha = 1 - confidence_level
    ci_dict = {}

    for player in PLAYERS:
        col = f"{player}_shapley"
        values = rejection_df[col].values

        bootstrap_means = []
        for _ in range(n_bootstrap):
            sample = np.random.choice(values, size=len(values), replace=True)
            bootstrap_means.append(sample.mean())

        lower = np.percentile(bootstrap_means, alpha / 2 * 100)
        upper = np.percentile(bootstrap_means, (1 - alpha / 2) * 100)
        mean = np.mean(values)

        ci_dict[player] = {
            "mean": round(mean, 4),
            "lower": round(lower, 4),
            "upper": round(upper, 4),
        }

    return ci_dict
