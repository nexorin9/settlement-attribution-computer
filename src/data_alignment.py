"""数据对齐模块 - 三源数据关联"""
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional

logger = logging.getLogger(__name__)


def merge_three_sources(
    orders: pd.DataFrame,
    encodings: pd.DataFrame,
    audit_results: pd.DataFrame,
    time_window_days: int = 3
) -> Tuple[pd.DataFrame, Dict]:
    """
    将医嘱、编码、审核三源数据按患者ID、就诊ID、时间窗口关联对齐

    Args:
        orders: 医嘱数据
        encodings: 编码记录
        audit_results: 医保审核结果
        time_window_days: 时间窗口（默认3天）

    Returns:
        merged_df: 合并后的数据框
        match_report: 匹配质量报告
    """
    logger.info("开始三源数据对齐...")

    # Step 1: 医嘱 × 编码 (基于 patient_id + visit_id)
    merged_oe = pd.merge(
        orders,
        encodings,
        on=["patient_id", "visit_id"],
        how="left",
        suffixes=("", "_enc")
    )
    oe_match_count = merged_oe["encoding_date"].notna().sum()
    oe_match_rate = oe_match_count / len(orders) * 100 if len(orders) > 0 else 0
    logger.info(f"医嘱-编码匹配: {oe_match_count}/{len(orders)} ({oe_match_rate:.1f}%)")

    # Step 2: × 审核 (基于 patient_id + visit_id)
    # 尝试时间窗口对齐（编码日期 ± time_window_days）
    merged = pd.merge(
        merged_oe,
        audit_results,
        on=["patient_id", "visit_id"],
        how="left",
        suffixes=("", "_audit")
    )

    # 如果直接匹配率低，尝试宽松匹配
    if merged["reject_amount"].isna().mean() > 0.5:
        # 宽松匹配：允许 visit_id 不同但 patient_id 相同 + 时间接近
        logger.info("尝试宽松时间窗口匹配...")
        merged_strict = merged.copy()
        merged = _loose_time_match(merged_strict, encodings, audit_results, time_window_days)

    audit_match_count = merged["reject_amount"].notna().sum()
    audit_match_rate = audit_match_count / len(orders) * 100 if len(orders) > 0 else 0
    logger.info(f"审核匹配: {audit_match_count}/{len(orders)} ({audit_match_rate:.1f}%)")

    # Step 3: 标记拒付记录
    merged["has_rejection"] = (merged["reject_amount"] > 0).astype(int)

    # 构建匹配质量报告
    match_report = {
        "total_orders": len(orders),
        "order_encoding_matched": int(oe_match_count),
        "order_encoding_match_rate": round(oe_match_rate, 2),
        "audit_matched": int(audit_match_count),
        "audit_match_rate": round(audit_match_rate, 2),
        "rejection_count": int(merged["has_rejection"].sum()),
        "rejection_rate": round(merged["has_rejection"].mean() * 100, 2),
    }

    logger.info(f"数据对齐完成: 共 {len(merged)} 条记录, {match_report['rejection_count']} 笔拒付")
    return merged, match_report


def _loose_time_match(
    merged: pd.DataFrame,
    encodings: pd.DataFrame,
    audit_results: pd.DataFrame,
    window_days: int
) -> pd.DataFrame:
    """宽松时间窗口匹配"""
    result = merged.copy()

    unmatched_mask = result["reject_amount"].isna()
    unmatched_visits = result.loc[unmatched_mask, ["patient_id", "visit_id"]].drop_duplicates()

    for _, row in unmatched_visits.iterrows():
        pid = row["patient_id"]
        vid = row["visit_id"]

        # 查找同一患者的其他就诊记录
        patient_enc = encodings[encodings["patient_id"] == pid]
        patient_audit = audit_results[audit_results["patient_id"] == pid]

        if len(patient_enc) == 0 or len(patient_audit) == 0:
            continue

        # 取最近的编码日期
        latest_enc_date = patient_enc["encoding_date"].max()
        if pd.isna(latest_enc_date):
            continue

        # 查找时间窗口内的审核记录
        window_start = latest_enc_date - pd.Timedelta(days=window_days)
        window_end = latest_enc_date + pd.Timedelta(days=window_days)

        matching_audit = patient_audit[
            (patient_audit["audit_date"] >= window_start) &
            (patient_audit["audit_date"] <= window_end)
        ]

        if len(matching_audit) > 0:
            best_match = matching_audit.iloc[0]
            idx = result[(result["patient_id"] == pid) & (result["visit_id"] == vid)].index
            for col in ["audit_date", "claim_amount", "paid_amount", "reject_amount",
                        "reject_reason", "reject_type", "appeal_result"]:
                if col in best_match.index and col in result.columns:
                    result.loc[idx, col] = best_match[col]

    return result


def get_unmatched_report(
    orders: pd.DataFrame,
    encodings: pd.DataFrame,
    audit_results: pd.DataFrame,
    merged: pd.DataFrame
) -> Dict:
    """生成未匹配记录追踪报告"""
    matched_visits = set(merged[merged["encoding_date"].notna()]["visit_id"].unique())
    total_visits = set(orders["visit_id"].unique())

    unmatched_visits = total_visits - matched_visits

    unmatched_orders = orders[orders["visit_id"].isin(unmatched_visits)]

    report = {
        "total_visits": len(total_visits),
        "matched_visits": len(matched_visits),
        "unmatched_visits": len(unmatched_visits),
        "unmatched_rate": round(len(unmatched_visits) / len(total_visits) * 100, 2) if total_visits else 0,
        "top_unmatched_depts": unmatched_orders.groupby("dept").size().head(5).to_dict() if "dept" in unmatched_orders.columns else {},
    }

    return report
