"""多维聚合模块"""
import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def aggregate_by_dimension(
    df: pd.DataFrame,
    dimension: str = "all"
) -> Dict[str, pd.DataFrame]:
    """
    按指定维度聚合归因结果

    Args:
        df: 含归因结果的数据框
        dimension: 聚合维度 (dept/doctor/coder/drg/all)

    Returns:
        Dict: 各维度聚合结果
    """
    logger.info(f"按维度 [{dimension}] 聚合归因结果...")

    rejection_df = df[df["has_rejection"] == 1].copy()
    if len(rejection_df) == 0:
        logger.warning("无拒付记录，返回空聚合结果")
        return {}

    results = {}

    if dimension in ["dept", "all"]:
        results["dept"] = _aggregate_by_dept(rejection_df)

    if dimension in ["doctor", "all"]:
        results["doctor"] = _aggregate_by_doctor(rejection_df)

    if dimension in ["coder", "all"]:
        results["coder"] = _aggregate_by_coder(rejection_df)

    if dimension in ["drg", "all"]:
        results["drg"] = _aggregate_by_drg(rejection_df)

    if dimension in ["reject_type", "all"]:
        results["reject_type"] = _aggregate_by_reject_type(rejection_df)

    # 全局汇总
    results["overall"] = _aggregate_overall(rejection_df)

    logger.info(f"聚合完成: {list(results.keys())}")
    return results


def _aggregate_by_dept(df: pd.DataFrame) -> pd.DataFrame:
    """按科室聚合"""
    if "dept" not in df.columns:
        return pd.DataFrame()

    grouped = df.groupby("dept").agg({
        "reject_amount": ["sum", "count", "mean"],
        "order_shapley": "mean",
        "encoding_shapley": "mean",
        "audit_shapley": "mean",
        "has_rejection": "count"
    }).round(4)

    grouped.columns = [
        "total_reject_amount", "rejection_count", "avg_reject_amount",
        "order_contribution", "encoding_contribution", "audit_contribution",
        "total_cases"
    ]

    # 标准化三环节贡献
    contrib_cols = ["order_contribution", "encoding_contribution", "audit_contribution"]
    row_sums = grouped[contrib_cols].sum(axis=1)
    for col in contrib_cols:
        grouped[col + "_norm"] = (grouped[col] / row_sums).fillna(1/3)

    # 计算责任指数（加权综合）
    grouped["responsibility_index"] = (
        grouped["order_contribution_norm"] * 0.35 +
        grouped["encoding_contribution_norm"] * 0.45 +
        grouped["audit_contribution_norm"] * 0.20
    ).round(4)

    grouped = grouped.sort_values("responsibility_index", ascending=False)
    grouped = grouped.reset_index()

    return grouped


def _aggregate_by_doctor(df: pd.DataFrame) -> pd.DataFrame:
    """按医生聚合"""
    if "doctor" not in df.columns:
        return pd.DataFrame()

    grouped = df.groupby("doctor").agg({
        "reject_amount": ["sum", "count", "mean"],
        "order_shapley": "mean",
        "encoding_shapley": "mean",
        "audit_shapley": "mean",
        "dept": "first"  # 保留科室信息
    }).round(4)

    grouped.columns = [
        "total_reject_amount", "rejection_count", "avg_reject_amount",
        "order_contribution", "encoding_contribution", "audit_contribution",
        "dept"
    ]

    # 标准化
    contrib_cols = ["order_contribution", "encoding_contribution", "audit_contribution"]
    row_sums = grouped[contrib_cols].sum(axis=1)
    for col in contrib_cols:
        grouped[col + "_norm"] = (grouped[col] / row_sums).fillna(1/3)

    grouped["responsibility_index"] = (
        grouped["order_contribution_norm"] * 0.35 +
        grouped["encoding_contribution_norm"] * 0.45 +
        grouped["audit_contribution_norm"] * 0.20
    ).round(4)

    grouped = grouped.sort_values("responsibility_index", ascending=False)
    grouped = grouped.reset_index()

    return grouped


def _aggregate_by_coder(df: pd.DataFrame) -> pd.DataFrame:
    """按编码员聚合"""
    if "coder" not in df.columns:
        return pd.DataFrame()

    grouped = df.groupby("coder").agg({
        "reject_amount": ["sum", "count", "mean"],
        "order_shapley": "mean",
        "encoding_shapley": "mean",
        "audit_shapley": "mean",
    }).round(4)

    grouped.columns = [
        "total_reject_amount", "rejection_count", "avg_reject_amount",
        "order_contribution", "encoding_contribution", "audit_contribution"
    ]

    # 标准化
    contrib_cols = ["order_contribution", "encoding_contribution", "audit_contribution"]
    row_sums = grouped[contrib_cols].sum(axis=1)
    for col in contrib_cols:
        grouped[col + "_norm"] = (grouped[col] / row_sums).fillna(1/3)

    grouped["responsibility_index"] = (
        grouped["order_contribution_norm"] * 0.35 +
        grouped["encoding_contribution_norm"] * 0.45 +
        grouped["audit_contribution_norm"] * 0.20
    ).round(4)

    grouped = grouped.sort_values("responsibility_index", ascending=False)
    grouped = grouped.reset_index()

    return grouped


def _aggregate_by_drg(df: pd.DataFrame) -> pd.DataFrame:
    """按DRG病组聚合"""
    if "drg_code" not in df.columns:
        return pd.DataFrame()

    grouped = df.groupby("drg_code").agg({
        "reject_amount": ["sum", "count", "mean"],
        "order_shapley": "mean",
        "encoding_shapley": "mean",
        "audit_shapley": "mean",
        "drg_name": "first"
    }).round(4)

    grouped.columns = [
        "total_reject_amount", "rejection_count", "avg_reject_amount",
        "order_contribution", "encoding_contribution", "audit_contribution",
        "drg_name"
    ]

    # 标准化
    contrib_cols = ["order_contribution", "encoding_contribution", "audit_contribution"]
    row_sums = grouped[contrib_cols].sum(axis=1)
    for col in contrib_cols:
        grouped[col + "_norm"] = (grouped[col] / row_sums).fillna(1/3)

    grouped["responsibility_index"] = (
        grouped["order_contribution_norm"] * 0.35 +
        grouped["encoding_contribution_norm"] * 0.45 +
        grouped["audit_contribution_norm"] * 0.20
    ).round(4)

    grouped = grouped.sort_values("responsibility_index", ascending=False)
    grouped = grouped.reset_index()

    return grouped


def _aggregate_by_reject_type(df: pd.DataFrame) -> pd.DataFrame:
    """按拒付类型聚合"""
    if "reject_type_detail" not in df.columns:
        return pd.DataFrame()

    grouped = df.groupby("reject_type_detail").agg({
        "reject_amount": ["sum", "count", "mean"],
        "order_shapley": "mean",
        "encoding_shapley": "mean",
        "audit_shapley": "mean",
    }).round(4)

    grouped.columns = [
        "total_reject_amount", "rejection_count", "avg_reject_amount",
        "order_contribution", "encoding_contribution", "audit_contribution"
    ]

    # 标准化
    contrib_cols = ["order_contribution", "encoding_contribution", "audit_contribution"]
    row_sums = grouped[contrib_cols].sum(axis=1)
    for col in contrib_cols:
        grouped[col + "_norm"] = (grouped[col] / row_sums).fillna(1/3)

    grouped["responsibility_index"] = (
        grouped["order_contribution_norm"] * 0.35 +
        grouped["encoding_contribution_norm"] * 0.45 +
        grouped["audit_contribution_norm"] * 0.20
    ).round(4)

    grouped = grouped.sort_values("responsibility_index", ascending=False)
    grouped = grouped.reset_index()

    return grouped


def _aggregate_overall(df: pd.DataFrame) -> pd.DataFrame:
    """全局汇总"""
    total_reject = df["reject_amount"].sum()
    total_cases = len(df)

    overall = {
        "total_reject_amount": round(total_reject, 2),
        "total_cases": total_cases,
        "rejection_rate": round(len(df) / total_cases * 100, 2) if total_cases > 0 else 0,
        "order_contribution": round(df["order_shapley"].mean(), 4),
        "encoding_contribution": round(df["encoding_shapley"].mean(), 4),
        "audit_contribution": round(df["audit_shapley"].mean(), 4),
    }

    # 标准化
    total = overall["order_contribution"] + overall["encoding_contribution"] + overall["audit_contribution"]
    if total > 0:
        overall["order_contribution_norm"] = round(overall["order_contribution"] / total, 4)
        overall["encoding_contribution_norm"] = round(overall["encoding_contribution"] / total, 4)
        overall["audit_contribution_norm"] = round(overall["audit_contribution"] / total, 4)

    return pd.DataFrame([overall])


def generate_dimension_combination(
    df: pd.DataFrame,
    dim1: str,
    dim2: str
) -> pd.DataFrame:
    """生成两维度交叉聚合"""
    if dim1 not in df.columns or dim2 not in df.columns:
        return pd.DataFrame()

    grouped = df.groupby([dim1, dim2]).agg({
        "reject_amount": ["sum", "count"],
        "order_shapley": "mean",
        "encoding_shapley": "mean",
        "audit_shapley": "mean",
    }).round(4)

    grouped.columns = [
        "total_reject_amount", "rejection_count",
        "order_contribution", "encoding_contribution", "audit_contribution"
    ]

    grouped = grouped.reset_index()
    return grouped
