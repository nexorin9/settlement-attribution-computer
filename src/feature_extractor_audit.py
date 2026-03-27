"""审核特征提取模块"""
import pandas as pd
import numpy as np
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)

# 拒付类型映射
REJECT_TYPE_PATTERNS = {
    "高码高靠": ["高码", "高靠", "升级", "过度编码"],
    "低码低套": ["低码", "低套", "降级", "编码不足"],
    "分解住院": ["分解", "拆分", "多次住院"],
    "挂名住院": ["挂名", "虚假", "冒名"],
    "过度医疗": ["过度", "滥用", "不合理"],
    "材料违规": ["材料", "耗材", "高值"],
    "用药违规": ["用药", "药品", "合理用药"],
}


def extract_audit_features(df: pd.DataFrame, historical_data: bool = False) -> pd.DataFrame:
    """
    从医保审核结果中提取拒付相关特征

    特征列表:
    - reject_type_classification: 拒付类型分类
    - reject_amount_ratio: 拒付金额占比
    - appeal_success_rate: 申诉成功率
    - audit_frequency: 审核批次稳定性（被拒频率）
    - audit_severity: 审核严格度指标
    """
    logger.info("提取审核环节特征...")
    features = pd.DataFrame(index=df.index)

    # 1. 拒付类型分类
    features["reject_type_detail"] = _classify_reject_type(df)

    # 2. 拒付金额占比
    features["reject_amount_ratio"] = _calc_reject_ratio(df)

    # 3. 申诉成功率
    features["appeal_success_rate"] = _calc_appeal_success(df)

    # 4. 审核批次稳定性
    features["audit_frequency"] = _calc_audit_frequency(df)

    # 5. 审核严格度
    features["audit_severity"] = _calc_audit_severity(df)

    # 6. 审核宽松度（基于历史申诉成功率）
    features["audit_leniency"] = _calc_audit_leniency(df, historical_data)

    result = pd.concat([df, features], axis=1)
    logger.info(f"审核特征提取完成: {len(features.columns)} 个特征")
    return result


def _classify_reject_type(df: pd.DataFrame) -> pd.Series:
    """将拒付原因归类到标准类型"""
    result = pd.Series("未知", index=df.index)

    if "reject_reason" not in df.columns and "reject_type" not in df.columns:
        return result

    text_col = "reject_type" if "reject_type" in df.columns else "reject_reason"
    text = df[text_col].astype(str).str.lower()

    for standard_type, keywords in REJECT_TYPE_PATTERNS.items():
        for kw in keywords:
            if text.str.contains(kw, na=False).any():
                mask = text.str.contains(kw, na=False)
                result[mask] = standard_type

    return result


def _calc_reject_ratio(df: pd.DataFrame) -> pd.Series:
    """拒付金额占比"""
    if "reject_amount" not in df.columns or "claim_amount" not in df.columns:
        return pd.Series(0.0, index=df.index)

    claim = df["claim_amount"].fillna(0)
    reject = df["reject_amount"].fillna(0)

    ratio = pd.Series(0.0, index=df.index)
    mask = claim > 0
    ratio[mask] = reject[mask] / claim[mask]

    return ratio.clip(0, 1)


def _calc_appeal_success(df: pd.DataFrame) -> pd.Series:
    """申诉成功率"""
    if "appeal_result" not in df.columns:
        return pd.Series(0.5, index=df.index)  # 未知 = 中等

    appeal = df["appeal_result"].astype(str).str.lower()
    success = appeal.isin(["通过", "成功", "同意", "approved", "success", "yes"])
    failed = appeal.isin(["不通过", "拒绝", "驳回", "rejected", "failed", "no"])
    pending = appeal.isin(["未申诉", "待审核", "pending", "none", ""]) | appeal.isna()

    result = pd.Series(0.5, index=df.index)  # 默认中等
    result[success] = 1.0
    result[failed] = 0.0
    result[pending] = 0.5

    return result


def _calc_audit_frequency(df: pd.DataFrame) -> pd.Series:
    """
    计算审核频率（被拒次数 / 总审核次数）
    简化版本：每条记录初始频率为0，后续按组内统计
    """
    # 实际频率需要在聚合后计算
    return pd.Series(0.5, index=df.index)


def _calc_audit_severity(df: pd.DataFrame) -> pd.Series:
    """审核严格度指标"""
    # 拒付金额占比越高 = 审核越严格
    ratio = _calc_reject_ratio(df)

    severity = pd.Series(0.5, index=df.index)
    severity[ratio > 0] = ratio[ratio > 0]

    return severity


def _calc_audit_leniency(df: pd.DataFrame, historical_data: bool) -> pd.Series:
    """审核宽松度（基于历史申诉成功率）"""
    if not historical_data or "appeal_result" not in df.columns:
        return pd.Series(0.5, index=df.index)  # 默认中等

    # 基于历史数据估算宽松度
    appeal = df["appeal_result"].astype(str).str.lower()
    success_rate = (appeal.isin(["通过", "成功", "approved", "yes"])).mean()

    # 申诉成功率高 = 审核宽松（容易放过问题）
    # 申诉成功率低 = 审核严格
    leniency = 1.0 - success_rate
    return pd.Series(leniency, index=df.index)


def aggregate_audit_features(merged_df: pd.DataFrame) -> pd.DataFrame:
    """聚合审核特征（按科室/医生维度）"""
    if "dept" not in merged_df.columns or "reject_amount" not in merged_df.columns:
        return merged_df

    # 计算各科室的拒付频率
    dept_audit_freq = merged_df.groupby("dept").agg({
        "reject_amount": ["sum", "count", "mean"]
    })
    dept_audit_freq.columns = ["dept_reject_sum", "dept_audit_count", "dept_reject_mean"]

    merged_df = merged_df.merge(dept_audit_freq, on="dept", how="left")

    # 计算科室审核频率
    merged_df["dept_reject_rate"] = merged_df["dept_reject_sum"] / merged_df["dept_audit_count"]

    return merged_df


def get_audit_feature_summary(features: pd.DataFrame) -> Dict:
    """获取审核特征摘要"""
    feature_cols = [
        "reject_amount_ratio", "appeal_success_rate",
        "audit_frequency", "audit_severity"
    ]

    available_cols = [c for c in feature_cols if c in features.columns]
    if not available_cols:
        return {}

    summary = {}
    for col in available_cols:
        summary[col] = {
            "mean": round(features[col].mean(), 4),
            "std": round(features[col].std(), 4),
        }

    if "reject_type_detail" in features.columns:
        type_counts = features["reject_type_detail"].value_counts().to_dict()
        summary["reject_type_distribution"] = type_counts

    return summary
