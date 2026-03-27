"""医嘱特征提取模块"""
import pandas as pd
import numpy as np
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


def extract_order_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    从医嘱数据中提取与拒付相关的特征

    特征列表:
    - diagnosis_completeness: 诊断填写完整度 (0-1)
    - diagnosis_count_abnormal: 诊断数量是否异常（过少或过多）
    - surgery_coding_rate: 手术操作编码率 (0-1)
    - icd_coding_rate: ICD编码填写率 (0-1)
    - item_count_abnormal: 计费项目数异常检测
    - amount_outlier: 金额异常检测
    """
    logger.info("提取医嘱环节特征...")
    features = pd.DataFrame(index=df.index)

    # 1. 诊断填写完整度
    features["diagnosis_completeness"] = _calc_diagnosis_completeness(df)

    # 2. 诊断数量异常
    features["diagnosis_count_abnormal"] = _calc_diagnosis_count_abnormal(df)

    # 3. 手术操作编码率
    features["surgery_coding_rate"] = _calc_surgery_coding_rate(df)

    # 4. ICD编码填写率
    features["icd_coding_rate"] = df["diagnosis_icd"].notna().astype(float)

    # 5. 计费项目数异常
    features["item_count_abnormal"] = _calc_item_count_abnormal(df)

    # 6. 金额异常检测
    features["amount_outlier"] = _calc_amount_outlier(df)

    # 7. 药品适应症匹配（简化版）
    features["drug_indication_match"] = _calc_drug_indication_match(df)

    # 综合医嘱风险得分 (0-1, 越高风险越大)
    features["order_risk_score"] = (
        (1 - features["diagnosis_completeness"]) * 0.2 +
        features["diagnosis_count_abnormal"] * 0.15 +
        (1 - features["surgery_coding_rate"]) * 0.2 +
        (1 - features["icd_coding_rate"]) * 0.15 +
        features["item_count_abnormal"] * 0.1 +
        features["amount_outlier"] * 0.1 +
        (1 - features["drug_indication_match"]) * 0.1
    )

    # 合并原始数据
    result = pd.concat([df, features], axis=1)
    logger.info(f"医嘱特征提取完成: {len(features.columns)} 个特征")
    return result


def _calc_diagnosis_completeness(df: pd.DataFrame) -> pd.Series:
    """计算诊断填写完整度"""
    if "diagnosis_main" not in df.columns:
        return pd.Series(0.5, index=df.index)

    main_filled = df["diagnosis_main"].notna() & (df["diagnosis_main"] != "")
    return main_filled.astype(float)


def _calc_diagnosis_count_abnormal(df: pd.DataFrame) -> pd.Series:
    """计算诊断数量是否异常（<1 或 >10 视为异常）"""
    if "diagnosis_count" not in df.columns:
        return pd.Series(0, index=df.index)

    abnormal = (df["diagnosis_count"] < 1) | (df["diagnosis_count"] > 10)
    return abnormal.astype(float)


def _calc_surgery_coding_rate(df: pd.DataFrame) -> pd.Series:
    """计算手术操作编码率"""
    if "surgery_name" not in df.columns or "surgery_code" not in df.columns:
        return pd.Series(1.0, index=df.index)

    # 有手术名称但无编码 = 未规范填写
    has_surgery = df["surgery_name"].notna() & (df["surgery_name"] != "")
    coded = df["surgery_code"].notna() & (df["surgery_code"] != "")

    rate = pd.Series(1.0, index=df.index)
    mask = has_surgery
    rate[mask] = coded[mask].astype(float)
    return rate


def _calc_item_count_abnormal(df: pd.DataFrame) -> pd.Series:
    """计算计费项目数是否异常"""
    if "item_count" not in df.columns:
        return pd.Series(0, index=df.index)

    # 0项（可能漏计费）或 > 50项（可能分解计费）视为异常
    abnormal = (df["item_count"] == 0) | (df["item_count"] > 50)
    return abnormal.astype(float)


def _calc_amount_outlier(df: pd.DataFrame) -> pd.Series:
    """计算金额异常（使用IQR方法）"""
    if "order_amount" not in df.columns:
        return pd.Series(0, index=df.index)

    amounts = df["order_amount"].fillna(0)
    Q1 = amounts.quantile(0.25)
    Q3 = amounts.quantile(0.75)
    IQR = Q3 - Q1
    upper_bound = Q3 + 3 * IQR  # 使用3倍IQR减少误报

    outlier = amounts > upper_bound
    return outlier.astype(float)


def _calc_drug_indication_match(df: pd.DataFrame) -> pd.Series:
    """
    药品-诊断一致性检查（简化规则）
    这里使用简化逻辑：主要检查是否有主诊断
    """
    if "diagnosis_main" not in df.columns:
        return pd.Series(0.5, index=df.index)

    # 有主诊断且非空 = 基本匹配
    matched = df["diagnosis_main"].notna() & (df["diagnosis_main"] != "")
    return matched.astype(float)


def get_feature_importance_summary(features: pd.DataFrame) -> Dict:
    """获取特征重要性摘要"""
    feature_cols = [
        "diagnosis_completeness", "diagnosis_count_abnormal",
        "surgery_coding_rate", "icd_coding_rate",
        "item_count_abnormal", "amount_outlier", "drug_indication_match"
    ]

    available_cols = [c for c in feature_cols if c in features.columns]
    if not available_cols:
        return {}

    summary = {}
    for col in available_cols:
        summary[col] = {
            "mean": round(features[col].mean(), 4),
            "std": round(features[col].std(), 4),
            "min": round(features[col].min(), 4),
            "max": round(features[col].max(), 4),
        }

    return summary
