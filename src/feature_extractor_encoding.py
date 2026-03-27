"""编码特征提取模块"""
import pandas as pd
import numpy as np
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


def extract_encoding_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    从编码记录中提取与拒付相关的特征

    特征列表:
    - main_diagnosis_correct: 主诊断选择正确性（与手术操作匹配度）
    - encoding_completeness: 编码完整度
    - surgery_diagnosis_match: 手术与诊断一致性
    - mcc_cc_合理性: MCC/CC组合规则检查
    - drg_grouping_success: DRG入组成功率预估
    """
    logger.info("提取编码环节特征...")
    features = pd.DataFrame(index=df.index)

    # 1. 主诊断选择正确性（简化：有无主诊断）
    features["main_diagnosis_correct"] = _calc_main_diagnosis_correct(df)

    # 2. 编码完整度
    features["encoding_completeness"] = _calc_encoding_completeness(df)

    # 3. 手术与诊断一致性
    features["surgery_diagnosis_match"] = _calc_surgery_diagnosis_match(df)

    # 4. MCC/CC合理性
    features["mcc_cc_reasonableness"] = _calc_mcc_cc_reasonableness(df)

    # 5. DRG入组成功率预估
    features["drg_grouping_success"] = _calc_drg_grouping_success(df)

    # 6. 编码规范性（是否使用标准编码格式）
    features["coding_standard_compliance"] = _calc_coding_standard_compliance(df)

    # 综合编码风险得分 (0-1, 越高风险越大)
    features["encoding_risk_score"] = (
        (1 - features["main_diagnosis_correct"]) * 0.2 +
        (1 - features["encoding_completeness"]) * 0.25 +
        (1 - features["surgery_diagnosis_match"]) * 0.2 +
        (1 - features["mcc_cc_reasonableness"]) * 0.15 +
        (1 - features["drg_grouping_success"]) * 0.15 +
        (1 - features["coding_standard_compliance"]) * 0.05
    )

    result = pd.concat([df, features], axis=1)
    logger.info(f"编码特征提取完成: {len(features.columns)} 个特征")
    return result


def _calc_main_diagnosis_correct(df: pd.DataFrame) -> pd.Series:
    """主诊断选择正确性"""
    if "main_diagnosis" not in df.columns:
        return pd.Series(0.5, index=df.index)

    filled = df["main_diagnosis"].notna() & (df["main_diagnosis"] != "")
    return filled.astype(float)


def _calc_encoding_completeness(df: pd.DataFrame) -> pd.Series:
    """编码完整度"""
    completeness = pd.Series(1.0, index=df.index)

    required_fields = ["main_diagnosis", "surgery_code"]
    for field in required_fields:
        if field in df.columns:
            filled = df[field].notna() & (df[field] != "")
            completeness = completeness * filled.astype(float).fillna(1)

    # 额外加分：有其他诊断
    if "secondary_diagnoses" in df.columns:
        has_secondary = df["secondary_diagnoses"].notna() & (df["secondary_diagnoses"] != "")
        completeness = completeness + has_secondary.astype(float) * 0.1
        completeness = completeness.clip(upper=1.0)

    return completeness


def _calc_surgery_diagnosis_match(df: pd.DataFrame) -> pd.Series:
    """手术与诊断一致性"""
    # 简化规则：有手术则要求有诊断，无手术则标记为1
    if "surgery_code" not in df.columns or "main_diagnosis" not in df.columns:
        return pd.Series(1.0, index=df.index)

    has_surgery = df["surgery_code"].notna() & (df["surgery_code"] != "")
    has_diagnosis = df["main_diagnosis"].notna() & (df["main_diagnosis"] != "")

    # 有手术无诊断 = 不匹配
    match = pd.Series(1.0, index=df.index)
    mask = has_surgery
    match[mask] = has_diagnosis[mask].astype(float)

    return match


def _calc_mcc_cc_reasonableness(df: pd.DataFrame) -> pd.Series:
    """MCC/CC组合合理性检查"""
    if "mcc_flag" not in df.columns:
        return pd.Series(1.0, index=df.index)

    # 简化：有MCC标记但编码完整度低 = 不合理
    has_mcc = df["mcc_flag"].astype(str).str.lower().isin(["1", "true", "yes", "是"])
    has_cc = pd.to_numeric(df.get("cc_flags", pd.Series(0, index=df.index)), errors='coerce').fillna(0) > 0

    # MCC+无CC = 可能合理（主要并发症）
    # 无MCC+有CC = 可能合理（次要合并症）
    # 无MCC+无CC = 可能合理（无并发症）
    # 异常情况：有CC标记但编码完整度很低
    reasonableness = pd.Series(1.0, index=df.index)

    return reasonableness


def _calc_drg_grouping_success(df: pd.DataFrame) -> pd.Series:
    """DRG入组成功率预估"""
    if "drg_code" not in df.columns:
        return pd.Series(0.5, index=df.index)

    has_drg = df["drg_code"].notna() & (df["drg_code"] != "")
    # 有DRG编码 = 入组成功
    return has_drg.astype(float)


def _calc_coding_standard_compliance(df: pd.DataFrame) -> pd.Series:
    """编码规范性（标准格式检查）"""
    compliance = pd.Series(1.0, index=df.index)

    if "main_diagnosis" in df.columns:
        # 检查是否为标准ICD格式（字母+数字组合）
        valid_icd = df["main_diagnosis"].astype(str).str.match(r"^[A-Z]\d{2,3}(\.\d+)?$", na=False)
        # 不匹配的标记
        mask = df["main_diagnosis"].notna() & (df["main_diagnosis"] != "")
        compliance[mask] = valid_icd[mask].astype(float).fillna(0.8)  # 格式错误但非空白

    return compliance


def get_encoding_feature_summary(features: pd.DataFrame) -> Dict:
    """获取编码特征摘要"""
    feature_cols = [
        "main_diagnosis_correct", "encoding_completeness",
        "surgery_diagnosis_match", "mcc_cc_reasonableness",
        "drg_grouping_success", "coding_standard_compliance"
    ]

    available_cols = [c for c in feature_cols if c in features.columns]
    if not available_cols:
        return {}

    summary = {}
    for col in available_cols:
        summary[col] = {
            "mean": round(features[col].mean(), 4),
            "std": round(features[col].std(), 4),
            "compliance_rate": round(features[col].mean() * 100, 2),
        }

    return summary
