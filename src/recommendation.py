"""整改建议生成模块"""
import pandas as pd
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)

# 各环节整改建议模板
ORDER_RECOMMENDATIONS = {
    "高码高靠": "建议核实主诊断选择，确保诊断与病历内容一致，避免升级编码",
    "低码低套": "建议完善主要诊断和手术操作编码，确保准确反映实际诊疗过程",
    "分解住院": "建议规范住院分解行为，确保同一次住院完成全部诊疗",
    "挂名住院": "建议核实患者身份和住院必要性，杜绝虚假住院",
    "过度医疗": "建议遵循临床路径和诊疗规范，合理使用检查和治疗项目",
    "材料违规": "建议规范高值耗材使用，确保耗材与手术操作匹配",
    "用药违规": "建议遵循合理用药原则，避免大处方和超适应症用药",
    "未知": "建议全面自查开单规范，确保诊断与医嘱一致性"
}

ENCODING_RECOMMENDATIONS = {
    "主诊断错误": "建议重新核对主诊断选择原则，确保主诊断与主要手术操作一致",
    "编码不完整": "建议完善所有诊断和手术操作的ICD编码填写",
    "DRG入组错误": "建议核对DRG分组规则，确保主诊断和手术操作编码准确",
    "MCC/CC漏填": "建议完善主要并发症和合并症的填报",
    "未知": "建议加强编码规范培训，提高编码准确率"
}

AUDIT_RECOMMENDATIONS = {
    "审核过严": "审核环节对部分病例的审核标准可能过严，建议与医保局沟通明确标准",
    "审核过宽": "审核环节需加强审核力度，确保费用合规性",
    "申诉不当": "建议加强申诉材料准备，提高申诉成功率",
    "未知": "建议定期与医保审核部门沟通，了解最新审核政策"
}


def generate_recommendations(
    attribution_df: pd.DataFrame,
    aggregation_results: Dict
) -> Dict[str, List[Dict]]:
    """
    基于归因结果生成整改建议

    Args:
        attribution_df: 含归因结果的数据框
        aggregation_results: 聚合结果

    Returns:
        Dict: 各维度整改建议
    """
    logger.info("生成整改建议...")

    recommendations = {}

    # 1. 科室级建议
    if "dept" in aggregation_results and len(aggregation_results["dept"]) > 0:
        recommendations["dept"] = _generate_dept_recommendations(
            attribution_df, aggregation_results["dept"]
        )

    # 2. 医生级建议（Top 10）
    if "doctor" in aggregation_results and len(aggregation_results["doctor"]) > 0:
        recommendations["doctor"] = _generate_doctor_recommendations(
            attribution_df, aggregation_results["doctor"]
        )

    # 3. 编码员级建议
    if "coder" in aggregation_results and len(aggregation_results["coder"]) > 0:
        recommendations["coder"] = _generate_coder_recommendations(
            attribution_df, aggregation_results["coder"]
        )

    # 4. 全局建议
    recommendations["overall"] = _generate_overall_recommendations(aggregation_results)

    logger.info(f"整改建议生成完成: {len(recommendations)} 个维度")
    return recommendations


def _generate_dept_recommendations(
    df: pd.DataFrame,
    dept_df: pd.DataFrame
) -> List[Dict]:
    """生成科室级整改建议"""
    suggestions = []

    for _, row in dept_df.iterrows():
        dept = row.get("dept", "未知科室")
        resp_idx = row.get("responsibility_index", 0.5)

        if resp_idx < 0.3:
            priority = "低"
            level = "green"
        elif resp_idx < 0.5:
            priority = "中"
            level = "yellow"
        else:
            priority = "高"
            level = "red"

        # 判断主要责任环节
        order_contrib = row.get("order_contribution_norm", 1/3)
        enc_contrib = row.get("encoding_contribution_norm", 1/3)
        audit_contrib = row.get("audit_contribution_norm", 1/3)

        main_issues = []
        if order_contrib > enc_contrib and order_contrib > audit_contrib:
            main_issues.append("医嘱环节")
            order_tips = ORDER_RECOMMENDATIONS.get(row.get("reject_type_detail", "未知"), ORDER_RECOMMENDATIONS["未知"])
            order_suggestion = order_tips
        else:
            order_suggestion = None

        if enc_contrib > order_contrib and enc_contrib > audit_contrib:
            main_issues.append("编码环节")
            enc_suggestion = "重点关注编码规范，主诊断选择和ICD编码准确性"
        else:
            enc_suggestion = None

        if audit_contrib > order_contrib and audit_contrib > enc_contrib:
            main_issues.append("审核环节")
            audit_suggestion = "建议与医保审核部门沟通确认审核标准"
        else:
            audit_suggestion = None

        suggestion_texts = [s for s in [order_suggestion, enc_suggestion, audit_suggestion] if s]
        suggestion_text = "；".join(suggestion_texts) if suggestion_texts else "建议全面自查各环节规范"

        suggestions.append({
            "dept": dept,
            "priority": priority,
            "level": level,
            "rejection_count": int(row.get("rejection_count", 0)),
            "total_reject_amount": round(row.get("total_reject_amount", 0), 2),
            "responsibility_index": round(resp_idx, 4),
            "main_issues": main_issues,
            "suggestion": suggestion_text
        })

    # 按责任指数排序
    suggestions.sort(key=lambda x: x["responsibility_index"], reverse=True)
    return suggestions[:20]  # 最多返回Top 20


def _generate_doctor_recommendations(
    df: pd.DataFrame,
    doctor_df: pd.DataFrame
) -> List[Dict]:
    """生成医生级整改建议（脱敏）"""
    suggestions = []

    for _, row in doctor_df.head(20).iterrows():  # Top 20
        doctor = row.get("doctor", "未知")
        dept = row.get("dept", "未知科室")
        resp_idx = row.get("responsibility_index", 0.5)

        if resp_idx < 0.3:
            priority = "低"
        elif resp_idx < 0.5:
            priority = "中"
        else:
            priority = "高"

        order_contrib = row.get("order_contribution_norm", 1/3)
        enc_contrib = row.get("encoding_contribution_norm", 1/3)

        main_issue = "医嘱环节" if order_contrib > enc_contrib else "编码环节"
        suggestion = ORDER_RECOMMENDATIONS["未知"] if main_issue == "医嘱环节" else ENCODING_RECOMMENDATIONS["未知"]

        suggestions.append({
            "doctor_code": doctor,  # 工号（脱敏处理）
            "dept": dept,
            "priority": priority,
            "rejection_count": int(row.get("rejection_count", 0)),
            "total_reject_amount": round(row.get("total_reject_amount", 0), 2),
            "responsibility_index": round(resp_idx, 4),
            "main_issue": main_issue,
            "suggestion": suggestion
        })

    suggestions.sort(key=lambda x: x["responsibility_index"], reverse=True)
    return suggestions


def _generate_coder_recommendations(
    df: pd.DataFrame,
    coder_df: pd.DataFrame
) -> List[Dict]:
    """生成编码员级整改建议"""
    suggestions = []

    for _, row in coder_df.iterrows():
        coder = row.get("coder", "未知")
        resp_idx = row.get("responsibility_index", 0.5)

        if resp_idx < 0.3:
            priority = "低"
        elif resp_idx < 0.5:
            priority = "中"
        else:
            priority = "高"

        enc_contrib = row.get("encoding_contribution_norm", 1/3)
        suggestion = ENCODING_RECOMMENDATIONS["未知"]

        suggestions.append({
            "coder": coder,
            "priority": priority,
            "rejection_count": int(row.get("rejection_count", 0)),
            "total_reject_amount": round(row.get("total_reject_amount", 0), 2),
            "responsibility_index": round(resp_idx, 4),
            "suggestion": suggestion
        })

    suggestions.sort(key=lambda x: x["responsibility_index"], reverse=True)
    return suggestions[:20]


def _generate_overall_recommendations(aggregation_results: Dict) -> List[Dict]:
    """生成全局整改建议"""
    overall = aggregation_results.get("overall")
    if overall is None or len(overall) == 0:
        return []

    row = overall.iloc[0]

    order_contrib = row.get("order_contribution_norm", 1/3)
    enc_contrib = row.get("encoding_contribution_norm", 1/3)
    audit_contrib = row.get("audit_contribution_norm", 1/3)

    suggestions = []

    # 医嘱环节建议
    if order_contrib > 0.4:
        suggestions.append({
            "category": "医嘱环节",
            "contribution": round(order_contrib, 4),
            "priority": "高",
            "suggestion": "医嘱环节是主要拒付原因，建议从诊断规范性、手术操作编码准确性入手加强临床培训"
        })
    elif order_contrib > 0.3:
        suggestions.append({
            "category": "医嘱环节",
            "contribution": round(order_contrib, 4),
            "priority": "中",
            "suggestion": "医嘱环节有一定贡献，建议定期自查开单规范性"
        })

    # 编码环节建议
    if enc_contrib > 0.4:
        suggestions.append({
            "category": "编码环节",
            "contribution": round(enc_contrib, 4),
            "priority": "高",
            "suggestion": "编码环节是主要拒付原因，建议加强编码员培训，完善主诊断选择规则，建立编码复核机制"
        })
    elif enc_contrib > 0.3:
        suggestions.append({
            "category": "编码环节",
            "contribution": round(enc_contrib, 4),
            "priority": "中",
            "suggestion": "编码环节有一定贡献，建议定期抽检编码质量"
        })

    # 审核环节建议
    if audit_contrib > 0.3:
        suggestions.append({
            "category": "审核环节",
            "contribution": round(audit_contrib, 4),
            "priority": "中",
            "suggestion": "审核环节贡献度较高，建议加强与医保审核部门的沟通，明确审核标准，减少因标准不一致导致的拒付"
        })

    return suggestions


def get_priority_sorted_recommendations(
    recommendations: Dict
) -> List[Dict]:
    """将所有建议按优先级排序"""
    all_recs = []

    for category, recs in recommendations.items():
        for rec in recs:
            rec["source"] = category
            all_recs.append(rec)

    # 按优先级排序：高 > 中 > 低
    priority_order = {"高": 0, "中": 1, "低": 2}
    all_recs.sort(key=lambda x: priority_order.get(x.get("priority", "中"), 1))

    return all_recs
