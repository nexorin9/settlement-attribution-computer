"""JSON结构化输出模块"""
import json
import pandas as pd
import logging
from pathlib import Path
from typing import Dict, List

logger = logging.getLogger(__name__)


def export_to_json(
    attribution_df: pd.DataFrame,
    aggregation_results: Dict,
    recommendations: Dict,
    confidence_intervals: Dict,
    output_dir: str
) -> Dict[str, str]:
    """
    导出归因结果为JSON格式

    Args:
        attribution_df: 归因结果数据框
        aggregation_results: 聚合结果
        recommendations: 整改建议
        confidence_intervals: 置信区间
        output_dir: 输出目录

    Returns:
        Dict: 输出文件路径
    """
    logger.info(f"导出JSON结果: {output_dir}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_files = {}

    # 1. 导出汇总信息
    summary_file = _export_summary(
        attribution_df, aggregation_results, confidence_intervals, output_dir
    )
    output_files["summary"] = summary_file

    # 2. 导出归因明细
    detail_file = _export_attribution_details(attribution_df, output_dir)
    output_files["attribution_details"] = detail_file

    # 3. 导出科室排行榜
    dept_file = _export_dept_ranking(aggregation_results, output_dir)
    output_files["dept_ranking"] = dept_file

    # 4. 导出医生排行榜（脱敏）
    doctor_file = _export_doctor_ranking(aggregation_results, output_dir)
    output_files["doctor_ranking"] = doctor_file

    # 5. 导出编码员排行榜
    coder_file = _export_coder_ranking(aggregation_results, output_dir)
    output_files["coder_ranking"] = coder_file

    # 6. 导出整改建议
    rec_file = _export_recommendations(recommendations, output_dir)
    output_files["recommendations"] = rec_file

    logger.info(f"JSON导出完成: {list(output_files.keys())}")
    return output_files


def _export_summary(
    df: pd.DataFrame,
    aggregation_results: Dict,
    confidence_intervals: Dict,
    output_dir: str
) -> str:
    """导出汇总信息"""
    rejection_df = df[df["has_rejection"] == 1]
    overall = aggregation_results.get("overall")

    if overall is not None and len(overall) > 0:
        row = overall.iloc[0]
        summary = {
            "total_rejections": int(rejection_df["has_rejection"].sum()) if len(rejection_df) > 0 else 0,
            "total_reject_amount": round(float(row.get("total_reject_amount", 0)), 2),
            "total_cases": int(row.get("total_cases", len(df))),
            "rejection_rate": round(float(row.get("rejection_rate", 0)), 2),
            "order_contribution": round(float(row.get("order_contribution", 0)), 4),
            "encoding_contribution": round(float(row.get("encoding_contribution", 0)), 4),
            "audit_contribution": round(float(row.get("audit_contribution", 0)), 4),
            "order_contribution_norm": round(float(row.get("order_contribution_norm", 1/3)), 4),
            "encoding_contribution_norm": round(float(row.get("encoding_contribution_norm", 1/3)), 4),
            "audit_contribution_norm": round(float(row.get("audit_contribution_norm", 1/3)), 4),
        }
    else:
        summary = {
            "total_rejections": 0,
            "total_reject_amount": 0,
            "total_cases": len(df),
            "rejection_rate": 0,
            "order_contribution_norm": 0.33,
            "encoding_contribution_norm": 0.33,
            "audit_contribution_norm": 0.33,
        }

    if confidence_intervals:
        summary["confidence_intervals"] = confidence_intervals

    output_path = f"{output_dir}/summary.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return output_path


def _export_attribution_details(df: pd.DataFrame, output_dir: str) -> str:
    """导出归因明细"""
    rejection_df = df[df["has_rejection"] == 1].copy()

    # 选择关键列
    key_cols = [
        "patient_id", "visit_id", "dept", "doctor",
        "reject_amount", "reject_type_detail",
        "order_shapley", "encoding_shapley", "audit_shapley"
    ]
    available_cols = [c for c in key_cols if c in rejection_df.columns]

    details = []
    for _, row in rejection_df.iterrows():
        record = {}
        for col in available_cols:
            val = row.get(col)
            if pd.isna(val):
                val = None
            elif isinstance(val, pd.Timestamp):
                val = str(val)
            else:
                val = val
            record[col] = val
        details.append(record)

    output_path = f"{output_dir}/attribution_details.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(details, f, ensure_ascii=False, indent=2)

    return output_path


def _export_dept_ranking(aggregation_results: Dict, output_dir: str) -> str:
    """导出科室排行榜"""
    dept_df = aggregation_results.get("dept")
    if dept_df is None or len(dept_df) == 0:
        ranking = []
    else:
        ranking = dept_df.to_dict("records")

    output_path = f"{output_dir}/dept_ranking.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(ranking, f, ensure_ascii=False, indent=2, default=str)

    return output_path


def _export_doctor_ranking(aggregation_results: Dict, output_dir: str) -> str:
    """导出医生排行榜（脱敏：只保留工号和统计值）"""
    doctor_df = aggregation_results.get("doctor")
    if doctor_df is None or len(doctor_df) == 0:
        ranking = []
    else:
        # 脱敏：只保留必要字段
        ranking = []
        for _, row in doctor_df.iterrows():
            record = {
                "doctor_code": str(row.get("doctor", "")),
                "dept": str(row.get("dept", "")),
                "total_reject_amount": round(float(row.get("total_reject_amount", 0)), 2),
                "rejection_count": int(row.get("rejection_count", 0)),
                "avg_reject_amount": round(float(row.get("avg_reject_amount", 0)), 2),
                "order_contribution_norm": round(float(row.get("order_contribution_norm", 1/3)), 4),
                "encoding_contribution_norm": round(float(row.get("encoding_contribution_norm", 1/3)), 4),
                "audit_contribution_norm": round(float(row.get("audit_contribution_norm", 1/3)), 4),
                "responsibility_index": round(float(row.get("responsibility_index", 0)), 4),
            }
            ranking.append(record)

    output_path = f"{output_dir}/doctor_ranking.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(ranking, f, ensure_ascii=False, indent=2)

    return output_path


def _export_coder_ranking(aggregation_results: Dict, output_dir: str) -> str:
    """导出编码员排行榜"""
    coder_df = aggregation_results.get("coder")
    if coder_df is None or len(coder_df) == 0:
        ranking = []
    else:
        ranking = coder_df.to_dict("records")

    output_path = f"{output_dir}/coder_ranking.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(ranking, f, ensure_ascii=False, indent=2, default=str)

    return output_path


def _export_recommendations(recommendations: Dict, output_dir: str) -> str:
    """导出整改建议"""
    # 整合所有维度的建议
    all_recs = []
    for category, recs in recommendations.items():
        for rec in recs:
            rec_copy = rec.copy()
            rec_copy["source_dimension"] = category
            all_recs.append(rec_copy)

    # 按优先级排序
    priority_order = {"高": 0, "中": 1, "低": 2}
    all_recs.sort(key=lambda x: priority_order.get(x.get("priority", "中"), 1))

    output_path = f"{output_dir}/recommendations.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_recs, f, ensure_ascii=False, indent=2, default=str)

    return output_path
