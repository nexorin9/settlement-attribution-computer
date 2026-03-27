"""数据加载模块 - 支持多种编码和格式"""
import pandas as pd
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# 字段映射配置：支持多种常见字段名变体
ORDER_FIELD_MAPPING = {
    "patient_id": ["patient_id", "patientId", "pid", "患者ID"],
    "visit_id": ["visit_id", "visitId", "vid", "就诊ID", "门诊ID", "住院ID"],
    "visit_date": ["visit_date", "visitDate", "date", "就诊日期", "日期"],
    "dept": ["dept", "dept_name", "deptName", "科室", "科室名称", "开单科室"],
    "doctor": ["doctor", "doctor_id", "doctorId", "doctor_name", "医生", "医生工号"],
    "diagnosis_main": ["diagnosis_main", "main_diagnosis", "mainDiagnosis", "主诊断", "主要诊断"],
    "diagnosis_icd": ["diagnosis_icd", "diagnosisIcd", "icd_code", "icd", "ICD编码"],
    "diagnosis_count": ["diagnosis_count", "diagnosisCount", "diag_count", "诊断数量"],
    "surgery_code": ["surgery_code", "surgeryCode", "手术编码"],
    "surgery_name": ["surgery_name", "surgeryName", "手术名称"],
    "order_amount": ["order_amount", "orderAmount", "amount", "金额", "医嘱金额", "费用"],
    "item_count": ["item_count", "itemCount", "计费项目数"],
}

ENCODING_FIELD_MAPPING = {
    "patient_id": ["patient_id", "patientId", "pid", "患者ID"],
    "visit_id": ["visit_id", "visitId", "vid", "就诊ID", "门诊ID", "住院ID"],
    "encoding_date": ["encoding_date", "encodingDate", "编码日期"],
    "coder": ["coder", "coder_id", "coderId", "编码员", "编码员工号"],
    "main_diagnosis": ["main_diagnosis", "diagnosis_main", "主诊断", "ICD编码"],
    "secondary_diagnoses": ["secondary_diagnoses", "secondaryDiagnoses", "其他诊断"],
    "surgery_code": ["surgery_code", "surgeryCode", "手术编码"],
    "mcc_flag": ["mcc_flag", "mccFlag", "mcc", "主要并发症"],
    "cc_flags": ["cc_flags", "ccFlags", "cc", "合并症"],
    "drg_code": ["drg_code", "drgCode", "DRG编码"],
    "drg_name": ["drg_name", "drgName", "DRG名称"],
}

AUDIT_FIELD_MAPPING = {
    "patient_id": ["patient_id", "patientId", "pid", "患者ID"],
    "visit_id": ["visit_id", "visitId", "vid", "就诊ID", "门诊ID", "住院ID"],
    "audit_date": ["audit_date", "auditDate", "审核日期"],
    "claim_amount": ["claim_amount", "claimAmount", "申报金额"],
    "paid_amount": ["paid_amount", "paidAmount", "实际支付", "支付金额"],
    "reject_amount": ["reject_amount", "rejectAmount", "拒付金额", "扣款金额"],
    "reject_reason": ["reject_reason", "rejectReason", "拒付原因", "原因代码"],
    "reject_type": ["reject_type", "rejectType", "拒付类型"],
    "appeal_result": ["appeal_result", "appealResult", "申诉结果"],
}


def _auto_detect_encoding(file_path: str) -> str:
    """自动检测文件编码"""
    encodings = ["utf-8", "gbk", "gb2312", "utf-8-sig"]
    for enc in encodings:
        try:
            with open(file_path, "r", encoding=enc) as f:
                f.read(1024)
            return enc
        except (UnicodeDecodeError, LookupError):
            continue
    return "utf-8"


def _detect_delimiter(file_path: str) -> str:
    """自动检测分隔符"""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            first_line = f.readline()
        if "," in first_line:
            return ","
        if "\t" in first_line:
            return "\t"
        if ";" in first_line:
            return ";"
        return ","
    except Exception:
        return ","


def _normalize_field_names(df: pd.DataFrame, field_mapping: Dict[str, List[str]]) -> pd.DataFrame:
    """将原始字段名标准化"""
    rename_map = {}
    for std_name, var_names in field_mapping.items():
        for col in df.columns:
            if col in var_names and col not in rename_map.values():
                rename_map[col] = std_name
                break
    df = df.rename(columns=rename_map)
    return df


def _validate_required_fields(df: pd.DataFrame, required_fields: List[str]) -> Tuple[bool, List[str]]:
    """检查必填字段"""
    missing = [f for f in required_fields if f not in df.columns]
    return len(missing) == 0, missing


def load_orders(file_path: str) -> pd.DataFrame:
    """加载医嘱数据"""
    logger.info(f"加载医嘱数据: {file_path}")
    enc = _auto_detect_encoding(file_path)
    delim = _detect_delimiter(file_path)
    df = pd.read_csv(file_path, encoding=enc, delimiter=delim)
    df = _normalize_field_names(df, ORDER_FIELD_MAPPING)

    required = ["patient_id", "visit_id", "visit_date"]
    valid, missing = _validate_required_fields(df, required)
    if not valid:
        raise ValueError(f"医嘱数据缺少必填字段: {missing}")

    # 字段类型转换
    if "visit_date" in df.columns:
        df["visit_date"] = pd.to_datetime(df["visit_date"], errors="coerce")
    if "order_amount" in df.columns:
        df["order_amount"] = pd.to_numeric(df["order_amount"], errors="coerce").fillna(0)

    logger.info(f"医嘱数据加载完成: {len(df)} 条记录")
    return df


def load_encodings(file_path: str) -> pd.DataFrame:
    """加载编码记录"""
    logger.info(f"加载编码记录: {file_path}")
    enc = _auto_detect_encoding(file_path)
    delim = _detect_delimiter(file_path)
    df = pd.read_csv(file_path, encoding=enc, delimiter=delim)
    df = _normalize_field_names(df, ENCODING_FIELD_MAPPING)

    required = ["patient_id", "visit_id"]
    valid, missing = _validate_required_fields(df, required)
    if not valid:
        raise ValueError(f"编码记录缺少必填字段: {missing}")

    if "encoding_date" in df.columns:
        df["encoding_date"] = pd.to_datetime(df["encoding_date"], errors="coerce")

    logger.info(f"编码记录加载完成: {len(df)} 条记录")
    return df


def load_audit_results(file_path: str) -> pd.DataFrame:
    """加载医保审核结果"""
    logger.info(f"加载医保审核结果: {file_path}")
    enc = _auto_detect_encoding(file_path)
    delim = _detect_delimiter(file_path)
    df = pd.read_csv(file_path, encoding=enc, delimiter=delim)
    df = _normalize_field_names(df, AUDIT_FIELD_MAPPING)

    required = ["patient_id", "visit_id"]
    valid, missing = _validate_required_fields(df, required)
    if not valid:
        raise ValueError(f"审核结果缺少必填字段: {missing}")

    if "audit_date" in df.columns:
        df["audit_date"] = pd.to_datetime(df["audit_date"], errors="coerce")
    if "reject_amount" in df.columns:
        df["reject_amount"] = pd.to_numeric(df["reject_amount"], errors="coerce").fillna(0)
    if "claim_amount" in df.columns:
        df["claim_amount"] = pd.to_numeric(df["claim_amount"], errors="coerce").fillna(0)
    if "paid_amount" in df.columns:
        df["paid_amount"] = pd.to_numeric(df["paid_amount"], errors="coerce").fillna(0)

    logger.info(f"审核结果加载完成: {len(df)} 条记录")
    return df


def generate_data_quality_report(dfs: Dict[str, pd.DataFrame]) -> Dict:
    """生成数据质量报告"""
    report = {}
    for name, df in dfs.items():
        report[name] = {
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "missing_fields": {col: int(df[col].isna().sum()) for col in df.columns},
            "missing_rate": {col: round(df[col].isna().mean() * 100, 2) for col in df.columns},
        }
    return report
