"""测试数据加载模块"""
import pytest
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.data_loader import (
    load_orders, load_encodings, load_audit_results,
    _auto_detect_encoding, _normalize_field_names, _validate_required_fields
)


def test_auto_detect_encoding():
    """测试编码自动检测"""
    # 测试函数存在
    assert callable(_auto_detect_encoding)


def test_normalize_field_names():
    """测试字段名标准化"""
    df = pd.DataFrame({
        "patientId": ["P001"],
        "visitId": ["V001"],
        "科室": ["心内科"]
    })

    mapping = {
        "patient_id": ["patientId"],
        "visit_id": ["visitId"],
    }

    result = _normalize_field_names(df, mapping)
    assert "patient_id" in result.columns
    assert "visit_id" in result.columns
    assert "patientId" not in result.columns


def test_validate_required_fields():
    """测试必填字段验证"""
    df = pd.DataFrame({
        "patient_id": ["P001"],
        "visit_id": ["V001"],
    })

    valid, missing = _validate_required_fields(df, ["patient_id", "visit_id"])
    assert valid is True
    assert missing == []

    valid, missing = _validate_required_fields(df, ["patient_id", "missing_field"])
    assert valid is False
    assert "missing_field" in missing


def test_load_orders():
    """测试加载医嘱数据"""
    data_dir = Path(__file__).parent.parent / "data"
    orders_file = data_dir / "sample_orders.csv"

    df = load_orders(str(orders_file))
    assert len(df) > 0
    assert "patient_id" in df.columns
    assert "visit_id" in df.columns
    assert "order_amount" in df.columns


def test_load_encodings():
    """测试加载编码记录"""
    data_dir = Path(__file__).parent.parent / "data"
    enc_file = data_dir / "sample_encodings.csv"

    df = load_encodings(str(enc_file))
    assert len(df) > 0
    assert "patient_id" in df.columns
    assert "visit_id" in df.columns


def test_load_audit_results():
    """测试加载审核结果"""
    data_dir = Path(__file__).parent.parent / "data"
    audit_file = data_dir / "sample_audit_results.csv"

    df = load_audit_results(str(audit_file))
    assert len(df) > 0
    assert "patient_id" in df.columns
    assert "reject_amount" in df.columns


def test_load_nonexistent_file():
    """测试加载不存在的文件"""
    with pytest.raises(FileNotFoundError):
        load_orders("nonexistent.csv")
