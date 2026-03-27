"""测试聚合模块"""
import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.aggregation import (
    aggregate_by_dimension,
    _aggregate_by_dept,
    _aggregate_by_doctor,
    _aggregate_overall,
)


def test_aggregate_by_dept():
    """测试科室聚合"""
    df = pd.DataFrame({
        "dept": ["心内科", "骨科", "心内科", "骨科", "心内科"],
        "reject_amount": [7000, 3000, 5000, 2000, 6000],
        "has_rejection": [1, 1, 1, 1, 1],
        "order_shapley": [0.35, 0.3, 0.4, 0.25, 0.38],
        "encoding_shapley": [0.45, 0.5, 0.4, 0.55, 0.42],
        "audit_shapley": [0.2, 0.2, 0.2, 0.2, 0.2],
    })

    result = _aggregate_by_dept(df)

    assert len(result) == 2
    assert "responsibility_index" in result.columns
    assert "order_contribution_norm" in result.columns
    assert set(result["dept"].tolist()) == {"心内科", "骨科"}


def test_aggregate_by_doctor():
    """测试医生聚合"""
    df = pd.DataFrame({
        "doctor": ["D001", "D002", "D001", "D002"],
        "dept": ["心内科", "骨科", "心内科", "骨科"],
        "reject_amount": [7000, 3000, 5000, 2000],
        "has_rejection": [1, 1, 1, 1],
        "order_shapley": [0.35, 0.3, 0.4, 0.25],
        "encoding_shapley": [0.45, 0.5, 0.4, 0.55],
        "audit_shapley": [0.2, 0.2, 0.2, 0.2],
    })

    result = _aggregate_by_doctor(df)

    assert len(result) == 2
    assert "responsibility_index" in result.columns


def test_aggregate_overall():
    """测试全局汇总"""
    df = pd.DataFrame({
        "reject_amount": [7000, 3000, 5000],
        "has_rejection": [1, 1, 1],
        "order_shapley": [0.35, 0.3, 0.4],
        "encoding_shapley": [0.45, 0.5, 0.4],
        "audit_shapley": [0.2, 0.2, 0.2],
    })

    result = _aggregate_overall(df)

    assert len(result) == 1
    assert result["total_reject_amount"].iloc[0] == 15000
    assert "order_contribution_norm" in result.columns


def test_aggregate_by_dimension_all():
    """测试全维度聚合"""
    df = pd.DataFrame({
        "dept": ["心内科", "骨科"],
        "doctor": ["D001", "D002"],
        "coder": ["C001", "C002"],
        "reject_amount": [7000, 3000],
        "has_rejection": [1, 1],
        "order_shapley": [0.35, 0.3],
        "encoding_shapley": [0.45, 0.5],
        "audit_shapley": [0.2, 0.2],
    })

    results = aggregate_by_dimension(df, dimension="all")

    assert "dept" in results
    assert "doctor" in results
    assert "overall" in results
    assert len(results["dept"]) == 2


def test_aggregate_by_dimension_no_rejection():
    """测试无拒付记录时的聚合"""
    df = pd.DataFrame({
        "dept": ["心内科"],
        "reject_amount": [0],
        "has_rejection": [0],
        "order_shapley": [0.0],
        "encoding_shapley": [0.0],
        "audit_shapley": [0.0],
    })

    results = aggregate_by_dimension(df, dimension="all")
    # 无拒付时应返回空字典或不含聚合数据
    assert isinstance(results, dict)
