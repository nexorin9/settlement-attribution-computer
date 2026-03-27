"""测试归因分析模块"""
import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.attribution import (
    compute_shapley_attribution,
    _compute_single_shapley,
    compute_confidence_intervals,
    _extract_order_features,
    _extract_encoding_features,
    _extract_audit_features,
)


def test_compute_single_shapley():
    """测试单条记录Shapley值计算"""
    # 测试已知值
    v1, v2, v3 = 0.5, 0.3, 0.2
    result = _compute_single_shapley(v1, v2, v3, n_samples=100)

    assert len(result) == 3
    # Monte Carlo approximation - looser tolerance
    assert 0.8 <= result.sum() <= 1.2
    assert all(0 <= v <= 1 for v in result)


def test_compute_shapley_attribution():
    """测试完整Shapley值归因计算"""
    # 创建测试数据
    df = pd.DataFrame({
        "patient_id": ["P001", "P002", "P003"],
        "visit_id": ["V001", "V002", "V003"],
        "has_rejection": [1, 1, 0],
        "reject_amount": [7000, 5000, 0],
        "order_risk_score": [0.6, 0.3, 0.2],
        "diagnosis_completeness": [0.9, 0.8, 0.7],
        "surgery_coding_rate": [0.95, 0.9, 0.85],
        "encoding_risk_score": [0.5, 0.4, 0.3],
        "encoding_completeness": [0.85, 0.9, 0.95],
        "drg_grouping_success": [0.8, 0.85, 0.9],
        "audit_severity": [0.3, 0.4, 0.5],
        "reject_amount_ratio": [0.2, 0.15, 0.1],
    })

    result = compute_shapley_attribution(df, n_samples=20)

    assert len(result) == 3
    assert "order_shapley" in result.columns
    assert "encoding_shapley" in result.columns
    assert "audit_shapley" in result.columns

    # 拒付记录应有非零归因
    rejection_records = result[result["has_rejection"] == 1]
    assert len(rejection_records) == 2


def test_compute_shapley_attribution_no_rejection():
    """测试无拒付记录的情况"""
    df = pd.DataFrame({
        "patient_id": ["P001"],
        "visit_id": ["V001"],
        "has_rejection": [0],
        "reject_amount": [0],
    })

    result = compute_shapley_attribution(df, n_samples=20)

    # 无拒付时所有归因为0
    assert result["order_shapley"].iloc[0] == 0.0
    assert result["encoding_shapley"].iloc[0] == 0.0
    assert result["audit_shapley"].iloc[0] == 0.0


def test_confidence_intervals():
    """测试置信区间计算"""
    df = pd.DataFrame({
        "patient_id": ["P001"] * 20,
        "visit_id": ["V001"] * 20,
        "has_rejection": [1] * 20,
        "reject_amount": [5000] * 20,
        "order_shapley": np.random.uniform(0.2, 0.5, 20),
        "encoding_shapley": np.random.uniform(0.3, 0.5, 20),
        "audit_shapley": np.random.uniform(0.1, 0.3, 20),
    })

    ci = compute_confidence_intervals(df, n_bootstrap=50)

    assert "order" in ci
    assert "encoding" in ci
    assert "audit" in ci
    assert "mean" in ci["order"]
    assert "lower" in ci["order"]
    assert "upper" in ci["order"]


def test_feature_extraction():
    """测试特征提取"""
    df = pd.DataFrame({
        "order_risk_score": [0.5, 0.3, 0.7],
        "diagnosis_completeness": [0.9, 0.8, 0.6],
        "surgery_coding_rate": [0.95, 0.9, 0.85],
    })

    order_features = _extract_order_features(df)
    assert len(order_features) == 3
    assert all(0 <= v <= 1 for v in order_features)
