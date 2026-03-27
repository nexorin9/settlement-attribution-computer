"""测试整改建议生成模块"""
import pytest
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.recommendation import (
    generate_recommendations,
    _generate_dept_recommendations,
    _generate_overall_recommendations,
    get_priority_sorted_recommendations,
)


def test_generate_dept_recommendations():
    """测试科室级建议生成"""
    dept_df = pd.DataFrame({
        "dept": ["心内科", "骨科", "消化内科"],
        "responsibility_index": [0.65, 0.45, 0.25],
        "rejection_count": [30, 15, 5],
        "total_reject_amount": [210000, 45000, 10000],
        "order_contribution_norm": [0.4, 0.3, 0.2],
        "encoding_contribution_norm": [0.5, 0.5, 0.6],
        "audit_contribution_norm": [0.1, 0.2, 0.2],
        "reject_type_detail": ["高码高靠", "分解住院", "过度医疗"],
    })

    attribution_df = pd.DataFrame()

    suggestions = _generate_dept_recommendations(attribution_df, dept_df)

    assert len(suggestions) == 3
    assert suggestions[0]["dept"] == "心内科"
    assert suggestions[0]["priority"] == "高"
    assert suggestions[1]["dept"] == "骨科"
    assert suggestions[1]["priority"] == "中"


def test_generate_overall_recommendations():
    """测试全局建议生成"""
    aggregation_results = {
        "overall": pd.DataFrame({
            "total_reject_amount": [300000],
            "total_cases": [100],
            "rejection_rate": [30],
            "order_contribution_norm": [0.35],
            "encoding_contribution_norm": [0.50],
            "audit_contribution_norm": [0.15],
        })
    }

    suggestions = _generate_overall_recommendations(aggregation_results)

    # 编码环节贡献最高，应有编码相关建议
    assert len(suggestions) > 0


def test_get_priority_sorted_recommendations():
    """测试按优先级排序"""
    recommendations = {
        "dept": [
            {"dept": "骨科", "priority": "低", "suggestion": "test1"},
            {"dept": "心内科", "priority": "高", "suggestion": "test2"},
            {"dept": "消化内科", "priority": "中", "suggestion": "test3"},
        ],
        "overall": [
            {"priority": "高", "suggestion": "test4"},
        ]
    }

    sorted_recs = get_priority_sorted_recommendations(recommendations)

    assert len(sorted_recs) == 4
    assert sorted_recs[0]["priority"] == "高"
