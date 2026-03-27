"""HTML可视化报告生成模块"""
import pandas as pd
import logging
from pathlib import Path
from typing import Dict, List, Optional
from jinja2 import Template

logger = logging.getLogger(__name__)


def generate_html_report(
    attribution_df: pd.DataFrame,
    aggregation_results: Dict,
    recommendations: Dict,
    confidence_intervals: Dict,
    output_path: str
) -> str:
    """
    生成HTML可视化报告

    Args:
        attribution_df: 归因结果数据框
        aggregation_results: 聚合结果
        recommendations: 整改建议
        confidence_intervals: 置信区间
        output_path: 输出文件路径

    Returns:
        str: 输出文件路径
    """
    logger.info(f"生成HTML报告: {output_path}")

    rejection_df = attribution_df[attribution_df["has_rejection"] == 1].copy()

    # 准备图表数据
    chart_data = _prepare_chart_data(rejection_df, aggregation_results)

    # 准备摘要数据
    summary = _prepare_summary(rejection_df, aggregation_results, confidence_intervals)

    # 准备排行榜数据
    rankings = _prepare_rankings(aggregation_results)

    # 准备整改建议数据
    recs = _prepare_recommendations(recommendations)

    # HTML模板
    html_content = _render_html_template(
        summary=summary,
        chart_data=chart_data,
        rankings=rankings,
        recommendations=recs
    )

    # 写入文件
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    logger.info(f"HTML报告生成完成: {output_path}")
    return output_path


def _prepare_chart_data(
    rejection_df: pd.DataFrame,
    aggregation_results: Dict
) -> Dict:
    """准备图表数据"""
    chart_data = {}

    # 1. 三环节贡献均值（饼图）
    if len(rejection_df) > 0:
        order_mean = rejection_df["order_shapley"].mean()
        enc_mean = rejection_df["encoding_shapley"].mean()
        audit_mean = rejection_df["audit_shapley"].mean()
    else:
        order_mean = enc_mean = audit_mean = 1/3

    total = order_mean + enc_mean + audit_mean
    chart_data["pie_data"] = {
        "labels": ["医嘱环节", "编码环节", "审核环节"],
        "values": [
            round(order_mean / total * 100, 1),
            round(enc_mean / total * 100, 1),
            round(audit_mean / total * 100, 1)
        ]
    }

    # 2. 科室贡献柱状图
    dept_df = aggregation_results.get("dept")
    if dept_df is not None and len(dept_df) > 0:
        chart_data["dept_bar"] = {
            "labels": dept_df["dept"].head(10).tolist(),
            "order_vals": dept_df["order_contribution_norm"].head(10).tolist(),
            "enc_vals": dept_df["encoding_contribution_norm"].head(10).tolist(),
            "audit_vals": dept_df["audit_contribution_norm"].head(10).tolist(),
        }
    else:
        chart_data["dept_bar"] = {"labels": [], "order_vals": [], "enc_vals": [], "audit_vals": []}

    # 3. 拒付类型分布
    type_df = aggregation_results.get("reject_type")
    if type_df is not None and len(type_df) > 0:
        chart_data["reject_type"] = {
            "labels": type_df["reject_type_detail"].tolist(),
            "amounts": type_df["total_reject_amount"].tolist(),
            "counts": type_df["rejection_count"].tolist(),
        }
    else:
        chart_data["reject_type"] = {"labels": [], "amounts": [], "counts": []}

    # 4. 热力图数据（科室×拒付类型）
    if dept_df is not None and type_df is not None:
        heatmap_data = _generate_heatmap_data(rejection_df, dept_df)
        chart_data["heatmap"] = heatmap_data
    else:
        chart_data["heatmap"] = {"depts": [], "types": [], "values": []}

    return chart_data


def _generate_heatmap_data(
    rejection_df: pd.DataFrame,
    dept_df: pd.DataFrame
) -> Dict:
    """生成热力图数据"""
    if "reject_type_detail" not in rejection_df.columns or "dept" not in rejection_df.columns:
        return {"depts": [], "types": [], "values": []}

    depts = dept_df["dept"].head(8).tolist()
    types = rejection_df["reject_type_detail"].dropna().unique().tolist()[:6]

    values = []
    for dept in depts:
        row = []
        for rtype in types:
            count = len(rejection_df[
                (rejection_df["dept"] == dept) &
                (rejection_df["reject_type_detail"] == rtype)
            ])
            row.append(count)
        values.append(row)

    return {
        "depts": depts,
        "types": types,
        "values": values
    }


def _prepare_summary(
    rejection_df: pd.DataFrame,
    aggregation_results: Dict,
    confidence_intervals: Dict
) -> Dict:
    """准备摘要数据"""
    overall = aggregation_results.get("overall")
    if overall is None or len(overall) == 0:
        overall_data = {
            "total_reject_amount": 0,
            "total_cases": len(rejection_df),
            "rejection_rate": 0,
            "order_contribution_norm": 0.33,
            "encoding_contribution_norm": 0.33,
            "audit_contribution_norm": 0.33,
        }
    else:
        row = overall.iloc[0]
        overall_data = {
            "total_reject_amount": round(row.get("total_reject_amount", 0), 2),
            "total_cases": int(row.get("total_cases", len(rejection_df))),
            "rejection_rate": round(row.get("rejection_rate", 0), 2),
            "order_contribution_norm": round(row.get("order_contribution_norm", 1/3), 4),
            "encoding_contribution_norm": round(row.get("encoding_contribution_norm", 1/3), 4),
            "audit_contribution_norm": round(row.get("audit_contribution_norm", 1/3), 4),
        }

    # 添加置信区间
    if confidence_intervals:
        overall_data["ci"] = confidence_intervals

    return overall_data


def _prepare_rankings(aggregation_results: Dict) -> Dict:
    """准备排行榜数据"""
    rankings = {}

    for dim in ["dept", "doctor", "coder", "reject_type"]:
        df = aggregation_results.get(dim)
        if df is not None and len(df) > 0:
            rankings[dim] = df.head(10).to_dict("records")
        else:
            rankings[dim] = []

    return rankings


def _prepare_recommendations(recommendations: Dict) -> List[Dict]:
    """准备整改建议数据"""
    all_recs = []
    for category, recs in recommendations.items():
        for rec in recs:
            rec_copy = rec.copy()
            rec_copy["category"] = category
            all_recs.append(rec_copy)

    # 按优先级排序
    priority_order = {"高": 0, "中": 1, "低": 2}
    all_recs.sort(key=lambda x: priority_order.get(x.get("priority", "中"), 1))

    return all_recs[:15]


def _render_html_template(
    summary: Dict,
    chart_data: Dict,
    rankings: Dict,
    recommendations: List[Dict]
) -> str:
    """渲染HTML模板"""
    template_str = _get_html_template()

    # 构建ECharts配置
    pie_option = _build_pie_option(chart_data["pie_data"])
    dept_bar_option = _build_dept_bar_option(chart_data["dept_bar"])
    type_bar_option = _build_type_bar_option(chart_data["reject_type"])

    template = Template(template_str)

    return template.render(
        summary=summary,
        pie_option=pie_option,
        dept_bar_option=dept_bar_option,
        type_bar_option=type_bar_option,
        rankings=rankings,
        recommendations=recommendations,
        chart_data=chart_data,
    )


def _build_pie_option(pie_data: Dict) -> str:
    """构建饼图ECharts配置"""
    import json
    option = {
        "tooltip": {"trigger": "item", "formatter": "{b}: {c}%"},
        "legend": {"orient": "vertical", "left": "left"},
        "series": [{
            "name": "贡献占比",
            "type": "pie",
            "radius": ["40%", "70%"],
            "avoidLabelOverlap": False,
            "itemStyle": {
                "borderRadius": 10,
                "borderColor": "#fff",
                "borderWidth": 2
            },
            "label": {"show": True, "formatter": "{b}: {d}%"},
            "data": [
                {"value": pie_data["values"][0], "name": "医嘱环节", "itemStyle": {"color": "#5470c6"}},
                {"value": pie_data["values"][1], "name": "编码环节", "itemStyle": {"color": "#91cc75"}},
                {"value": pie_data["values"][2], "name": "审核环节", "itemStyle": {"color": "#fac858"}},
            ]
        }]
    }
    return json.dumps(option, ensure_ascii=False)


def _build_dept_bar_option(bar_data: Dict) -> str:
    """构建科室柱状图ECharts配置"""
    import json
    option = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"data": ["医嘱环节", "编码环节", "审核环节"]},
        "grid": {"left": "3%", "right": "4%", "bottom": "3%", "containLabel": True},
        "xAxis": {"type": "value"},
        "yAxis": {"type": "category", "data": bar_data.get("labels", [])},
        "series": [
            {
                "name": "医嘱环节",
                "type": "bar",
                "stack": "total",
                "data": bar_data.get("order_vals", []),
                "itemStyle": {"color": "#5470c6"}
            },
            {
                "name": "编码环节",
                "type": "bar",
                "stack": "total",
                "data": bar_data.get("enc_vals", []),
                "itemStyle": {"color": "#91cc75"}
            },
            {
                "name": "审核环节",
                "type": "bar",
                "stack": "total",
                "data": bar_data.get("audit_vals", []),
                "itemStyle": {"color": "#fac858"}
            }
        ]
    }
    return json.dumps(option, ensure_ascii=False)


def _build_type_bar_option(type_data: Dict) -> str:
    """构建拒付类型柱状图ECharts配置"""
    import json
    option = {
        "tooltip": {"trigger": "axis"},
        "legend": {"data": ["拒付金额", "拒付笔数"]},
        "grid": {"left": "3%", "right": "4%", "bottom": "3%", "containLabel": True},
        "xAxis": {"type": "category", "data": type_data.get("labels", [])},
        "yAxis": [
            {"type": "value", "name": "金额(元)"},
            {"type": "value", "name": "笔数"}
        ],
        "series": [
            {
                "name": "拒付金额",
                "type": "bar",
                "data": type_data.get("amounts", []),
                "itemStyle": {"color": "#ee6666"}
            },
            {
                "name": "拒付笔数",
                "type": "bar",
                "yAxisIndex": 1,
                "data": type_data.get("counts", []),
                "itemStyle": {"color": "#73c0de"}
            }
        ]
    }
    return json.dumps(option, ensure_ascii=False)


def _get_html_template() -> str:
    """获取HTML模板"""
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>医保拒付责任归属报告</title>
    <script src="https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; background: #f5f7fa; color: #333; }
        .container { max-width: 1400px; margin: 0 auto; padding: 20px; }
        .header { background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); color: white; padding: 30px; border-radius: 12px; margin-bottom: 20px; }
        .header h1 { font-size: 28px; margin-bottom: 10px; }
        .header p { opacity: 0.8; font-size: 14px; }
        .summary-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin-bottom: 20px; }
        .card { background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }
        .card h3 { font-size: 13px; color: #888; text-transform: uppercase; margin-bottom: 8px; }
        .card .value { font-size: 26px; font-weight: bold; color: #1a1a2e; }
        .card .sub { font-size: 12px; color: #888; margin-top: 4px; }
        .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 20px; }
        .grid-1 { display: grid; grid-template-columns: 1fr; gap: 20px; margin-bottom: 20px; }
        .panel { background: white; border-radius: 10px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }
        .panel h2 { font-size: 18px; margin-bottom: 15px; padding-bottom: 10px; border-bottom: 2px solid #f0f0f0; }
        .chart { width: 100%; height: 350px; }
        .chart-wide { width: 100%; height: 400px; }
        table { width: 100%; border-collapse: collapse; }
        th { background: #f8f9fa; padding: 10px 8px; text-align: left; font-size: 12px; color: #666; border-bottom: 2px solid #eee; }
        td { padding: 10px 8px; font-size: 13px; border-bottom: 1px solid #f0f0f0; }
        tr:hover { background: #f8f9fa; }
        .badge { display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 11px; font-weight: bold; }
        .badge-red { background: #ffe0e0; color: #d00; }
        .badge-yellow { background: #fff3cd; color: #856404; }
        .badge-green { background: #d4edda; color: #155724; }
        .contrib-bar { display: flex; height: 8px; border-radius: 4px; overflow: hidden; margin-top: 6px; }
        .contrib-order { background: #5470c6; }
        .contrib-enc { background: #91cc75; }
        .contrib-audit { background: #fac858; }
        .recommendation { background: #f8f9fa; padding: 12px; border-radius: 8px; margin-bottom: 10px; border-left: 4px solid #ddd; }
        .recommendation.high { border-left-color: #d00; }
        .recommendation.medium { border-left-color: #f0ad4e; }
        .recommendation.low { border-left-color: #28a745; }
        .rec-priority { font-size: 11px; font-weight: bold; margin-bottom: 4px; }
        .rec-text { font-size: 13px; color: #555; }
        .ci-info { font-size: 11px; color: #888; margin-top: 4px; }
        @media (max-width: 768px) { .grid-2 { grid-template-columns: 1fr; } }
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>🏥 医保拒付责任归属贡献指数报告</h1>
        <p>生成时间: """ + str(pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')) + """ | 基于 Shapley 值归因分析</p>
    </div>

    <div class="summary-cards">
        <div class="card">
            <h3>总拒付金额</h3>
            <div class="value">¥{{ "%.0f"|format(summary.total_reject_amount) }}</div>
            <div class="sub">共 {{ summary.total_cases }} 笔结算</div>
        </div>
        <div class="card">
            <h3>拒付笔数</h3>
            <div class="value">{{ summary.rejection_rate }}%</div>
            <div class="sub">拒付率</div>
        </div>
        <div class="card">
            <h3>医嘱环节贡献</h3>
            <div class="value">{{ "%.1f"|format(summary.order_contribution_norm * 100) }}%</div>
            <div class="ci-info">
                {% if summary.ci and 'order' in summary.ci %}
                95%CI: [{{ "%.1f"|format(summary.ci.order.lower * 100) }}%, {{ "%.1f"|format(summary.ci.order.upper * 100) }}%]
                {% endif %}
            </div>
        </div>
        <div class="card">
            <h3>编码环节贡献</h3>
            <div class="value">{{ "%.1f"|format(summary.encoding_contribution_norm * 100) }}%</div>
            <div class="ci-info">
                {% if summary.ci and 'encoding' in summary.ci %}
                95%CI: [{{ "%.1f"|format(summary.ci.encoding.lower * 100) }}%, {{ "%.1f"|format(summary.ci.encoding.upper * 100) }}%]
                {% endif %}
            </div>
        </div>
        <div class="card">
            <h3>审核环节贡献</h3>
            <div class="value">{{ "%.1f"|format(summary.audit_contribution_norm * 100) }}%</div>
            <div class="ci-info">
                {% if summary.ci and 'audit' in summary.ci %}
                95%CI: [{{ "%.1f"|format(summary.ci.audit.lower * 100) }}%, {{ "%.1f"|format(summary.ci.audit.upper * 100) }}%]
                {% endif %}
            </div>
        </div>
    </div>

    <div class="grid-2">
        <div class="panel">
            <h2>📊 三环节贡献占比</h2>
            <div id="pie-chart" class="chart"></div>
        </div>
        <div class="panel">
            <h2>📋 科室责任排行榜 (Top 10)</h2>
            <table>
                <thead>
                    <tr>
                        <th>科室</th>
                        <th>拒付笔数</th>
                        <th>责任指数</th>
                        <th>贡献构成</th>
                    </tr>
                </thead>
                <tbody>
                {% for row in rankings.dept[:10] %}
                    <tr>
                        <td>{{ row.dept }}</td>
                        <td>{{ row.rejection_count }}</td>
                        <td>{{ "%.3f"|format(row.responsibility_index) }}</td>
                        <td>
                            <div class="contrib-bar">
                                <div class="contrib-order" style="width: {{ (row.order_contribution_norm * 100)|round }}%"></div>
                                <div class="contrib-enc" style="width: {{ (row.encoding_contribution_norm * 100)|round }}%"></div>
                                <div class="contrib-audit" style="width: {{ (row.audit_contribution_norm * 100)|round }}%"></div>
                            </div>
                        </td>
                    </tr>
                {% endfor %}
                </tbody>
            </table>
        </div>
    </div>

    <div class="grid-1">
        <div class="panel">
            <h2>📈 科室三环节贡献构成对比</h2>
            <div id="dept-bar-chart" class="chart-wide"></div>
        </div>
    </div>

    <div class="grid-2">
        <div class="panel">
            <h2>🏷️ 拒付类型分布</h2>
            <table>
                <thead>
                    <tr>
                        <th>拒付类型</th>
                        <th>拒付笔数</th>
                        <th>总金额</th>
                        <th>责任指数</th>
                    </tr>
                </thead>
                <tbody>
                {% for row in rankings.reject_type[:10] %}
                    <tr>
                        <td>{{ row.reject_type_detail }}</td>
                        <td>{{ row.rejection_count }}</td>
                        <td>¥{{ "%.0f"|format(row.total_reject_amount) }}</td>
                        <td>{{ "%.3f"|format(row.responsibility_index) }}</td>
                    </tr>
                {% endfor %}
                </tbody>
            </table>
        </div>
        <div class="panel">
            <h2>🔧 整改建议 (Top 15)</h2>
            {% for rec in recommendations %}
            <div class="recommendation {{ rec.priority|lower }}">
                <div class="rec-priority">
                    <span class="badge badge-{% if rec.priority == '高' %}red{% elif rec.priority == '中' %}yellow{% else %}green{% endif %}">{{ rec.priority }}优先</span>
                    {% if rec.dept %}科室: {{ rec.dept }}{% endif %}
                    {% if rec.category %}来源: {{ rec.category }}{% endif %}
                </div>
                <div class="rec-text">{{ rec.suggestion }}</div>
            </div>
            {% endfor %}
        </div>
    </div>
</div>

<script>
    var pieChart = echarts.init(document.getElementById('pie-chart'));
    pieChart.setOption({{ pie_option|safe }});

    var deptBarChart = echarts.init(document.getElementById('dept-bar-chart'));
    deptBarChart.setOption({{ dept_bar_option|safe }});

    window.addEventListener('resize', function() {
        pieChart.resize();
        deptBarChart.resize();
    });
</script>
</body>
</html>"""
