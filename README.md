# 医保拒付责任归属贡献指数计算机

## 项目简介

从医嘱、编码、医保审核三环节数据，用 **Shapley 值归因** 量化各环节对拒付的贡献度，生成科室/岗位维度的拒付责任归属报告，帮助医院精准定位整改链条。

**核心价值**：医院医保拒付的损失到底是谁的责任？临床开单？编码员填码？还是审核策略问题？本工具用博弈论归因方法，给出可量化的答案。

## 功能特性

- **三源数据对齐**：医嘱数据、编码记录、医保审核结果自动关联
- **Shapley 值归因**：基于合作博弈论，量化每个环节的真实贡献度
- **多维聚合分析**：按科室、医生、编码员、病组、拒付类型等维度聚合
- **HTML 可视化报告**：ECharts 交互图表，贡献指数柱状图、排行榜、热力图、趋势图
- **JSON 结构化导出**：便于与其他系统集成
- **整改建议生成**：基于归因结果，生成个性化整改清单

## 技术栈

- Python CLI
- pandas / numpy（数据处理）
- scikit-learn / shap（特征重要性 + Shapley 归因）
- matplotlib / Jinja2（报告生成）
- ECharts（可视化图表）

## 安装

```bash
pip install -r requirements.txt
```

## 使用方法

```bash
python main.py \
  --orders data/sample_orders.csv \
  --encodings data/sample_encodings.csv \
  --audit data/sample_audit_results.csv \
  --output outputs/
```

### 参数说明

| 参数 | 说明 | 必填 |
|------|------|------|
| `--orders` | 医嘱数据 CSV 文件路径 | 是 |
| `--encodings` | 编码记录 CSV 文件路径 | 是 |
| `--audit` | 医保审核结果 CSV 文件路径 | 是 |
| `--output` | 输出目录路径 | 否（默认 outputs/） |
| `--dimension` | 聚合维度：dept/doctor/coder/all | 否（默认 all） |

## 输入数据格式

### 医嘱数据 (orders CSV)

| 字段 | 说明 | 示例 |
|------|------|------|
| patient_id | 患者ID | P001 |
| visit_id | 就诊ID | V001 |
| visit_date | 就诊日期 | 2024-01-15 |
| dept | 开单科室 | 心内科 |
| doctor | 医生工号 | D001 |
| diagnosis_main | 主诊断名称 | 急性心肌梗死 |
| diagnosis_icd | 主诊断ICD编码 | I21.900 |
| diagnosis_count | 诊断数量 | 3 |
| surgery_code | 手术操作编码 | 36.0601 |
| surgery_name | 手术操作名称 | 冠状动脉支架置入术 |
| order_amount | 医嘱金额 | 35000 |
| item_count | 计费项目数 | 12 |

### 编码记录 (encodings CSV)

| 字段 | 说明 | 示例 |
|------|------|------|
| patient_id | 患者ID | P001 |
| visit_id | 就诊ID | V001 |
| encoding_date | 编码日期 | 2024-01-16 |
| coder | 编码员工号 | C001 |
| main_diagnosis | 主诊断ICD | I21.900 |
| secondary_diagnoses | 其他诊断（逗号分隔） | I10.x00,I25.101 |
| surgery_code | 手术操作编码 | 36.0601 |
| mcc_flag | 是否有主要并发症（0/1） | 1 |
| cc_flags | 合并症数量 | 2 |
| drg_code | DRG分组编码 | FR23 |
| drg_name | DRG分组名称 | 急性心肌梗死，经皮冠状动脉介入治疗 |

### 医保审核结果 (audit CSV)

| 字段 | 说明 | 示例 |
|------|------|------|
| patient_id | 患者ID | P001 |
| visit_id | 就诊ID | V001 |
| audit_date | 审核日期 | 2024-02-01 |
| claim_amount | 申报金额 | 35000 |
| paid_amount | 实际支付金额 | 28000 |
| reject_amount | 拒付金额 | 7000 |
| reject_reason | 拒付原因代码 | R01,R03 |
| reject_type | 拒付类型 | 高码低靠,分解住院 |
| appeal_result | 申诉结果（通过/不通过/未申诉） | 不通过 |

## 输出文件

### HTML 报告 (`report.html`)

包含以下可视化图表：
- **三环节贡献指数柱状图**：展示医嘱/编码/审核三环节对每笔拒付的平均贡献度
- **科室责任排行榜**：各科室拒付责任指数排名
- **三环节贡献饼图**：全院范围内三环节的总贡献占比
- **科室×拒付类型热力图**：不同科室的拒付类型分布
- **月度趋势图**：拒付金额和三环节责任指数的时间变化

### JSON 结果 (`attribution_results.json`)

```json
{
  "summary": {
    "total_rejections": 100,
    "total_reject_amount": 500000,
    "order_contribution": 0.35,
    "encoding_contribution": 0.45,
    "audit_contribution": 0.20
  },
  "dept_ranking": [...],
  "doctor_ranking": [...],
  "coder_ranking": [...],
  "recommendations": [...]
}
```

## 工作原理

### Shapley 值归因

Shapley 值源自合作博弈论，经典应用是公平分配合作收益。在本项目中：

- 将每笔拒付事件视为"损失分配游戏"
- 三个"玩家"：医嘱环节、编码环节、审核环节
- Shapley 值计算每个玩家对总损失的贡献份额

公式：
$$\phi_i(v) = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!(n-|S|-1)!}{n!} [v(S \cup \{i\}) - v(S)]$$

其中 $v(S)$ 是在子集 $S$ 中的玩家合作时的"贡献"（本项目用拒付金额损失衡量）。

### 特征重要性

使用梯度提升树（Gradient Boosting）计算各环节特征的重要性：
- **医嘱环节**：诊断填写完整度、手术操作编码率、费用项目异常
- **编码环节**：主诊断选择正确性、编码完整度、DRG入组成功率
- **审核环节**：审核批次稳定性、申诉成功率历史

## 示例数据

项目提供了 100 条模拟样本数据用于演示，位于 `data/` 目录。

## 项目结构

```
settlement-attribution-computer/
├── README.md
├── requirements.txt
├── .gitignore
├── buymeacoffee.png
├── main.py                    # CLI 入口
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # 数据加载
│   ├── data_alignment.py      # 数据对齐
│   ├── feature_extractor_orders.py
│   ├── feature_extractor_encoding.py
│   ├── feature_extractor_audit.py
│   ├── attribution.py         # Shapley 归因
│   ├── aggregation.py         # 多维聚合
│   ├── recommendation.py      # 整改建议
│   ├── report_generator.py    # HTML 报告
│   └── json_exporter.py       # JSON 导出
├── templates/
│   └── report_template.html
├── data/
│   ├── sample_orders.csv
│   ├── sample_encodings.csv
│   └── sample_audit_results.csv
├── tests/
│   └── ...
└── outputs/
    └── ...
```

## License

MIT License

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
