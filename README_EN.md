# Medical Insurance Rejection Attribution Contribution Index Calculator

## Project Overview

Using data from three stages — orders, coding, and insurance audit — this tool quantifies each stage's contribution to claim rejections using **Shapley value attribution**, generating department/role-based rejection responsibility reports to help hospitals precisely locate the remediation chain.

**Core Value**: Who is responsible for medical insurance rejection losses? The clinician who placed the order? The coder who filled in the codes? Or the audit strategy itself? This tool uses game-theoretic attribution methods to provide a quantifiable answer.

## Features

- **Three-Source Data Alignment**: Automatically correlates order data, coding records, and insurance audit results
- **Shapley Value Attribution**: Based on cooperative game theory, quantifies the true contribution of each stage
- **Multi-Dimensional Aggregation**: Aggregates by department, doctor, coder, DRG, rejection type, and more
- **HTML Visualization Reports**: ECharts interactive charts including contribution index bar charts, rankings, heatmaps, and trend charts
- **JSON Structured Export**: Easy integration with other systems
- **Remediation Recommendations**: Generates personalized remediation lists based on attribution results

## Tech Stack

- Python CLI
- pandas / numpy (data processing)
- scikit-learn / shap (feature importance + Shapley attribution)
- matplotlib / Jinja2 (report generation)
- ECharts (visualization charts)

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py \
  --orders data/sample_orders.csv \
  --encodings data/sample_encodings.csv \
  --audit data/sample_audit_results.csv \
  --output outputs/
```

### Parameters

| Parameter | Description | Required |
|-----------|-------------|----------|
| `--orders` | Path to orders CSV file | Yes |
| `--encodings` | Path to encodings CSV file | Yes |
| `--audit` | Path to audit results CSV file | Yes |
| `--output` | Output directory path | No (default: outputs/) |
| `--dimension` | Aggregation dimension: dept/doctor/coder/all | No (default: all) |

## Input Data Format

### Orders Data (orders CSV)

| Field | Description | Example |
|-------|-------------|---------|
| patient_id | Patient ID | P001 |
| visit_id | Visit ID | V001 |
| visit_date | Visit date | 2024-01-15 |
| dept | Ordering department | Cardiology |
| doctor | Doctor ID | D001 |
| diagnosis_main | Main diagnosis name | Acute myocardial infarction |
| diagnosis_icd | Main diagnosis ICD code | I21.900 |
| diagnosis_count | Number of diagnoses | 3 |
| surgery_code | Surgery/procedure code | 36.0601 |
| surgery_name | Surgery/procedure name | Coronary artery stent implantation |
| order_amount | Order amount | 35000 |
| item_count | Number of billed items | 12 |

### Coding Records (encodings CSV)

| Field | Description | Example |
|-------|-------------|---------|
| patient_id | Patient ID | P001 |
| visit_id | Visit ID | V001 |
| encoding_date | Encoding date | 2024-01-16 |
| coder | Coder ID | C001 |
| main_diagnosis | Main diagnosis ICD | I21.900 |
| secondary_diagnoses | Other diagnoses (comma-separated) | I10.x00,I25.101 |
| surgery_code | Surgery/procedure code | 36.0601 |
| mcc_flag | Major complication flag (0/1) | 1 |
| cc_flags | Number of complications | 2 |
| drg_code | DRG group code | FR23 |
| drg_name | DRG group name | Acute myocardial infarction, percutaneous coronary intervention |

### Insurance Audit Results (audit CSV)

| Field | Description | Example |
|-------|-------------|---------|
| patient_id | Patient ID | P001 |
| visit_id | Visit ID | V001 |
| audit_date | Audit date | 2024-02-01 |
| claim_amount | Claimed amount | 35000 |
| paid_amount | Actual paid amount | 28000 |
| reject_amount | Rejection amount | 7000 |
| reject_reason | Rejection reason codes | R01,R03 |
| reject_type | Rejection type | Overcoding, Split hospitalization |
| appeal_result | Appeal result (approved/rejected/not appealed) | Rejected |

## Output Files

### HTML Report (`report.html`)

Contains the following visualization charts:
- **Three-Stage Contribution Index Bar Chart**: Shows average contribution of order/coding/audit stages to each rejection
- **Department Responsibility Ranking**: Ranking of rejection responsibility by department
- **Three-Stage Contribution Pie Chart**: Total contribution proportion of the three stages across the hospital
- **Department × Rejection Type Heatmap**: Distribution of rejection types by department
- **Monthly Trend Chart**: Time-series changes in rejection amounts and three-stage responsibility indices

### JSON Results (`attribution_results.json`)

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

## How It Works

### Shapley Value Attribution

Shapley values originate from cooperative game theory, with classic applications in fair distribution of cooperative gains. In this project:

- Each rejection event is treated as a "loss distribution game"
- Three "players": order stage, coding stage, and audit stage
- Shapley value calculates each player's contribution share to total losses

Formula:
$$\phi_i(v) = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!(n-|S|-1)!}{n!} [v(S \cup \{i\}) - v(S)]$$

Where $v(S)$ is the "contribution" when players in subset $S$ cooperate (measured by rejection amount loss in this project).

### Feature Importance

Gradient Boosting is used to calculate feature importance for each stage:

- **Order Stage**: Completeness of diagnosis, surgery/procedure code rate, abnormal billing items
- **Coding Stage**: Correctness of main diagnosis selection, coding completeness, DRG grouping success rate
- **Audit Stage**: Audit batch stability, historical appeal success rate

## Sample Data

The project includes 100 simulated sample records for demonstration, located in the `data/` directory.

## Project Structure

```
settlement-attribution-computer/
├── README.md
├── requirements.txt
├── .gitignore
├── buymeacoffee.png
├── main.py                    # CLI entry point
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # Data loading
│   ├── data_alignment.py      # Data alignment
│   ├── feature_extractor_orders.py
│   ├── feature_extractor_encoding.py
│   ├── feature_extractor_audit.py
│   ├── attribution.py         # Shapley attribution
│   ├── aggregation.py         # Multi-dimensional aggregation
│   ├── recommendation.py      # Remediation recommendations
│   ├── report_generator.py    # HTML report
│   └── json_exporter.py       # JSON export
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
