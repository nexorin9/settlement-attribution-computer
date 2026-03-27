#!/usr/bin/env python3
"""
医保拒付责任归属贡献指数计算机
CLI 入口
"""
import argparse
import logging
import sys
from pathlib import Path

# 添加 src 目录到路径
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.data_loader import load_orders, load_encodings, load_audit_results
from src.data_alignment import merge_three_sources
from src.feature_extractor_orders import extract_order_features
from src.feature_extractor_encoding import extract_encoding_features
from src.feature_extractor_audit import extract_audit_features, aggregate_audit_features
from src.attribution import compute_shapley_attribution, compute_confidence_intervals
from src.aggregation import aggregate_by_dimension
from src.recommendation import generate_recommendations
from src.report_generator import generate_html_report
from src.json_exporter import export_to_json


def setup_logging(verbose: bool = False):
    """设置日志"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S"
    )


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="医保拒付责任归属贡献指数计算机",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py --orders data/orders.csv --encodings data/encodings.csv --audit data/audit.csv
  python main.py --orders data/orders.csv --encodings data/encodings.csv --audit data/audit.csv --output outputs/ --dimension dept
        """
    )

    parser.add_argument("--orders", required=True, help="医嘱数据 CSV 文件路径")
    parser.add_argument("--encodings", required=True, help="编码记录 CSV 文件路径")
    parser.add_argument("--audit", required=True, help="医保审核结果 CSV 文件路径")
    parser.add_argument("--output", default="outputs/", help="输出目录路径 (默认: outputs/)")
    parser.add_argument(
        "--dimension", default="all",
        choices=["dept", "doctor", "coder", "all"],
        help="聚合维度 (默认: all)"
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="显示详细日志")
    parser.add_argument("--n-samples", type=int, default=100, help="Shapley值 Monte Carlo 采样次数 (默认: 100)")

    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("医保拒付责任归属贡献指数计算机")
    logger.info("=" * 60)

    try:
        # Step 1: 数据加载
        logger.info("[Step 1/8] 加载数据...")
        orders = load_orders(args.orders)
        encodings = load_encodings(args.encodings)
        audit_results = load_audit_results(args.audit)
        logger.info(f"  医嘱记录: {len(orders)} 条")
        logger.info(f"  编码记录: {len(encodings)} 条")
        logger.info(f"  审核记录: {len(audit_results)} 条")

        # Step 2: 数据对齐
        logger.info("[Step 2/8] 三源数据对齐...")
        merged, match_report = merge_three_sources(orders, encodings, audit_results)
        logger.info(f"  匹配质量: {match_report['order_encoding_match_rate']}% 医嘱-编码匹配, {match_report['audit_match_rate']}% 审核匹配")
        logger.info(f"  拒付记录: {match_report['rejection_count']} 笔")

        # Step 3: 特征提取
        logger.info("[Step 3/8] 提取特征...")
        merged = extract_order_features(merged)
        merged = extract_encoding_features(merged)
        merged = extract_audit_features(merged)
        merged = aggregate_audit_features(merged)
        logger.info("  特征提取完成")

        # Step 4: Shapley 归因
        logger.info(f"[Step 4/8] 计算 Shapley 值归因 (n_samples={args.n_samples})...")
        attribution_df = compute_shapley_attribution(merged, n_samples=args.n_samples)
        logger.info("  归因计算完成")

        # Step 5: 置信区间
        logger.info("[Step 5/8] 计算置信区间...")
        ci = compute_confidence_intervals(attribution_df)
        logger.info(f"  医嘱环节: {ci['order']['mean']:.3f} [CI: {ci['order']['lower']:.3f}-{ci['order']['upper']:.3f}]")
        logger.info(f"  编码环节: {ci['encoding']['mean']:.3f} [CI: {ci['encoding']['lower']:.3f}-{ci['encoding']['upper']:.3f}]")
        logger.info(f"  审核环节: {ci['audit']['mean']:.3f} [CI: {ci['audit']['lower']:.3f}-{ci['audit']['upper']:.3f}]")

        # Step 6: 多维聚合
        logger.info(f"[Step 6/8] 聚合分析 (dimension={args.dimension})...")
        aggregation_results = aggregate_by_dimension(attribution_df, dimension=args.dimension)
        logger.info(f"  聚合维度: {list(aggregation_results.keys())}")

        # Step 7: 生成整改建议
        logger.info("[Step 7/8] 生成整改建议...")
        recommendations = generate_recommendations(attribution_df, aggregation_results)
        logger.info(f"  生成建议数: {sum(len(v) for v in recommendations.values())}")

        # Step 8: 输出报告
        logger.info("[Step 8/8] 生成报告...")
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)

        html_file = generate_html_report(
            attribution_df, aggregation_results, recommendations, ci,
            str(output_dir / "report.html")
        )
        json_files = export_to_json(
            attribution_df, aggregation_results, recommendations, ci,
            str(output_dir)
        )

        logger.info("=" * 60)
        logger.info("处理完成！")
        logger.info(f"HTML报告: {html_file}")
        for name, path in json_files.items():
            logger.info(f"JSON文件: {name} -> {path}")
        logger.info("=" * 60)

    except FileNotFoundError as e:
        logger.error(f"文件未找到: {e}")
        logger.error("请检查输入文件路径是否正确")
        sys.exit(1)
    except ValueError as e:
        logger.error(f"数据格式错误: {e}")
        logger.error("请检查CSV文件格式和字段是否正确")
        sys.exit(1)
    except Exception as e:
        logger.error(f"处理过程中发生错误: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
