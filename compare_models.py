"""
compare_models.py - Compare performance of different model versions

Usage:
    python compare_models.py evaluation_results/v1_evaluation_report.json evaluation_results/v2_evaluation_report.json
"""

import json
import argparse
import os


def load_report(path):
    """Load evaluation report JSON."""
    with open(path, 'r') as f:
        return json.load(f)


def compare_reports(report1, report2):
    """Compare two evaluation reports."""
    print("="*70)
    print("MODEL COMPARISON")
    print("="*70)
    
    # Model info
    print(f"\n📌 Model 1: {report1['model_name']}")
    print(f"   {report1['model_info'].get('description', 'N/A')}")
    
    print(f"\n📌 Model 2: {report2['model_name']}")
    print(f"   {report2['model_info'].get('description', 'N/A')}")
    
    # Metrics comparison
    print(f"\n📊 Metrics Comparison:")
    print(f"{'Metric':<15} {'Model 1':<12} {'Model 2':<12} {'Improvement':<12}")
    print("-"*70)
    
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    for metric in metrics:
        val1 = report1['metrics'][metric] * 100
        val2 = report2['metrics'][metric] * 100
        diff = val2 - val1
        
        # Format with color indicators
        if diff > 0:
            indicator = "↑"
            color = "+"
        elif diff < 0:
            indicator = "↓"
            color = ""
        else:
            indicator = "="
            color = ""
        
        print(f"{metric.capitalize():<15} {val1:>6.2f}%     {val2:>6.2f}%     {color}{diff:>+6.2f}% {indicator}")
    
    # Confusion matrix comparison
    print(f"\n📈 Confusion Matrix:")
    
    cm1 = report1['confusion_matrix']
    cm2 = report2['confusion_matrix']
    
    print(f"\n   Model 1:")
    print(f"                Predicted")
    print(f"                Real    AI")
    print(f"   Actual Real  {cm1[0][0]:4d}  {cm1[0][1]:4d}")
    print(f"          AI    {cm1[1][0]:4d}  {cm1[1][1]:4d}")
    
    print(f"\n   Model 2:")
    print(f"                Predicted")
    print(f"                Real    AI")
    print(f"   Actual Real  {cm2[0][0]:4d}  {cm2[0][1]:4d}")
    print(f"          AI    {cm2[1][0]:4d}  {cm2[1][1]:4d}")
    
    # Misclassification comparison
    print(f"\n❌ Misclassifications:")
    misc1 = report1['misclassified']['count']
    misc2 = report2['misclassified']['count']
    total = report1['dataset']['total_images']
    
    print(f"   Model 1: {misc1} ({misc1/total*100:.1f}%)")
    print(f"   Model 2: {misc2} ({misc2/total*100:.1f}%)")
    print(f"   Reduction: {misc1 - misc2} images ({(misc1-misc2)/total*100:.1f}%)")
    
    # Per-class comparison
    print(f"\n📋 Per-Class Performance:")
    for class_name in ['Real', 'AI Generated']:
        print(f"\n   {class_name}:")
        metrics1 = report1['per_class_metrics'][class_name]
        metrics2 = report2['per_class_metrics'][class_name]
        
        for metric in ['precision', 'recall', 'f1_score']:
            val1 = metrics1[metric] * 100
            val2 = metrics2[metric] * 100
            diff = val2 - val1
            print(f"      {metric.capitalize():<12} {val1:>6.2f}% → {val2:>6.2f}% ({diff:>+6.2f}%)")
    
    # Summary
    print(f"\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    acc_improvement = (report2['metrics']['accuracy'] - report1['metrics']['accuracy']) * 100
    f1_improvement = (report2['metrics']['f1_score'] - report1['metrics']['f1_score']) * 100
    
    if acc_improvement > 5:
        print(f"✅ Model 2 shows SIGNIFICANT improvement:")
        print(f"   - Accuracy: +{acc_improvement:.2f}%")
        print(f"   - F1 Score: +{f1_improvement:.2f}%")
        print(f"\n   Recommendation: DEPLOY Model 2")
    elif acc_improvement > 0:
        print(f"⚠️  Model 2 shows MINOR improvement:")
        print(f"   - Accuracy: +{acc_improvement:.2f}%")
        print(f"   - F1 Score: +{f1_improvement:.2f}%")
        print(f"\n   Recommendation: Consider deploying Model 2")
    else:
        print(f"❌ Model 2 shows NO improvement or regression:")
        print(f"   - Accuracy: {acc_improvement:+.2f}%")
        print(f"   - F1 Score: {f1_improvement:+.2f}%")
        print(f"\n   Recommendation: DO NOT deploy Model 2, investigate issues")
    
    print("="*70)


def main():
    parser = argparse.ArgumentParser(description="Compare two model evaluation reports")
    parser.add_argument('report1', type=str, help='Path to first evaluation report (JSON)')
    parser.add_argument('report2', type=str, help='Path to second evaluation report (JSON)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.report1):
        print(f"Error: Report 1 not found: {args.report1}")
        return
    
    if not os.path.exists(args.report2):
        print(f"Error: Report 2 not found: {args.report2}")
        return
    
    report1 = load_report(args.report1)
    report2 = load_report(args.report2)
    
    compare_reports(report1, report2)


if __name__ == "__main__":
    main()
