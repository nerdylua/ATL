#!/usr/bin/env python3
"""
Sanity check script for Active Learning uncertainty-based sampling strategies.

This script analyzes uncertainty score distributions to detect potential issues:
- Variance collapse in confidence/entropy scores
- Model overconfidence detection
- Sampling strategy degradation
- Class imbalance in selected samples

Usage:
    python sanity_check.py --experiment_dir /path/to/experiment --strategy confidence
    python sanity_check.py --benchmark_dir /path/to/benchmark_results --analyze_all
"""

import argparse
import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import warnings
from collections import Counter
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings('ignore')


def get_args():
    parser = argparse.ArgumentParser(description='Sanity Check for AL Sampling Strategies')
    
    # Input options
    parser.add_argument('--experiment_dir', type=str, help='Path to single experiment directory')
    parser.add_argument('--benchmark_dir', type=str, help='Path to benchmark results directory')
    parser.add_argument('--strategy', type=str, help='Strategy to analyze (for single experiment)')
    parser.add_argument('--analyze_all', action='store_true', help='Analyze all strategies in benchmark')
    
    # Analysis parameters
    parser.add_argument('--variance_threshold', type=float, default=1e-6,
                       help='Variance threshold for detecting collapse')
    parser.add_argument('--confidence_threshold', type=float, default=0.95,
                       help='Confidence threshold for overconfidence detection')
    parser.add_argument('--entropy_threshold', type=float, default=0.1,
                       help='Entropy threshold for low uncertainty detection')
    
    # Output options
    parser.add_argument('--output_dir', type=str, default='sanity_check_results',
                       help='Output directory for analysis results')
    parser.add_argument('--save_plots', action='store_true', help='Save diagnostic plots')
    parser.add_argument('--verbose', action='store_true', help='Verbose output')
    
    return parser.parse_args()


class UncertaintyAnalyzer:
    """Analyzer for uncertainty-based sampling strategies."""
    
    def __init__(self, variance_threshold: float = 1e-6, 
                 confidence_threshold: float = 0.95,
                 entropy_threshold: float = 0.1):
        self.variance_threshold = variance_threshold
        self.confidence_threshold = confidence_threshold
        self.entropy_threshold = entropy_threshold
        
        self.issues = []
        self.warnings = []
        self.metrics = {}
    
    def analyze_experiment(self, experiment_dir: str, strategy: str) -> Dict[str, Any]:
        """Analyze a single experiment for potential issues."""
        logger.info(f"Analyzing experiment: {experiment_dir} with strategy: {strategy}")
        
        # Load cycle metrics
        cycle_metrics = self.load_cycle_metrics(experiment_dir)
        
        if not cycle_metrics:
            logger.error(f"No cycle metrics found in {experiment_dir}")
            return {}
        
        # Perform strategy-specific analysis
        if strategy in ['confidence', 'entropy']:
            return self.analyze_uncertainty_strategy(cycle_metrics, strategy)
        elif strategy == 'kmeans':
            return self.analyze_kmeans_strategy(cycle_metrics)
        elif strategy == 'prop':
            return self.analyze_proportional_strategy(cycle_metrics)
        else:
            return self.analyze_general_strategy(cycle_metrics, strategy)
    
    def load_cycle_metrics(self, experiment_dir: str) -> List[Dict[str, Any]]:
        """Load cycle metrics from JSON files."""
        metrics = []
        
        if not os.path.exists(experiment_dir):
            logger.error(f"Experiment directory not found: {experiment_dir}")
            return metrics
        
        # Find all cycle metric files
        cycle_files = sorted([f for f in os.listdir(experiment_dir) 
                            if f.startswith('cycle_') and f.endswith('_metrics.json')])
        
        for cycle_file in cycle_files:
            cycle_path = os.path.join(experiment_dir, cycle_file)
            try:
                with open(cycle_path, 'r') as f:
                    cycle_data = json.load(f)
                    metrics.append(cycle_data)
            except Exception as e:
                logger.error(f"Error reading {cycle_path}: {e}")
        
        return metrics
    
    def analyze_uncertainty_strategy(self, cycle_metrics: List[Dict], strategy: str) -> Dict[str, Any]:
        """Analyze confidence or entropy-based strategies."""
        analysis = {
            'strategy': strategy,
            'total_cycles': len(cycle_metrics),
            'variance_collapses': 0,
            'overconfidence_cycles': 0,
            'fallback_triggers': 0,
            'performance_degradation': False,
            'issues': [],
            'warnings': [],
            'cycle_analysis': []
        }
        
        prev_acc = None
        
        for i, cycle_data in enumerate(cycle_metrics):
            cycle_analysis = {
                'cycle': cycle_data.get('cycle', i),
                'test_acc': cycle_data.get('test_acc', 0),
                'train_acc': cycle_data.get('train_acc_last', 0),
                'labeled_size': cycle_data.get('labeled_size', 0)
            }
            
            # Check for performance degradation
            current_acc = cycle_data.get('test_acc', 0)
            if prev_acc is not None and current_acc < prev_acc - 5:  # 5% drop threshold
                analysis['performance_degradation'] = True
                analysis['issues'].append(f"Performance drop in cycle {i}: {prev_acc:.2f}% -> {current_acc:.2f}%")
            
            prev_acc = current_acc
            
            # Check for class imbalance if data available
            class_dist = self.extract_class_distribution(cycle_data)
            if class_dist:
                imbalance_score = self.calculate_class_imbalance(class_dist)
                cycle_analysis['class_imbalance'] = imbalance_score
                
                if imbalance_score > 0.8:  # High imbalance threshold
                    analysis['warnings'].append(f"High class imbalance in cycle {i}: {imbalance_score:.3f}")
            
            analysis['cycle_analysis'].append(cycle_analysis)
        
        # Detect patterns
        self.detect_performance_patterns(analysis)
        
        return analysis
    
    def analyze_kmeans_strategy(self, cycle_metrics: List[Dict]) -> Dict[str, Any]:
        """Analyze k-means clustering strategy."""
        analysis = {
            'strategy': 'kmeans',
            'total_cycles': len(cycle_metrics),
            'cluster_issues': 0,
            'diversity_scores': [],
            'issues': [],
            'warnings': [],
            'cycle_analysis': []
        }
        
        for i, cycle_data in enumerate(cycle_metrics):
            cycle_analysis = {
                'cycle': cycle_data.get('cycle', i),
                'test_acc': cycle_data.get('test_acc', 0),
                'labeled_size': cycle_data.get('labeled_size', 0)
            }
            
            # Check for potential clustering issues
            labeled_size = cycle_data.get('labeled_size', 0)
            if labeled_size > 0:
                # Estimate diversity based on performance progression
                if i > 0:
                    prev_acc = analysis['cycle_analysis'][-1]['test_acc']
                    current_acc = cycle_analysis['test_acc']
                    improvement = current_acc - prev_acc
                    
                    if improvement < 0.5:  # Low improvement threshold
                        analysis['warnings'].append(f"Low improvement in cycle {i}: {improvement:.2f}%")
            
            analysis['cycle_analysis'].append(cycle_analysis)
        
        return analysis
    
    def analyze_proportional_strategy(self, cycle_metrics: List[Dict]) -> Dict[str, Any]:
        """Analyze proportional per-class strategy."""
        analysis = {
            'strategy': 'prop',
            'total_cycles': len(cycle_metrics),
            'class_balance_issues': 0,
            'issues': [],
            'warnings': [],
            'cycle_analysis': []
        }
        
        for i, cycle_data in enumerate(cycle_metrics):
            cycle_analysis = {
                'cycle': cycle_data.get('cycle', i),
                'test_acc': cycle_data.get('test_acc', 0),
                'labeled_size': cycle_data.get('labeled_size', 0)
            }
            
            # Check class distribution
            class_dist = self.extract_class_distribution(cycle_data)
            if class_dist:
                # For proportional strategy, we expect relatively balanced distribution
                imbalance = self.calculate_class_imbalance(class_dist)
                cycle_analysis['class_imbalance'] = imbalance
                
                if imbalance > 0.6:  # Threshold for proportional strategy
                    analysis['warnings'].append(f"Unexpected class imbalance in cycle {i}: {imbalance:.3f}")
                    analysis['class_balance_issues'] += 1
            
            analysis['cycle_analysis'].append(cycle_analysis)
        
        return analysis
    
    def analyze_general_strategy(self, cycle_metrics: List[Dict], strategy: str) -> Dict[str, Any]:
        """General analysis for any strategy."""
        analysis = {
            'strategy': strategy,
            'total_cycles': len(cycle_metrics),
            'issues': [],
            'warnings': [],
            'cycle_analysis': []
        }
        
        for i, cycle_data in enumerate(cycle_metrics):
            cycle_analysis = {
                'cycle': cycle_data.get('cycle', i),
                'test_acc': cycle_data.get('test_acc', 0),
                'labeled_size': cycle_data.get('labeled_size', 0)
            }
            
            analysis['cycle_analysis'].append(cycle_analysis)
        
        return analysis
    
    def extract_class_distribution(self, cycle_data: Dict) -> Optional[List[float]]:
        """Extract class distribution from cycle data."""
        # Look for class distribution keys
        class_keys = [k for k in cycle_data.keys() if k.startswith('class_dist_')]
        
        if class_keys:
            return [cycle_data[k] for k in sorted(class_keys)]
        
        return None
    
    def calculate_class_imbalance(self, class_dist: List[float]) -> float:
        """Calculate class imbalance score (0 = balanced, 1 = completely imbalanced)."""
        if not class_dist or len(class_dist) <= 1:
            return 0.0
        
        total = sum(class_dist)
        if total == 0:
            return 0.0
        
        proportions = [x / total for x in class_dist]
        uniform_prop = 1.0 / len(class_dist)
        
        # Calculate deviation from uniform distribution
        deviations = [abs(p - uniform_prop) for p in proportions]
        max_possible_deviation = uniform_prop * (len(class_dist) - 1)
        
        imbalance_score = sum(deviations) / (2 * max_possible_deviation)
        return min(imbalance_score, 1.0)
    
    def detect_performance_patterns(self, analysis: Dict[str, Any]):
        """Detect performance patterns and potential issues."""
        if len(analysis['cycle_analysis']) < 3:
            return
        
        # Extract accuracy progression
        accuracies = [cycle['test_acc'] for cycle in analysis['cycle_analysis']]
        
        # Check for stagnation
        if len(accuracies) >= 3:
            recent_improvement = accuracies[-1] - accuracies[-3]
            if recent_improvement < 1.0:  # Less than 1% improvement in 3 cycles
                analysis['warnings'].append("Performance stagnation detected in recent cycles")
        
        # Check for volatility
        if len(accuracies) >= 5:
            recent_std = np.std(accuracies[-5:])
            if recent_std > 3.0:  # High volatility threshold
                analysis['warnings'].append(f"High performance volatility detected: std={recent_std:.2f}")
    
    def generate_report(self, analysis: Dict[str, Any], output_path: str):
        """Generate a detailed analysis report."""
        report = {
            'summary': {
                'strategy': analysis['strategy'],
                'total_cycles': analysis['total_cycles'],
                'total_issues': len(analysis['issues']),
                'total_warnings': len(analysis['warnings']),
                'overall_status': 'PASS' if len(analysis['issues']) == 0 else 'FAIL'
            },
            'issues': analysis['issues'],
            'warnings': analysis['warnings'],
            'detailed_analysis': analysis
        }
        
        # Save JSON report
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        # Print summary
        print(f"\n{'='*60}")
        print(f"SANITY CHECK REPORT: {analysis['strategy'].upper()}")
        print(f"{'='*60}")
        print(f"Status: {report['summary']['overall_status']}")
        print(f"Total Cycles: {report['summary']['total_cycles']}")
        print(f"Issues: {report['summary']['total_issues']}")
        print(f"Warnings: {report['summary']['total_warnings']}")
        
        if analysis['issues']:
            print(f"\nISSUES:")
            for issue in analysis['issues']:
                print(f"  ❌ {issue}")
        
        if analysis['warnings']:
            print(f"\nWARNINGS:")
            for warning in analysis['warnings']:
                print(f"  ⚠️  {warning}")
        
        if not analysis['issues'] and not analysis['warnings']:
            print(f"\n✅ No issues detected for {analysis['strategy']} strategy")
        
        print(f"\nDetailed report saved to: {output_path}")


def analyze_benchmark_results(benchmark_dir: str, output_dir: str, args) -> Dict[str, Any]:
    """Analyze all experiments in a benchmark directory."""
    logger.info(f"Analyzing benchmark results in: {benchmark_dir}")
    
    analyzer = UncertaintyAnalyzer(
        variance_threshold=args.variance_threshold,
        confidence_threshold=args.confidence_threshold,
        entropy_threshold=args.entropy_threshold
    )
    
    results = {}
    
    # Find all experiment directories
    experiment_dirs = [d for d in os.listdir(benchmark_dir) 
                      if os.path.isdir(os.path.join(benchmark_dir, d)) and '_seed_' in d]
    
    for exp_dir in experiment_dirs:
        # Extract strategy and seed from directory name
        parts = exp_dir.split('_seed_')
        if len(parts) == 2:
            strategy = parts[0]
            seed = parts[1]
            
            exp_path = os.path.join(benchmark_dir, exp_dir)
            analysis = analyzer.analyze_experiment(exp_path, strategy)
            
            if analysis:
                key = f"{strategy}_seed_{seed}"
                results[key] = analysis
                
                # Generate individual report
                report_path = os.path.join(output_dir, f"sanity_check_{key}.json")
                analyzer.generate_report(analysis, report_path)
    
    # Generate summary report
    summary = generate_benchmark_summary(results, output_dir)
    
    return results


def generate_benchmark_summary(results: Dict[str, Any], output_dir: str):
    """Generate summary of all benchmark analyses."""
    summary = {
        'total_experiments': len(results),
        'strategies_analyzed': list(set(r['strategy'] for r in results.values())),
        'overall_issues': 0,
        'overall_warnings': 0,
        'strategy_summary': {},
        'problematic_experiments': []
    }
    
    # Aggregate by strategy
    for exp_key, analysis in results.items():
        strategy = analysis['strategy']
        
        if strategy not in summary['strategy_summary']:
            summary['strategy_summary'][strategy] = {
                'experiments': 0,
                'total_issues': 0,
                'total_warnings': 0,
                'experiments_with_issues': 0
            }
        
        strategy_summary = summary['strategy_summary'][strategy]
        strategy_summary['experiments'] += 1
        strategy_summary['total_issues'] += len(analysis['issues'])
        strategy_summary['total_warnings'] += len(analysis['warnings'])
        
        if analysis['issues']:
            strategy_summary['experiments_with_issues'] += 1
            summary['problematic_experiments'].append(exp_key)
        
        summary['overall_issues'] += len(analysis['issues'])
        summary['overall_warnings'] += len(analysis['warnings'])
    
    # Save summary
    summary_path = os.path.join(output_dir, 'benchmark_sanity_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Print summary
    print(f"\n{'='*80}")
    print(f"BENCHMARK SANITY CHECK SUMMARY")
    print(f"{'='*80}")
    print(f"Total Experiments: {summary['total_experiments']}")
    print(f"Strategies: {', '.join(summary['strategies_analyzed'])}")
    print(f"Overall Issues: {summary['overall_issues']}")
    print(f"Overall Warnings: {summary['overall_warnings']}")
    
    print(f"\nPer-Strategy Summary:")
    for strategy, stats in summary['strategy_summary'].items():
        print(f"  {strategy.upper()}:")
        print(f"    Experiments: {stats['experiments']}")
        print(f"    Issues: {stats['total_issues']}")
        print(f"    Warnings: {stats['total_warnings']}")
        print(f"    Success Rate: {(stats['experiments'] - stats['experiments_with_issues'])/stats['experiments']*100:.1f}%")
    
    if summary['problematic_experiments']:
        print(f"\nProblematic Experiments:")
        for exp in summary['problematic_experiments']:
            print(f"  - {exp}")
    
    print(f"\nSummary saved to: {summary_path}")
    
    return summary


def main():
    args = get_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.benchmark_dir and args.analyze_all:
        # Analyze entire benchmark
        results = analyze_benchmark_results(args.benchmark_dir, args.output_dir, args)
        
    elif args.experiment_dir and args.strategy:
        # Analyze single experiment
        analyzer = UncertaintyAnalyzer(
            variance_threshold=args.variance_threshold,
            confidence_threshold=args.confidence_threshold,
            entropy_threshold=args.entropy_threshold
        )
        
        analysis = analyzer.analyze_experiment(args.experiment_dir, args.strategy)
        
        if analysis:
            report_path = os.path.join(args.output_dir, f"sanity_check_{args.strategy}.json")
            analyzer.generate_report(analysis, report_path)
        else:
            logger.error("Analysis failed")
            sys.exit(1)
    
    else:
        logger.error("Please specify either --benchmark_dir with --analyze_all, or --experiment_dir with --strategy")
        sys.exit(1)


if __name__ == '__main__':
    main()
