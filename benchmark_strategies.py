#!/usr/bin/env python3
"""
Benchmarking script for Active Learning sampling strategies.

This script runs multiple AL strategies (confidence, entropy, kmeans, rand, prop) 
over identical seeds and experimental conditions to enable fair comparison.
It collects cycle metrics and generates summary CSV files and plots.

Usage:
    python benchmark_strategies.py --config benchmark_config.json
    python benchmark_strategies.py --dataset cifar10 --datapath /path/to/data --strategies confidence entropy kmeans rand prop
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np
from typing import List, Dict, Any
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_args():
    parser = argparse.ArgumentParser(description='Benchmark Active Learning Strategies')
    
    # Configuration file option
    parser.add_argument('--config', type=str, help='Path to JSON configuration file')
    
    # Dataset and paths
    parser.add_argument('--dataset', default='cifar10', type=str, help='Dataset name')
    parser.add_argument('--datapath', default='DATAPATH', type=str, help='Path to dataset')
    parser.add_argument('--sorted_dataset_path', default='', type=str, help='Path to sorted dataset from kmeans.py')
    
    # Model and training
    parser.add_argument('--net', default='vgg16', type=str, help='Network architecture')
    parser.add_argument('--epochs', default=100, type=int, help='Training epochs per cycle')
    parser.add_argument('--milestones', nargs='+', type=int, default=[30, 60, 90], help='Learning rate schedule milestones')
    parser.add_argument('--batch_size', default=128, type=int, help='Batch size')
    parser.add_argument('--lr', default=0.1, type=float, help='Learning rate')
    
    # Active Learning settings
    parser.add_argument('--strategies', nargs='+', default=['confidence', 'entropy', 'kmeans', 'rand', 'prop'],
                       choices=['confidence', 'entropy', 'kmeans', 'rand', 'prop', 'class_balanced'],
                       help='Sampling strategies to benchmark')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4],
                       help='Random seeds for experiments')
    parser.add_argument('--per_samples_list', nargs='+', default=[10, 10, 10, 10, 10, 10, 10, 10, 10, 10], 
                       type=int, help='Percentage of labeled samples per cycle')
    parser.add_argument('--addendum', default=5000, type=int, help='Unlabeled pool size')
    parser.add_argument('--beta', default=1.0, type=float, help='Balance factor')
    
    # Experimental control
    parser.add_argument('--first', default='high1st', choices=['low1st', 'high1st', 'uni', 'rand', 'rand_full'],
                       help='First cycle selection rule')
    parser.add_argument('--sort', default='high2low', choices=['low2high', 'high2low', 'uniform'],
                       help='Sorting order for unlabeled pool')
    parser.add_argument('--fallback_strategy', default='rand', choices=['rand', 'kmeans'],
                       help='Fallback strategy for uncertainty collapse')
    parser.add_argument('--uncertainty_min_var', default=1e-6, type=float,
                       help='Minimum variance threshold for uncertainty metrics')
    parser.add_argument('--load_rotation_weights', default=None, type=str,
                       help='Path to rotation pretext task weights for transfer learning')

    # Output and analysis
    parser.add_argument('--output_dir', default='benchmark_results', type=str,
                       help='Directory to save benchmark results')
    parser.add_argument('--parallel', action='store_true', help='Run experiments in parallel')
    parser.add_argument('--max_workers', default=4, type=int, help='Maximum parallel workers')
    parser.add_argument('--dry_run', action='store_true', help='Print commands without executing')
    
    return parser.parse_args()


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from JSON file."""
    with open(config_path, 'r') as f:
        return json.load(f)


def generate_experiment_command(args, strategy: str, seed: int, output_subdir: str) -> List[str]:
    """Generate command line for a single experiment."""
    cmd = [
        'python', 'main.py',
        '--net', args.net,
        '--dataset', args.dataset,
        '--datapath', args.datapath,
        '--sampling', strategy,
        '--save', output_subdir,
        '--epochs', str(args.epochs)]

    # Only add milestones if they exist
    if args.milestones:
        cmd.extend(['--milestones'] + [str(m) for m in args.milestones])

    cmd.extend([
        '--batch_size', str(args.batch_size),
        '--lr', str(args.lr),
        '--addendum', str(args.addendum),
        '--beta', str(args.beta),
        '--first', args.first,
        '--sort', args.sort,
        '--fallback_strategy', args.fallback_strategy,
        '--uncertainty_min_var', str(args.uncertainty_min_var),
        '--per_samples_list'] + [str(x) for x in args.per_samples_list])
    
    if args.sorted_dataset_path:
        cmd.extend(['--sorted_dataset_path', args.sorted_dataset_path])

    if args.load_rotation_weights:
        cmd.extend(['--load_rotation_weights', args.load_rotation_weights])

    return cmd


def run_single_experiment(cmd: List[str], experiment_id: str) -> Dict[str, Any]:
    """Run a single AL experiment and return results."""
    logger.info(f"Starting experiment: {experiment_id}")
    logger.info(f"Command: {' '.join(cmd)}")
    
    start_time = time.time()
    
    try:
        # Add timeout to prevent hanging (30 minutes max per experiment)
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=1800)
        success = True
        error_msg = None
    except subprocess.TimeoutExpired as e:
        logger.error(f"Experiment {experiment_id} timed out after 30 minutes")
        success = False
        error_msg = f"Timeout after 30 minutes: {e}"
    except subprocess.CalledProcessError as e:
        logger.error(f"Experiment {experiment_id} failed: {e}")
        logger.error(f"STDOUT: {e.stdout}")
        logger.error(f"STDERR: {e.stderr}")
        success = False
        error_msg = str(e)
    
    end_time = time.time()
    duration = end_time - start_time
    
    return {
        'experiment_id': experiment_id,
        'success': success,
        'duration': duration,
        'error_msg': error_msg
    }


def collect_cycle_metrics(output_dir: str, strategy: str, seed: int) -> List[Dict[str, Any]]:
    """Collect cycle metrics from JSON files."""
    metrics = []
    experiment_dir = os.path.join(output_dir, f"{strategy}_seed_{seed}")
    
    if not os.path.exists(experiment_dir):
        logger.warning(f"Experiment directory not found: {experiment_dir}")
        return metrics
    
    # Find all cycle metric files
    cycle_files = sorted([f for f in os.listdir(experiment_dir) if f.startswith('cycle_') and f.endswith('_metrics.json')])
    
    for cycle_file in cycle_files:
        cycle_path = os.path.join(experiment_dir, cycle_file)
        try:
            with open(cycle_path, 'r') as f:
                cycle_data = json.load(f)
                cycle_data['strategy'] = strategy
                cycle_data['seed'] = seed
                metrics.append(cycle_data)
        except Exception as e:
            logger.error(f"Error reading {cycle_path}: {e}")
    
    return metrics


def create_summary_dataframe(all_metrics: List[Dict[str, Any]]) -> pd.DataFrame:
    """Create summary DataFrame from collected metrics."""
    if not all_metrics:
        logger.warning("No metrics collected")
        return pd.DataFrame()
    
    df = pd.DataFrame(all_metrics)
    
    # Add derived metrics
    if 'test_acc' in df.columns and 'labeled_size' in df.columns:
        # Calculate efficiency metrics
        df['acc_per_sample'] = df['test_acc'] / df['labeled_size']
        
        # Calculate improvement over random baseline if available
        if 'rand' in df['strategy'].values:
            rand_df = df[df['strategy'] == 'rand'].groupby(['cycle', 'seed'])['test_acc'].mean().reset_index()
            rand_df = rand_df.rename(columns={'test_acc': 'rand_baseline'})
            df = df.merge(rand_df, on=['cycle', 'seed'], how='left')
            df['improvement_over_rand'] = df['test_acc'] - df['rand_baseline']
    
    return df


def save_summary_results(df: pd.DataFrame, output_dir: str):
    """Save summary results to CSV and generate basic statistics."""
    summary_path = os.path.join(output_dir, 'benchmark_summary.csv')
    df.to_csv(summary_path, index=False)
    logger.info(f"Summary saved to: {summary_path}")
    
    # Generate statistics
    stats_path = os.path.join(output_dir, 'benchmark_statistics.csv')
    
    if not df.empty and 'test_acc' in df.columns:
        # Group by strategy and cycle, compute statistics
        stats = df.groupby(['strategy', 'cycle']).agg({
            'test_acc': ['mean', 'std', 'min', 'max'],
            'labeled_size': 'mean',
            'train_acc_last': ['mean', 'std'] if 'train_acc_last' in df.columns else 'mean'
        }).round(4)
        
        stats.columns = ['_'.join(col).strip() for col in stats.columns.values]
        stats.reset_index().to_csv(stats_path, index=False)
        logger.info(f"Statistics saved to: {stats_path}")
        
        # Print summary to console
        print("\n" + "="*80)
        print("BENCHMARK SUMMARY")
        print("="*80)
        
        final_cycle_stats = df[df['cycle'] == df['cycle'].max()].groupby('strategy')['test_acc'].agg(['mean', 'std'])
        print("\nFinal Cycle Performance (Test Accuracy):")
        print(final_cycle_stats.round(4))
        
        if 'improvement_over_rand' in df.columns:
            improvement_stats = df[df['cycle'] == df['cycle'].max()].groupby('strategy')['improvement_over_rand'].agg(['mean', 'std'])
            print("\nImprovement over Random Baseline:")
            print(improvement_stats.round(4))


def main():
    args = get_args()
    
    # Load config if provided
    if args.config:
        config = load_config(args.config)
        # Override args with config values
        for key, value in config.items():
            if hasattr(args, key):
                setattr(args, key, value)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save experiment configuration
    config_path = os.path.join(args.output_dir, 'experiment_config.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    logger.info(f"Starting benchmark with {len(args.strategies)} strategies and {len(args.seeds)} seeds")
    logger.info(f"Strategies: {args.strategies}")
    logger.info(f"Seeds: {args.seeds}")
    logger.info(f"Output directory: {args.output_dir}")
    
    # Generate all experiment commands
    experiments = []
    for strategy in args.strategies:
        for seed in args.seeds:
            experiment_id = f"{strategy}_seed_{seed}"
            output_subdir = os.path.join(args.output_dir, experiment_id)
            
            # Set seed in environment for deterministic results
            env_cmd = [f"PYTHONHASHSEED={seed}"]
            
            cmd = generate_experiment_command(args, strategy, seed, output_subdir)
            
            experiments.append({
                'id': experiment_id,
                'strategy': strategy,
                'seed': seed,
                'cmd': cmd,
                'output_dir': output_subdir
            })
    
    logger.info(f"Generated {len(experiments)} experiments")
    
    if args.dry_run:
        print("\nDRY RUN - Commands that would be executed:")
        for exp in experiments:
            print(f"\n{exp['id']}:")
            print(f"  {' '.join(exp['cmd'])}")
        return
    
    # Run experiments
    results = []
    for i, exp in enumerate(experiments):
        logger.info(f"Running experiment {i+1}/{len(experiments)}: {exp['id']}")
        
        # Set random seed in environment
        env = os.environ.copy()
        env['PYTHONHASHSEED'] = str(exp['seed'])
        
        # Create a simple wrapper script that sets seeds and runs main.py
        wrapper_script = f"""
import random
import numpy as np
import torch
import subprocess
import sys
import os

# Set seeds for reproducibility
random.seed({exp['seed']})
np.random.seed({exp['seed']})
torch.manual_seed({exp['seed']})

# Run the main.py command
cmd = {repr(exp['cmd'])}
env = dict(os.environ)
env['PYTHONHASHSEED'] = str({exp['seed']})
result = subprocess.run(cmd, env=env)
sys.exit(result.returncode)
"""

        # Write wrapper script to temporary file
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(wrapper_script)
            wrapper_path = f.name

        full_cmd = ['python', wrapper_path]
        
        result = run_single_experiment(full_cmd, exp['id'])
        results.append(result)

        # Clean up temporary wrapper file
        try:
            os.unlink(wrapper_path)
        except:
            pass

        if not result['success']:
            logger.error(f"Experiment {exp['id']} failed, continuing with next experiment")
    
    # Collect and analyze results
    logger.info("Collecting cycle metrics from completed experiments...")
    all_metrics = []
    
    for exp in experiments:
        metrics = collect_cycle_metrics(args.output_dir, exp['strategy'], exp['seed'])
        all_metrics.extend(metrics)
    
    if all_metrics:
        logger.info(f"Collected {len(all_metrics)} cycle metric records")
        
        # Create summary DataFrame
        summary_df = create_summary_dataframe(all_metrics)
        
        # Save results
        save_summary_results(summary_df, args.output_dir)
        
        # Generate plots if plotting utilities are available
        try:
            from plotting_utils import create_benchmark_plots
            create_benchmark_plots(summary_df, args.output_dir)
            logger.info("Benchmark plots generated successfully")
        except ImportError:
            logger.warning("plotting_utils not available, skipping plot generation")
    else:
        logger.error("No metrics collected from experiments")
    
    # Save experiment results summary
    results_summary = {
        'total_experiments': len(experiments),
        'successful_experiments': sum(1 for r in results if r['success']),
        'failed_experiments': sum(1 for r in results if not r['success']),
        'total_duration': sum(r['duration'] for r in results),
        'results': results
    }
    
    results_path = os.path.join(args.output_dir, 'experiment_results.json')
    with open(results_path, 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    logger.info(f"Benchmark completed. Results saved to: {args.output_dir}")
    logger.info(f"Success rate: {results_summary['successful_experiments']}/{results_summary['total_experiments']}")


if __name__ == '__main__':
    main()
