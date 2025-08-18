#!/usr/bin/env python3
"""
Plotting utilities for Active Learning benchmark results.

This module provides functions to visualize benchmark results including:
- Accuracy vs labeled size curves
- Strategy comparison plots
- Variance analysis plots
- Class distribution analysis
- Convergence analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os
from typing import List, Dict, Any, Optional, Tuple
import warnings

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Suppress warnings
warnings.filterwarnings('ignore')


def setup_plot_style():
    """Setup consistent plotting style."""
    plt.rcParams.update({
        'figure.figsize': (10, 6),
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.dpi': 100
    })


def plot_accuracy_vs_labeled_size(df: pd.DataFrame, output_dir: str, 
                                 metric: str = 'test_acc', 
                                 title_suffix: str = '') -> str:
    """
    Plot accuracy vs labeled size for different strategies.
    
    Args:
        df: DataFrame with benchmark results
        output_dir: Directory to save plots
        metric: Metric to plot ('test_acc', 'val_acc', etc.)
        title_suffix: Additional text for plot title
    
    Returns:
        Path to saved plot
    """
    setup_plot_style()
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Group by strategy and compute mean and std
    grouped = df.groupby(['strategy', 'labeled_size'])[metric].agg(['mean', 'std']).reset_index()
    
    strategies = df['strategy'].unique()
    colors = sns.color_palette("husl", len(strategies))
    
    for i, strategy in enumerate(strategies):
        strategy_data = grouped[grouped['strategy'] == strategy]
        
        if len(strategy_data) == 0:
            continue
            
        x = strategy_data['labeled_size']
        y_mean = strategy_data['mean']
        y_std = strategy_data['std'].fillna(0)
        
        # Plot mean line
        ax.plot(x, y_mean, marker='o', linewidth=2, markersize=6, 
                label=strategy.capitalize(), color=colors[i])
        
        # Add confidence interval
        ax.fill_between(x, y_mean - y_std, y_mean + y_std, 
                       alpha=0.2, color=colors[i])
    
    ax.set_xlabel('Number of Labeled Samples')
    ax.set_ylabel(f'{metric.replace("_", " ").title()} (%)')
    ax.set_title(f'Active Learning Performance Comparison{title_suffix}')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    
    # Set y-axis limits for better visualization
    if metric in ['test_acc', 'val_acc', 'train_acc_last']:
        ax.set_ylim(0, 100)
    
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, f'{metric}_vs_labeled_size.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return plot_path


def plot_strategy_comparison_boxplot(df: pd.DataFrame, output_dir: str, 
                                   metric: str = 'test_acc') -> str:
    """
    Create boxplot comparing final performance of different strategies.
    
    Args:
        df: DataFrame with benchmark results
        output_dir: Directory to save plots
        metric: Metric to compare
    
    Returns:
        Path to saved plot
    """
    setup_plot_style()
    
    # Get final cycle data
    final_cycle = df['cycle'].max()
    final_data = df[df['cycle'] == final_cycle]
    
    if len(final_data) == 0:
        print(f"Warning: No data found for final cycle {final_cycle}")
        return ""
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create boxplot
    sns.boxplot(data=final_data, x='strategy', y=metric, ax=ax)
    
    # Add individual points
    sns.stripplot(data=final_data, x='strategy', y=metric, 
                 color='black', alpha=0.6, size=4, ax=ax)
    
    ax.set_xlabel('Sampling Strategy')
    ax.set_ylabel(f'{metric.replace("_", " ").title()} (%)')
    ax.set_title(f'Final Performance Comparison (Cycle {final_cycle})')
    ax.grid(True, alpha=0.3)
    
    # Rotate x-axis labels if needed
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, f'{metric}_final_comparison.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return plot_path


def plot_convergence_analysis(df: pd.DataFrame, output_dir: str) -> str:
    """
    Plot convergence analysis showing how quickly strategies reach peak performance.
    
    Args:
        df: DataFrame with benchmark results
        output_dir: Directory to save plots
    
    Returns:
        Path to saved plot
    """
    setup_plot_style()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Accuracy improvement per cycle
    grouped = df.groupby(['strategy', 'cycle'])['test_acc'].mean().reset_index()
    
    for strategy in df['strategy'].unique():
        strategy_data = grouped[grouped['strategy'] == strategy]
        if len(strategy_data) > 1:
            # Calculate improvement from previous cycle
            strategy_data = strategy_data.sort_values('cycle')
            improvement = strategy_data['test_acc'].diff().fillna(strategy_data['test_acc'].iloc[0])
            
            ax1.plot(strategy_data['cycle'], improvement, marker='o', 
                    label=strategy.capitalize(), linewidth=2)
    
    ax1.set_xlabel('Cycle')
    ax1.set_ylabel('Accuracy Improvement (%)')
    ax1.set_title('Accuracy Improvement per Cycle')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Cumulative accuracy gain
    for strategy in df['strategy'].unique():
        strategy_data = grouped[grouped['strategy'] == strategy]
        if len(strategy_data) > 1:
            strategy_data = strategy_data.sort_values('cycle')
            cumulative_gain = strategy_data['test_acc'] - strategy_data['test_acc'].iloc[0]
            
            ax2.plot(strategy_data['cycle'], cumulative_gain, marker='o', 
                    label=strategy.capitalize(), linewidth=2)
    
    ax2.set_xlabel('Cycle')
    ax2.set_ylabel('Cumulative Accuracy Gain (%)')
    ax2.set_title('Cumulative Performance Gain')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, 'convergence_analysis.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return plot_path


def plot_variance_analysis(df: pd.DataFrame, output_dir: str) -> str:
    """
    Plot variance analysis across different strategies and cycles.
    
    Args:
        df: DataFrame with benchmark results
        output_dir: Directory to save plots
    
    Returns:
        Path to saved plot
    """
    setup_plot_style()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Variance across seeds for each strategy
    variance_data = df.groupby(['strategy', 'cycle'])['test_acc'].agg(['mean', 'std']).reset_index()
    
    for strategy in df['strategy'].unique():
        strategy_data = variance_data[variance_data['strategy'] == strategy]
        ax1.plot(strategy_data['cycle'], strategy_data['std'], marker='o', 
                label=strategy.capitalize(), linewidth=2)
    
    ax1.set_xlabel('Cycle')
    ax1.set_ylabel('Standard Deviation (%)')
    ax1.set_title('Performance Variance Across Seeds')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Coefficient of variation
    variance_data['cv'] = variance_data['std'] / variance_data['mean'] * 100
    
    for strategy in df['strategy'].unique():
        strategy_data = variance_data[variance_data['strategy'] == strategy]
        ax2.plot(strategy_data['cycle'], strategy_data['cv'], marker='o', 
                label=strategy.capitalize(), linewidth=2)
    
    ax2.set_xlabel('Cycle')
    ax2.set_ylabel('Coefficient of Variation (%)')
    ax2.set_title('Relative Variance (CV)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, 'variance_analysis.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return plot_path


def plot_efficiency_analysis(df: pd.DataFrame, output_dir: str) -> str:
    """
    Plot efficiency analysis (accuracy per labeled sample).
    
    Args:
        df: DataFrame with benchmark results
        output_dir: Directory to save plots
    
    Returns:
        Path to saved plot
    """
    setup_plot_style()
    
    if 'acc_per_sample' not in df.columns:
        df['acc_per_sample'] = df['test_acc'] / df['labeled_size'] * 1000  # per 1000 samples
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Group by strategy and compute mean efficiency
    grouped = df.groupby(['strategy', 'cycle'])['acc_per_sample'].mean().reset_index()
    
    for strategy in df['strategy'].unique():
        strategy_data = grouped[grouped['strategy'] == strategy]
        ax.plot(strategy_data['cycle'], strategy_data['acc_per_sample'], 
               marker='o', linewidth=2, label=strategy.capitalize())
    
    ax.set_xlabel('Cycle')
    ax.set_ylabel('Accuracy per 1000 Labeled Samples')
    ax.set_title('Sample Efficiency Analysis')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, 'efficiency_analysis.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return plot_path


def plot_class_distribution_analysis(df: pd.DataFrame, output_dir: str) -> str:
    """
    Plot class distribution analysis if class distribution data is available.
    
    Args:
        df: DataFrame with benchmark results
        output_dir: Directory to save plots
    
    Returns:
        Path to saved plot
    """
    # Check if class distribution data is available
    class_cols = [col for col in df.columns if col.startswith('class_dist_')]
    
    if not class_cols:
        print("No class distribution data found, skipping class distribution analysis")
        return ""
    
    setup_plot_style()
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    strategies = df['strategy'].unique()[:4]  # Limit to first 4 strategies
    
    for i, strategy in enumerate(strategies):
        if i >= 4:
            break
            
        strategy_data = df[df['strategy'] == strategy]
        
        # Create heatmap of class distribution across cycles
        class_matrix = []
        cycles = sorted(strategy_data['cycle'].unique())
        
        for cycle in cycles:
            cycle_data = strategy_data[strategy_data['cycle'] == cycle]
            if len(cycle_data) > 0:
                # Average across seeds
                class_dist = []
                for col in class_cols:
                    if col in cycle_data.columns:
                        class_dist.append(cycle_data[col].mean())
                    else:
                        class_dist.append(0)
                class_matrix.append(class_dist)
        
        if class_matrix:
            class_matrix = np.array(class_matrix)
            im = axes[i].imshow(class_matrix.T, aspect='auto', cmap='viridis')
            axes[i].set_title(f'{strategy.capitalize()} Class Distribution')
            axes[i].set_xlabel('Cycle')
            axes[i].set_ylabel('Class')
            axes[i].set_xticks(range(len(cycles)))
            axes[i].set_xticklabels(cycles)
            plt.colorbar(im, ax=axes[i])
    
    # Hide unused subplots
    for i in range(len(strategies), 4):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, 'class_distribution_analysis.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return plot_path


def create_benchmark_plots(df: pd.DataFrame, output_dir: str) -> List[str]:
    """
    Create all benchmark plots.
    
    Args:
        df: DataFrame with benchmark results
        output_dir: Directory to save plots
    
    Returns:
        List of paths to generated plots
    """
    print("Generating benchmark plots...")
    
    plots_dir = os.path.join(output_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    generated_plots = []
    
    try:
        # Main accuracy plot
        plot_path = plot_accuracy_vs_labeled_size(df, plots_dir, 'test_acc')
        if plot_path:
            generated_plots.append(plot_path)
            print(f"Generated: {os.path.basename(plot_path)}")
        
        # Strategy comparison
        plot_path = plot_strategy_comparison_boxplot(df, plots_dir, 'test_acc')
        if plot_path:
            generated_plots.append(plot_path)
            print(f"Generated: {os.path.basename(plot_path)}")
        
        # Convergence analysis
        plot_path = plot_convergence_analysis(df, plots_dir)
        if plot_path:
            generated_plots.append(plot_path)
            print(f"Generated: {os.path.basename(plot_path)}")
        
        # Variance analysis
        plot_path = plot_variance_analysis(df, plots_dir)
        if plot_path:
            generated_plots.append(plot_path)
            print(f"Generated: {os.path.basename(plot_path)}")
        
        # Efficiency analysis
        plot_path = plot_efficiency_analysis(df, plots_dir)
        if plot_path:
            generated_plots.append(plot_path)
            print(f"Generated: {os.path.basename(plot_path)}")
        
        # Class distribution analysis
        plot_path = plot_class_distribution_analysis(df, plots_dir)
        if plot_path:
            generated_plots.append(plot_path)
            print(f"Generated: {os.path.basename(plot_path)}")
        
        # Additional plots for validation accuracy if available
        if 'val_acc' in df.columns:
            plot_path = plot_accuracy_vs_labeled_size(df, plots_dir, 'val_acc', ' (Validation)')
            if plot_path:
                generated_plots.append(plot_path)
                print(f"Generated: {os.path.basename(plot_path)}")
    
    except Exception as e:
        print(f"Error generating plots: {e}")
    
    print(f"Generated {len(generated_plots)} plots in {plots_dir}")
    return generated_plots


if __name__ == '__main__':
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate plots from benchmark results')
    parser.add_argument('--results_csv', required=True, help='Path to benchmark_summary.csv')
    parser.add_argument('--output_dir', required=True, help='Output directory for plots')
    
    args = parser.parse_args()
    
    # Load data
    df = pd.read_csv(args.results_csv)
    
    # Generate plots
    plots = create_benchmark_plots(df, args.output_dir)
    
    print(f"Generated {len(plots)} plots:")
    for plot in plots:
        print(f"  - {plot}")
