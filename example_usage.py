#!/usr/bin/env python3
"""
Example usage script for Active Learning benchmarking and analysis.

This script demonstrates how to use the various tools provided for
benchmarking, analysis, and visualization of active learning strategies.

Usage:
    python example_usage.py --mode benchmark
    python example_usage.py --mode analyze
    python example_usage.py --mode visualize
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def run_command(cmd, description):
    """Run a command and handle errors."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print("✅ Success!")
        if result.stdout:
            print("Output:", result.stdout[-500:])  # Last 500 chars
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed with error: {e}")
        if e.stderr:
            print("Error:", e.stderr[-500:])
        return False


def benchmark_example():
    """Example of running a comprehensive benchmark."""
    print("🚀 Running Active Learning Strategy Benchmark")
    
    # Check if required files exist
    if not os.path.exists('main.py'):
        print("❌ main.py not found. Please run from the project root directory.")
        return False
    
    # Create a minimal benchmark configuration
    config = {
        "dataset": "cifar10",
        "datapath": "DATAPATH",
        "net": "vgg16",
        "epochs": 5,  # Reduced for example
        "strategies": ["confidence", "entropy", "rand"],
        "seeds": [0, 1],  # Reduced for example
        "per_samples_list": [10, 10, 10],  # Reduced cycles
        "output_dir": "example_benchmark_results",
        "dry_run": False
    }
    
    import json
    config_path = "example_config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"Created example configuration: {config_path}")
    
    # Run benchmark
    cmd = ["python", "benchmark_strategies.py", "--config", config_path]
    success = run_command(cmd, "Strategy Benchmark")
    
    if success:
        print("\n📊 Benchmark completed! Check 'example_benchmark_results/' for results.")
        
        # List generated files
        results_dir = Path("example_benchmark_results")
        if results_dir.exists():
            print("\nGenerated files:")
            for file in results_dir.rglob("*"):
                if file.is_file():
                    print(f"  - {file}")
    
    return success


def analysis_example():
    """Example of running sanity checks and analysis."""
    print("🔍 Running Sanity Check Analysis")
    
    # Check if benchmark results exist
    results_dir = "example_benchmark_results"
    if not os.path.exists(results_dir):
        print(f"❌ Benchmark results not found at {results_dir}")
        print("Please run benchmark example first: python example_usage.py --mode benchmark")
        return False
    
    # Run sanity check on benchmark results
    cmd = [
        "python", "sanity_check.py",
        "--benchmark_dir", results_dir,
        "--analyze_all",
        "--output_dir", "example_sanity_results"
    ]
    
    success = run_command(cmd, "Sanity Check Analysis")
    
    if success:
        print("\n🔍 Analysis completed! Check 'example_sanity_results/' for detailed reports.")
        
        # Show summary if available
        summary_file = Path("example_sanity_results/benchmark_sanity_summary.json")
        if summary_file.exists():
            import json
            with open(summary_file) as f:
                summary = json.load(f)
            
            print("\n📋 Analysis Summary:")
            print(f"  Total Experiments: {summary.get('total_experiments', 0)}")
            print(f"  Overall Issues: {summary.get('overall_issues', 0)}")
            print(f"  Overall Warnings: {summary.get('overall_warnings', 0)}")
    
    return success


def visualization_example():
    """Example of generating visualizations."""
    print("📈 Generating Visualizations")
    
    # Check if benchmark results exist
    summary_file = "example_benchmark_results/benchmark_summary.csv"
    if not os.path.exists(summary_file):
        print(f"❌ Benchmark summary not found at {summary_file}")
        print("Please run benchmark example first: python example_usage.py --mode benchmark")
        return False
    
    # Generate plots
    cmd = [
        "python", "plotting_utils.py",
        "--results_csv", summary_file,
        "--output_dir", "example_plots"
    ]
    
    success = run_command(cmd, "Plot Generation")
    
    if success:
        print("\n📈 Plots generated! Check 'example_plots/' for visualizations.")
        
        # List generated plots
        plots_dir = Path("example_plots")
        if plots_dir.exists():
            plot_files = list(plots_dir.glob("*.png"))
            if plot_files:
                print("\nGenerated plots:")
                for plot in plot_files:
                    print(f"  - {plot.name}")
            else:
                print("No plot files found.")
    
    return success


def test_example():
    """Example of running tests."""
    print("🧪 Running Tests")
    
    # Run fallback mechanism tests
    cmd = ["python", "test_fallback.py"]
    success = run_command(cmd, "Fallback Mechanism Tests")
    
    if success:
        print("\n✅ All tests passed!")
    else:
        print("\n❌ Some tests failed. Check the output above for details.")
    
    return success


def full_pipeline_example():
    """Run the complete pipeline example."""
    print("🔄 Running Complete Active Learning Analysis Pipeline")
    
    steps = [
        ("Benchmark", benchmark_example),
        ("Analysis", analysis_example),
        ("Visualization", visualization_example),
        ("Testing", test_example)
    ]
    
    results = {}
    
    for step_name, step_func in steps:
        print(f"\n{'='*80}")
        print(f"STEP: {step_name}")
        print(f"{'='*80}")
        
        try:
            results[step_name] = step_func()
        except Exception as e:
            print(f"❌ Step {step_name} failed with exception: {e}")
            results[step_name] = False
    
    # Summary
    print(f"\n{'='*80}")
    print("PIPELINE SUMMARY")
    print(f"{'='*80}")
    
    for step_name, success in results.items():
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"{step_name:15} {status}")
    
    total_success = all(results.values())
    print(f"\nOverall Result: {'✅ SUCCESS' if total_success else '❌ PARTIAL SUCCESS'}")
    
    if total_success:
        print("\n🎉 Complete pipeline executed successfully!")
        print("\nGenerated outputs:")
        print("  - example_benchmark_results/: Benchmark results and metrics")
        print("  - example_sanity_results/: Analysis reports")
        print("  - example_plots/: Visualization plots")
    
    return total_success


def main():
    parser = argparse.ArgumentParser(description='Active Learning Example Usage')
    parser.add_argument('--mode', choices=['benchmark', 'analyze', 'visualize', 'test', 'full'],
                       default='full', help='Example mode to run')
    
    args = parser.parse_args()
    
    print("🎯 Active Learning Tools Example Usage")
    print(f"Mode: {args.mode}")
    
    if args.mode == 'benchmark':
        success = benchmark_example()
    elif args.mode == 'analyze':
        success = analysis_example()
    elif args.mode == 'visualize':
        success = visualization_example()
    elif args.mode == 'test':
        success = test_example()
    elif args.mode == 'full':
        success = full_pipeline_example()
    else:
        print(f"Unknown mode: {args.mode}")
        success = False
    
    if success:
        print(f"\n🎉 Example '{args.mode}' completed successfully!")
        sys.exit(0)
    else:
        print(f"\n💥 Example '{args.mode}' encountered issues.")
        sys.exit(1)


if __name__ == '__main__':
    main()
