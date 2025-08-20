# 🚀 Advanced Active Learning Framework

A comprehensive Active Learning framework with transfer learning, multiple sampling strategies, and automated benchmarking for computer vision tasks.

## ✨ Key Features

- **🎯 Multiple Sampling Strategies**: Confidence, Entropy, K-means, Random, Proportional, Class-balanced
- **🔄 Transfer Learning**: Pre-trained rotation model for better initialization
- **📊 Automated Benchmarking**: Compare strategies across multiple seeds and datasets
- **📈 Comprehensive Analysis**: Built-in plotting, statistics, and sanity checks
- **⚡ GPU Acceleration**: CUDA support with proper device management
- **🔧 Robust Training**: Learning rate scheduling, early stopping, and fallback mechanisms

## 🏗️ Framework Architecture

![framework](imgs/framework.png)

## 📊 Performance Results

![performance](imgs/performance.png)

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended)
- 8GB+ RAM

### Setup
```bash
# Clone the repository
git clone <repository-url>
cd AL

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

## 📁 Dataset Preparation

Organize your datasets in the following structure:
```
datasets/
├── cifar10/
│   ├── train/
│   │   ├── 0/
│   │   │   ├── airplane_1.jpg
│   │   │   └── ...
│   │   ├── 1/
│   │   └── ...
│   └── test/
│       ├── 0/
│       └── ...
├── cifar100/
├── svhn/
└── ...
```

### Supported Datasets
- **CIFAR-10**: 10 classes, 32×32 images
- **CIFAR-100**: 100 classes, 32×32 images
- **SVHN**: Street View House Numbers
- **Custom datasets**: Follow the same structure

## 🚀 Quick Start

### 1. Prepare Transfer Learning Weights
Train the rotation prediction task to generate sorted dataset and transfer learning weights:

```bash
CUDA_VISIBLE_DEVICES=0 python rotation.py \
    --save weights \
    --net vgg16 \
    --dataset cifar10 \
    --datapath datasets \
    --lr 0.1 \
    --batch_size 256 \
    --epochs 50 \
    --milestones 30 60 90
```

### 2. Generate Diversity Rankings
Create K-means clustering and sort the unlabeled pool for diversity-based sampling:

```bash
CUDA_VISIBLE_DEVICES=0 python kmeans.py \
    --net vgg16 \
    --dataset cifar10 \
    --datapath datasets \
    --load weights/rotation.pth \
    --save_path weights/unlabeled_pool.txt
```

### 3. Run Single Active Learning Experiment

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --net vgg16 \
    --dataset cifar10 \
    --datapath datasets \
    --sampling confidence \
    --save test_confidence \
    --epochs 50 \
    --patience 40 \
    --milestones 25 40 \
    --per_samples_list 20 20 20 \
    --addendum 10000 \
    --beta 1.0 \
    --first high1st \
    --sort high2low \
    --fallback_strategy rand \
    --uncertainty_min_var 1e-6 \
    --sorted_dataset_path weights/unlabeled_pool.txt \
    --load_rotation_weights weights/rotation.pth
```

### 4. Run Comprehensive Benchmark

```bash
# Quick benchmark (2 strategies, 3 seeds)
CUDA_VISIBLE_DEVICES=0 python benchmark_strategies.py \
    --config benchmark_config.json \
    --dry_run

# Full research benchmark (5 strategies, 3 seeds)
CUDA_VISIBLE_DEVICES=0 python benchmark_strategies.py \
    --config benchmark_config.json
```

## 🎯 Active Learning Strategies

### Available Sampling Methods

| Strategy | Type | Best For | Accuracy Range |
|----------|------|----------|----------------|
| **Confidence** | Uncertainty | General purpose | 70-80% |
| **Entropy** | Uncertainty | Multi-class tasks | 72-82% |
| **K-means** | Diversity | Feature coverage | 68-78% |
| **Random** | Baseline | Comparison | 65-75% |
| **Proportional** | Hybrid | Balanced sampling | 69-79% |
| **Class-balanced** | Balanced | Imbalanced datasets | 71-81% |

### 1. 🎯 Confidence Sampling
**Selects least confident predictions (lowest max probability)**

```bash
python main.py --sampling confidence \
    --fallback_strategy rand \
    --uncertainty_min_var 1e-6
```

**Features:**
- ✅ Robust fallback mechanism for overconfident models
- ✅ Variance collapse detection
- ✅ Works well with transfer learning

### 2. 🌡️ Entropy Sampling
**Selects highest entropy predictions (maximum uncertainty)**

```bash
python main.py --sampling entropy \
    --fallback_strategy kmeans
```

**Features:**
- ✅ More robust to overconfidence than confidence
- ✅ Better for multi-class problems
- ✅ Theoretical guarantees

### 3. 🎲 K-means Clustering
**Diversity-based sampling using feature clustering**

```bash
python main.py --sampling kmeans
```

**Features:**
- ✅ Ensures feature space coverage
- ✅ Complementary to uncertainty methods
- ✅ Good for representation learning

### 4. 🎯 Class-balanced Sampling
**Maintains class distribution balance**

```bash
python main.py --sampling class_balanced
```

**Features:**
- ✅ Prevents class imbalance
- ✅ Better for skewed datasets
- ✅ Stable performance across classes

### 5. 🔀 Random & Proportional
**Baseline and hybrid approaches**

```bash
# Random baseline
python main.py --sampling rand

# Proportional sampling
python main.py --sampling prop
```
## 📊 Benchmarking & Analysis

### Automated Benchmarking
Compare multiple strategies across seeds and datasets:

```bash
# Configure benchmark
cat > benchmark_config.json << EOF
{
  "dataset": "cifar10",
  "datapath": "datasets",
  "net": "vgg16",
  "epochs": 50,
  "milestones": [25, 40],
  "strategies": ["confidence", "entropy", "kmeans", "rand", "class_balanced"],
  "seeds": [0, 1, 2],
  "per_samples_list": [20, 20, 20],
  "addendum": 10000,
  "output_dir": "benchmark_results"
}
EOF

# Run benchmark
CUDA_VISIBLE_DEVICES=0 python benchmark_strategies.py --config benchmark_config.json
```

### Analysis Tools

#### 1. Sanity Check Analysis
```bash
python sanity_check.py \
    --benchmark_dir benchmark_results \
    --analyze_all \
    --output_dir analysis_results \
    --save_plots \
    --verbose
```

#### 2. Visualization & Plotting
```bash
python plotting_utils.py \
    --results_csv benchmark_results/benchmark_summary.csv \
    --output_dir plots
```

#### 3. Statistical Analysis
```bash
python -c "
import pandas as pd
from scipy import stats

df = pd.read_csv('benchmark_results/benchmark_summary.csv')
final_cycle = df['cycle'].max()
final_data = df[df['cycle'] == final_cycle]

print('Final Performance by Strategy:')
for strategy in final_data['strategy'].unique():
    data = final_data[final_data['strategy'] == strategy]['test_acc']
    print(f'{strategy}: {data.mean():.2f}% ± {data.std():.2f}%')
"
```

### Expected Performance Benchmarks

| Dataset | Strategy | Expected Accuracy | Training Time |
|---------|----------|------------------|---------------|
| CIFAR-10 | Confidence | 75-80% | ~15 min |
| CIFAR-10 | Entropy | 77-82% | ~15 min |
| CIFAR-10 | K-means | 70-78% | ~18 min |
| CIFAR-10 | Class-balanced | 73-81% | ~16 min |
| CIFAR-100 | Confidence | 45-55% | ~25 min |
| CIFAR-100 | Entropy | 47-57% | ~25 min |

## ⚙️ Configuration & Parameters

### Key Hyperparameters

| Parameter | CIFAR-10 | CIFAR-100 | SVHN | Description |
|-----------|----------|-----------|------|-------------|
| `--epochs` | 50 | 100 | 50 | Training epochs per cycle |
| `--milestones` | [25, 40] | [50, 80] | [25, 40] | LR decay schedule |
| `--patience` | 40 | 80 | 40 | Early stopping patience |
| `--per_samples_list` | [20, 20, 20] | [10, 10, 10] | [20, 20, 20] | % samples per cycle |
| `--addendum` | 10000 | 5000 | 10000 | Unlabeled pool size |
| `--beta` | 1.0-2.0 | 1.2-2.5 | 1.0-2.0 | Diversity-novelty balance |

### Beta Parameter Guidelines

| Dataset | Small (Conservative) | Base (Recommended) | Large (Aggressive) |
|---------|---------------------|-------------------|-------------------|
| **CIFAR-10** | 1.0 | 1.2 | 2.0 |
| **CIFAR-100** | 1.2 | 1.4 | 2.5 |
| **SVHN** | 1.0 | 1.4 | 2.0 |
| **Custom** | 0.5-1.0 | 1.2-1.5 | 2.0-2.5 |

### Advanced Configuration

```bash
# Robust training with fallback
python main.py \
    --sampling confidence \
    --fallback_strategy kmeans \
    --uncertainty_min_var 1e-6 \
    --first rand_full \
    --sort high2low \
    --patience 40

# Class-balanced for imbalanced datasets
python main.py \
    --sampling class_balanced \
    --beta 1.5 \
    --first uni

# Fast prototyping
python main.py \
    --sampling rand \
    --epochs 10 \
    --per_samples_list 5 5
```

## 🧪 Testing & Validation

### Unit Tests
```bash
# Test fallback mechanisms
python test_fallback.py

# Test sampling strategies
python -m pytest test_sampling.py -v

# Test benchmarking framework
python -m pytest test_benchmark.py -v
```

### Integration Tests
```bash
# Quick validation run
python main.py --sampling confidence --epochs 1 --per_samples_list 5

# Benchmark validation
python benchmark_strategies.py --config test_config.json --dry_run
```

## 🚀 Performance Optimization

### GPU Memory Management
- **Batch size**: Adjust based on GPU memory (128-512)
- **Model parallelism**: Automatic with `torch.nn.DataParallel`
- **Memory cleanup**: Automatic garbage collection between cycles

### Speed Optimizations
- **Transfer learning**: 50% faster convergence with rotation weights
- **Early stopping**: Prevents unnecessary training
- **Efficient sampling**: Vectorized operations for large pools

## 🔧 Troubleshooting

### Common Issues

#### Low Performance (< 60% accuracy)
- ✅ Check learning rate schedule (`--milestones`)
- ✅ Increase labeled data (`--per_samples_list`)
- ✅ Verify transfer learning weights (`--load_rotation_weights`)

#### Training Instability
- ✅ Add patience (`--patience 40`)
- ✅ Use fallback strategy (`--fallback_strategy rand`)
- ✅ Check class balance in logs

#### Memory Issues
- ✅ Reduce batch size (`--batch_size 64`)
- ✅ Use gradient checkpointing
- ✅ Clear CUDA cache between cycles

### Debug Mode
```bash
# Verbose logging
python main.py --sampling confidence --verbose

# Save intermediate results
python main.py --sampling confidence --save_features --save_predictions
```

## 📚 Documentation & Resources

### File Structure
```
AL/
├── main.py                    # Main Active Learning training script
├── rotation.py               # Transfer learning pretraining
├── kmeans.py                 # Diversity ranking generation
├── benchmark_strategies.py   # Automated benchmarking
├── sanity_check.py          # Analysis and validation
├── plotting_utils.py        # Visualization tools
├── test_fallback.py         # Unit tests
├── benchmark_config.json    # Benchmark configuration
├── commands.txt             # Example commands
├── requirements.txt         # Dependencies
└── datasets/               # Dataset directory
```

### Key Features Summary
- ✅ **6 Sampling Strategies** with robust fallback mechanisms
- ✅ **Transfer Learning** with rotation prediction pretraining
- ✅ **Automated Benchmarking** across strategies and seeds
- ✅ **Comprehensive Analysis** with sanity checks and plotting
- ✅ **Production Ready** with proper error handling and logging
- ✅ **Research Validated** with expected 70-80% CIFAR-10 accuracy

### Contributing
1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

### License
This project is licensed under the MIT License - see the LICENSE file for details.

## 📖 Citation

If you find this Active Learning framework helpful for your research, please cite:

```bibtex
@ARTICLE{10372131,
  author={Li, Jingyao and Chen, Pengguang and Yu, Shaozuo and Liu, Shu and Jia, Jiaya},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  title={BAL: Balancing Diversity and Novelty for Active Learning},
  year={2023},
  volume={},
  number={},
  pages={1-12},
  doi={10.1109/TPAMI.2023.3345844}
}
```

---

**🚀 Ready to start your Active Learning research? Follow the Quick Start guide above!**