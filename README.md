# Active Transfer Learning Implementation

## Method
![framework](imgs/framework.png)

## Performance
![performance](imgs/performance.png)

## Experiment Setting
Install the requirements
```bash
pip install -r requirements.txt
```

Prepare the dataset in the following format
```
- DATA_PATH
    - DATASET
        - train
            - CLS
                - *.jpg
        - test
            - CLS
                - *.jpg
```
e.g.
```
- data
    - cifar10
        - train
            - 0 
                - airplane_3.jpg
                - airplane_10.jpg
                ...
            - 1 
            ...
            - 9
        - test
            - 0
            ...
            - 9
    - caltech101
        - train
        - test
    - svhn 
        - train
        - test
    ...
```

## Active Learning
1. To train the rotation predition task on the unlabeled set. This step will generate the ```SORTED_DATASET_PATH```.
```
python rotation.py \
    --save $SAVE \
    --net vgg16 \
    --dataset cifar10 \
    --datapath $DATA_PATH \
    --lr 0.1 \
    --batch_size 256
```

2. To kmeans cluster pretext features and sort the unlabeled pool. ```LOAD_DIR``` refers to your pretrained weights.
```
python kmeans.py \
    --net vgg16 \
    --dataset cifar10 \
    --datapath $DATA_PATH \
    --load $LOAD_DIR 
```

3. To train and evaluate on active learning task:
```
python main.py \
    --net vgg16 \
    --dataset cifar10 \
    --datapath $DATA_PATH \
    --per_samples_list 10 10 10 10 10 10 10 10 10 10 \ # change it according to your AL setting
    --addendum 5000 \                                  # change it according to your AL setting
    --save $SAVE \
    --beta 1.0 \
    --milestone 30 60 90 \
    --sort high2low \
    --sampling confidence \
    --first high1st \
    --lr 0.1 \
    --sorted_dataset_path $SORTED_DATASET_PATH
```

## Sampling Strategies & Rationale

This section provides detailed information about the implemented active learning sampling strategies, their theoretical foundations, and practical considerations.

### Available Strategies

#### 1. Confidence Sampling (`confidence`)
**Theory**: Selects samples with the lowest maximum class probability (least confident predictions).
**Rationale**: The model is most uncertain about samples where the highest predicted probability is still low.

**Implementation Details**:
- Computes softmax probabilities for each sample
- Selects samples with minimum `max(P(y|x))`
- Includes variance collapse detection and fallback mechanism

**Edge Cases & Mitigations**:
- **Overconfidence Problem**: When the model becomes overconfident, all predictions have high confidence, leading to low variance in confidence scores
- **Mitigation**: Variance threshold check (`--uncertainty_min_var`) triggers fallback to alternative strategy
- **Fallback Options**: Random sampling or k-means clustering (`--fallback_strategy`)

**Usage**:
```bash
python main.py --sampling confidence --fallback_strategy rand --uncertainty_min_var 1e-6
```

#### 2. Entropy Sampling (`entropy`)
**Theory**: Selects samples with the highest predictive entropy, indicating maximum uncertainty.
**Rationale**: High entropy indicates the model is uncertain across multiple classes.

**Implementation Details**:
- Computes entropy: `H(y|x) = -Σ P(y|x) log P(y|x)`
- Selects samples with maximum entropy
- Includes variance collapse detection

**Edge Cases & Mitigations**:
- **Uniform Predictions**: When model outputs uniform distributions for all samples
- **Mitigation**: Same variance-based fallback mechanism as confidence sampling
- **Theoretical Advantage**: More robust to overconfidence than confidence sampling

**Usage**:
```bash
python main.py --sampling entropy --fallback_strategy kmeans
```

#### 3. K-Means Clustering (`kmeans`)
**Theory**: Diversity-based sampling using feature space clustering to select representative samples.
**Rationale**: Ensures selected samples cover diverse regions of the feature space.

**Implementation Details**:
- Extracts features from the backbone network
- Performs k-means clustering with k = number of samples to select
- Selects samples closest to cluster centers

**Edge Cases & Mitigations**:
- **Insufficient Samples**: When requesting more clusters than available samples
- **Mitigation**: Automatically adjusts k to min(requested_samples, available_samples)
- **Feature Quality**: Performance depends on quality of learned features

**Usage**:
```bash
python main.py --sampling kmeans
```

#### 4. Random Sampling (`rand`)
**Theory**: Uniform random selection without replacement.
**Rationale**: Provides unbiased baseline and fallback option.

**Implementation Details**:
- Uses `np.random.choice` with `replace=False`
- Ensures deterministic results with proper seeding

**Advantages**:
- No model bias
- Computationally efficient
- Reliable fallback option

**Usage**:
```bash
python main.py --sampling rand
```

#### 5. Proportional Per-Class Sampling (`prop`)
**Theory**: Maintains class balance by selecting samples proportionally from each predicted class.
**Rationale**: Prevents class imbalance in the labeled set.

**Implementation Details**:
- Groups samples by predicted class
- Allocates samples proportionally to class representation
- Ensures at least one sample per class when possible
- Selects least confident samples within each class

**Edge Cases & Mitigations**:
- **Missing Classes**: When some classes have no samples in the pool
- **Mitigation**: Redistributes allocation to available classes
- **Small Pools**: Ensures minimum one sample per represented class

**Usage**:
```bash
python main.py --sampling prop
```

### Strategy Selection Guidelines

#### For High-Quality Models:
- **Confidence/Entropy**: Effective when model calibration is good
- **Monitor**: Variance of uncertainty scores to detect overconfidence

#### For Early Training Stages:
- **K-means**: Provides good coverage when model is unreliable
- **Random**: Unbiased baseline for comparison

#### For Class-Imbalanced Datasets:
- **Proportional**: Maintains class balance
- **Monitor**: Class distribution in selected samples

#### For Robust Experiments:
- **Multiple Strategies**: Compare different approaches
- **Fallback Mechanisms**: Ensure reliability across conditions

### Configuration Parameters

#### Variance Threshold (`--uncertainty_min_var`)
- **Purpose**: Detect when uncertainty metrics become uninformative
- **Default**: `1e-6`
- **Tuning**: Increase for stricter fallback triggering, decrease for more tolerance

#### Fallback Strategy (`--fallback_strategy`)
- **Options**: `rand` (random), `kmeans` (clustering)
- **Recommendation**: Use `rand` for speed, `kmeans` for diversity

#### First Cycle Selection (`--first`)
- **Options**: `high1st`, `low1st`, `uni`, `rand`, `rand_full`
- **Impact**: Affects initial labeled set composition
- **Recommendation**: `rand_full` for unbiased start, `high1st` for diversity-first approach

### Monitoring and Diagnostics

#### Variance Analysis
```bash
python sanity_check.py --experiment_dir /path/to/experiment --strategy confidence
```

#### Class Distribution Tracking
- Automatically logged in cycle metrics JSON
- Includes Gini coefficient for imbalance measurement

#### Performance Benchmarking
```bash
python benchmark_strategies.py --config benchmark_config.json
```

## Hyper-parameters

In our paper, we select the optimal ```beta`` by evaluating the results of the first epoch. You can directly utilize our experimental outcomes.

| Beta   | caltech101 | cifar10 | svhn | tinyimagenet |
|--------|------------|---------|------|--------------|
| small  | 0.5        | 1.0     | 1.0  | 0.5          |
| base   | 1.3        | 1.2     | 1.4  | 1.2          |
| large  | 2.5        | 2.0     | 2.0  | 2.5          |

## Benchmarking and Analysis Tools

### Strategy Benchmarking

Compare multiple sampling strategies across identical experimental conditions:

```bash
# Run comprehensive benchmark
python benchmark_strategies.py --config benchmark_config.json

# Custom benchmark
python benchmark_strategies.py \
    --dataset cifar10 \
    --datapath /path/to/data \
    --strategies confidence entropy kmeans rand prop \
    --seeds 0 1 2 3 4 \
    --output_dir benchmark_results
```

**Output**:
- `benchmark_summary.csv`: Detailed results for all experiments
- `benchmark_statistics.csv`: Aggregated statistics by strategy
- `plots/`: Visualization of results
- Individual experiment directories with cycle metrics

### Sanity Checking

Detect potential issues in sampling strategies:

```bash
# Analyze single experiment
python sanity_check.py \
    --experiment_dir /path/to/experiment \
    --strategy confidence

# Analyze entire benchmark
python sanity_check.py \
    --benchmark_dir benchmark_results \
    --analyze_all \
    --output_dir sanity_check_results
```

**Detects**:
- Variance collapse in uncertainty metrics
- Model overconfidence issues
- Class imbalance problems
- Performance degradation patterns

### Visualization

Generate comprehensive plots from benchmark results:

```bash
# Generate all plots
python plotting_utils.py \
    --results_csv benchmark_results/benchmark_summary.csv \
    --output_dir plots

# Available plots:
# - Accuracy vs labeled size curves
# - Strategy comparison boxplots
# - Convergence analysis
# - Variance analysis
# - Efficiency analysis
# - Class distribution heatmaps
```

### Testing

Verify fallback mechanisms and edge case handling:

```bash
# Run unit tests
python test_fallback.py

# Or with pytest
python -m pytest test_fallback.py -v
```

## Citation
If you find our research helpful, kindly cite:
```
@ARTICLE{10372131,
  author={Li, Jingyao and Chen, Pengguang and Yu, Shaozuo and Liu, Shu and Jia, Jiaya},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence}, 
  title={BAL: Balancing Diversity and Novelty for Active Learning}, 
  year={2023},
  volume={},
  number={},
  pages={1-12},
  doi={10.1109/TPAMI.2023.3345844}}
```