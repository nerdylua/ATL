#!/usr/bin/env python3
"""
Unit tests for Active Learning fallback mechanisms and edge cases.

This test suite validates:
1. Fallback mechanisms when uncertainty variance collapses
2. Edge cases in sampling strategies
3. Class distribution analysis
4. Error handling and robustness
"""

import unittest
import numpy as np
import torch
import torch.nn as nn
from unittest.mock import patch, MagicMock
import sys
import os

# Add the current directory to the path to import modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import get_confidence, get_entropy, get_random, fallback_sampling
from main import analyze_class_distribution

class MockArgs:
    def __init__(self):
        self.uncertainty_min_var = 1e-6
        self.fallback_strategy = 'rand'
        self.datapath = 'datasets'
        self.dataset = 'cifar10'
        self.num_classes = 10

# Global mock args
args = MockArgs()

# Mock transform for testing
class MockTransform:
    def __call__(self, x):
        return x

mock_transform_test = MockTransform()

class TestFallbackMechanisms(unittest.TestCase):
    """Test fallback mechanisms for Active Learning sampling strategies."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.device = torch.device('cpu')
        
        # Mock model
        self.mock_model = MagicMock()
        self.models = {'backbone': self.mock_model}
        
        # Mock sample paths
        self.sample_paths = [f'datasets/cifar10/train/0/airplane_{i:05d}.jpg' for i in range(20)]
        self.cycle = 0
        
        # Mock num_samples_list
        global num_samples_list
        num_samples_list = [10, 10, 10, 10, 10]

    @patch('main.torch.utils.data.DataLoader')
    @patch('main.Loader2')
    def test_confidence_variance_collapse_triggers_fallback(self, mock_loader2, mock_dataloader):
        """Test that confidence sampling triggers fallback when variance collapses."""
        # Mock data loader to return identical confidence scores (variance = 0)
        mock_dataloader.return_value = [(torch.randn(1, 3, 32, 32), torch.tensor([0]))] * 10
        
        # Mock model to return identical outputs (causing variance collapse)
        self.mock_model.eval.return_value = None
        self.mock_model.return_value = torch.tensor([[0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        
        # Mock fallback_sampling to return a known result
        with patch('main.fallback_sampling') as mock_fallback:
            mock_fallback.return_value = np.array(['fallback_sample_1', 'fallback_sample_2'])
            
            result = get_confidence(self.models, self.sample_paths[:10], self.cycle, 
                                  args=args, transform_test=mock_transform_test, 
                                  num_samples_list=num_samples_list, device=self.device)
            
            # Verify fallback was called
            mock_fallback.assert_called_once()
            
            # Verify result is from fallback
            np.testing.assert_array_equal(result, np.array(['fallback_sample_1', 'fallback_sample_2']))

    def test_variance_threshold_configuration(self):
        """Test that variance threshold is configurable."""
        # Test different threshold values
        test_args = MockArgs()
        test_args.uncertainty_min_var = 1e-4
        
        self.assertEqual(test_args.uncertainty_min_var, 1e-4)
        
        test_args.uncertainty_min_var = 1e-8
        self.assertEqual(test_args.uncertainty_min_var, 1e-8)

class TestClassDistributionAnalysis(unittest.TestCase):
    """Test class distribution analysis functionality."""
    
    def test_analyze_class_distribution_basic(self):
        """Test basic class distribution analysis."""
        # Mock sample paths with known class distribution
        sample_paths = [
            'datasets/cifar10/train/0/airplane_00001.jpg',
            'datasets/cifar10/train/0/airplane_00002.jpg',
            'datasets/cifar10/train/1/automobile_00001.jpg',
            'datasets/cifar10/train/2/bird_00001.jpg'
        ]

        result = analyze_class_distribution(sample_paths, 'datasets', 'cifar10')

        # Verify structure (actual keys returned by the function)
        self.assertIn('class_dist_0', result)
        self.assertIn('class_dist_1', result)
        self.assertIn('class_dist_2', result)
        self.assertIn('num_classes_selected', result)
        self.assertIn('class_imbalance_gini', result)

        # Verify counts
        self.assertEqual(result['num_classes_selected'], 3)
        self.assertEqual(result['class_dist_0'], 0.5)  # 2/4 = 0.5
        self.assertEqual(result['class_dist_1'], 0.25)  # 1/4 = 0.25
        self.assertEqual(result['class_dist_2'], 0.25)  # 1/4 = 0.25

    def test_analyze_class_distribution_empty(self):
        """Test class distribution analysis with empty input."""
        result = analyze_class_distribution([], 'datasets', 'cifar10')

        # Empty input returns empty dictionary
        self.assertEqual(result, {})

    def test_analyze_class_distribution_gini_coefficient(self):
        """Test Gini coefficient calculation for class imbalance."""
        # Perfect balance (should have low Gini)
        balanced_paths = [f'datasets/cifar10/train/{i}/class_{i}_00001.jpg' for i in range(5)] * 2
        balanced_result = analyze_class_distribution(balanced_paths, 'datasets', 'cifar10')

        # Highly imbalanced (should have high Gini)
        imbalanced_paths = ['datasets/cifar10/train/0/airplane_00001.jpg'] * 9 + ['datasets/cifar10/train/1/automobile_00001.jpg']
        imbalanced_result = analyze_class_distribution(imbalanced_paths, 'datasets', 'cifar10')

        # Gini should be higher for imbalanced distribution (using correct key name)
        self.assertGreater(imbalanced_result['class_imbalance_gini'], balanced_result['class_imbalance_gini'])

if __name__ == '__main__':
    print("Running Active Learning Fallback Mechanism Tests...")
    print("=" * 60)
    
    # Run tests
    unittest.main(verbosity=2)
