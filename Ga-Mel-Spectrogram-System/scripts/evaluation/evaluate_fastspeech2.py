#!/usr/bin/env python3
"""
FastSpeech2 Mel-Spectrogram Model Evaluation Script
Evaluates phoneme-to-mel-spectrogram generation quality
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
import argparse
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Import model architecture components (same as training)
import sys
sys.path.append('scripts/training')

# ============================================================================
# EVALUATION METRICS
# ============================================================================

class MelSpectrogramMetrics:
    """Comprehensive metrics for mel-spectrogram evaluation"""
    
    @staticmethod
    def mel_cepstral_distortion(pred, target):
        """
        Mel-Cepstral Distortion (MCD) - standard metric for speech quality
        Lower is better
        """
        # Ensure same shape
        min_frames = min(pred.shape[0], target.shape[0])
        pred = pred[:min_frames]
        target = target[:min_frames]
        
        # Calculate MCD
        diff = pred - target
        mcd = np.sqrt(np.sum(diff ** 2, axis=1))
        return np.mean(mcd)
    
    @staticmethod
    def mean_squared_error(pred, target):
        """MSE between predicted and target mel-spectrograms"""
        min_frames = min(pred.shape[0], target.shape[0])
        pred = pred[:min_frames]
        target = target[:min_frames]
        
        return np.mean((pred - target) ** 2)
    
    @staticmethod
    def mean_absolute_error(pred, target):
        """MAE between predicted and target mel-spectrograms"""
        min_frames = min(pred.shape[0], target.shape[0])
        pred = pred[:min_frames]
        target = target[:min_frames]
        
        return np.mean(np.abs(pred - target))
    
    @staticmethod
    def frame_length_error(pred, target):
        """Difference in sequence lengths (frames)"""
        return abs(pred.shape[0] - target.shape[0])
    
    @staticmethod
    def spectral_convergence(pred, target):
        """Spectral convergence - measures reconstruction quality"""
        min_frames = min(pred.shape[0], target.shape[0])
        pred = pred[:min_frames]
        target = target[:min_frames]
        
        numerator = np.linalg.norm(target - pred, ord='fro')
        denominator = np.linalg.norm(target, ord='fro')
        
        return numerator / (denominator + 1e-8)

# ============================================================================
# MODEL LOADER
# ============================================================================

def load_model_and_config(checkpoint_path, device):
    """Load model from checkpoint"""
    print(f"Loading checkpoint from: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Extract model configuration
    if 'model_config' in checkpoint:
        config = checkpoint['model_config']
    else:
        # Default configuration if not saved
        config = {
            'd_model': 256,
            'num_layers': 4,
            'num_heads': 4,
            'd_ff': 1024,
            'mel_channels': 80
        }
        print("Warning: Model config not found in checkpoint, using defaults")
    
    # Get vocabulary size
    vocab_size = checkpoint.get('vocab_size', 71)
    
    # Import and initialize model
    from ga_fastspeech2_training import GaFastSpeech2
    
    model = GaFastSpeech2(
        vocab_size=vocab_size,
        d_model=config['d_model'],
        num_layers=config['num_layers'],
        num_heads=config['num_heads'],
        d_ff=config['d_ff'],
        mel_channels=config['mel_channels']
    ).to(device)
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Model loaded successfully")
    print(f"Epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Validation Loss: {checkpoint.get('loss', 'unknown'):.4f}")
    
    return model, config, vocab_size

# ============================================================================
# EVALUATION DATASET
# ============================================================================

class EvaluationDataset:
    """Dataset for evaluation with detailed metrics tracking"""
    
    def __init__(self, csv_file, vocab_file):
        self.data = pd.read_csv(csv_file)
        
        # Load vocabulary
        with open(vocab_file, 'r', encoding='utf-8') as f:
            vocab_data = json.load(f)
        self.phoneme_vocab = vocab_data['vocab']
        
        print(f"Evaluation dataset: {len(self.data)} samples")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # Load target mel-spectrogram
        mel_target = np.load(row['mel_file'])
        if mel_target.shape[1] != 80:
            mel_target = mel_target.T
        
        # Convert phonemes to IDs
        phonemes = row['phonemes'].split()
        phoneme_ids = [self.phoneme_vocab['<sos>']]
        phoneme_ids.extend([
            self.phoneme_vocab.get(p, self.phoneme_vocab['<unk>']) 
            for p in phonemes
        ])
        phoneme_ids.append(self.phoneme_vocab['<eos>'])
        
        return {
            'sample_id': row['sample_id'],
            'phoneme_ids': torch.tensor(phoneme_ids, dtype=torch.long),
            'mel_target': mel_target,
            'text': row['text'],
            'phonemes': row['phonemes'],
            'duration': row['duration_seconds']
        }

# ============================================================================
# EVALUATION ENGINE
# ============================================================================

class ModelEvaluator:
    """Complete evaluation pipeline for FastSpeech2"""
    
    def __init__(self, model, device, vocab_file):
        self.model = model
        self.device = device
        self.metrics = MelSpectrogramMetrics()
        
        # Load vocabulary for inference
        with open(vocab_file, 'r', encoding='utf-8') as f:
            vocab_data = json.load(f)
        self.phoneme_vocab = vocab_data['vocab']
    
    def predict(self, phoneme_ids):
        """Generate mel-spectrogram from phoneme sequence"""
        self.model.eval()
        
        with torch.no_grad():
            phoneme_ids = phoneme_ids.unsqueeze(0).to(self.device)
            
            # Forward pass
            outputs = self.model(phoneme_ids, durations=None, mel_max_length=None)
            
            # Get mel output
            mel_output = outputs['mel_outputs'].cpu().numpy()[0]  # (frames, mel_bins)
            
        return mel_output
    
    def evaluate_sample(self, sample):
        """Evaluate single sample"""
        # Generate prediction
        mel_pred = self.predict(sample['phoneme_ids'])
        mel_target = sample['mel_target']
        
        # Calculate metrics
        metrics = {
            'sample_id': sample['sample_id'],
            'text': sample['text'],
            'phonemes': sample['phonemes'],
            'duration': sample['duration'],
            'pred_frames': mel_pred.shape[0],
            'target_frames': mel_target.shape[0],
            'mcd': self.metrics.mel_cepstral_distortion(mel_pred, mel_target),
            'mse': self.metrics.mean_squared_error(mel_pred, mel_target),
            'mae': self.metrics.mean_absolute_error(mel_pred, mel_target),
            'frame_error': self.metrics.frame_length_error(mel_pred, mel_target),
            'spectral_conv': self.metrics.spectral_convergence(mel_pred, mel_target)
        }
        
        return metrics, mel_pred, mel_target
    
    def evaluate_dataset(self, dataset, num_samples=None):
        """Evaluate entire dataset"""
        results = []
        
        if num_samples is None:
            num_samples = len(dataset)
        
        print(f"\nEvaluating {num_samples} samples...")
        
        for idx in tqdm(range(num_samples)):
            sample = dataset[idx]
            metrics, mel_pred, mel_target = self.evaluate_sample(sample)
            results.append(metrics)
        
        return results
    
    def generate_report(self, results):
        """Generate comprehensive evaluation report"""
        df = pd.DataFrame(results)
        
        report = {
            'overall_metrics': {
                'total_samples': len(df),
                'mean_mcd': float(df['mcd'].mean()),
                'std_mcd': float(df['mcd'].std()),
                'mean_mse': float(df['mse'].mean()),
                'mean_mae': float(df['mae'].mean()),
                'mean_frame_error': float(df['frame_error'].mean()),
                'mean_spectral_conv': float(df['spectral_conv'].mean())
            },
            'duration_analysis': self._analyze_by_duration(df),
            'phoneme_length_analysis': self._analyze_by_phoneme_length(df),
            'best_samples': self._get_best_samples(df, n=5),
            'worst_samples': self._get_worst_samples(df, n=5)
        }
        
        return report
    
    def _analyze_by_duration(self, df):
        """Analyze metrics by duration bins"""
        duration_bins = pd.cut(df['duration'], bins=5)
        
        analysis = {}
        for bin_label in duration_bins.cat.categories:
            bin_data = df[duration_bins == bin_label]
            if len(bin_data) > 0:
                analysis[str(bin_label)] = {
                    'count': len(bin_data),
                    'mean_mcd': float(bin_data['mcd'].mean()),
                    'mean_frame_error': float(bin_data['frame_error'].mean())
                }
        
        return analysis
    
    def _analyze_by_phoneme_length(self, df):
        """Analyze metrics by phoneme sequence length"""
        df['phoneme_count'] = df['phonemes'].str.split().str.len()
        
        length_bins = pd.cut(df['phoneme_count'], bins=5)
        
        analysis = {}
        for bin_label in length_bins.cat.categories:
            bin_data = df[length_bins == bin_label]
            if len(bin_data) > 0:
                analysis[str(bin_label)] = {
                    'count': len(bin_data),
                    'mean_mcd': float(bin_data['mcd'].mean()),
                    'mean_mae': float(bin_data['mae'].mean())
                }
        
        return analysis
    
    def _get_best_samples(self, df, n=5):
        """Get best performing samples"""
        best = df.nsmallest(n, 'mcd')
        return best[['sample_id', 'text', 'mcd', 'frame_error']].to_dict('records')
    
    def _get_worst_samples(self, df, n=5):
        """Get worst performing samples"""
        worst = df.nlargest(n, 'mcd')
        return worst[['sample_id', 'text', 'mcd', 'frame_error']].to_dict('records')

# ============================================================================
# VISUALIZATION
# ============================================================================

def visualize_sample_comparison(mel_pred, mel_target, sample_info, output_path):
    """Visualize predicted vs target mel-spectrograms"""
    fig, axes = plt.subplots(3, 1, figsize=(15, 10))
    
    # Target mel-spectrogram
    im1 = axes[0].imshow(mel_target.T, aspect='auto', origin='lower', cmap='viridis')
    axes[0].set_title(f'Target Mel-Spectrogram\nText: {sample_info["text"][:50]}...')
    axes[0].set_ylabel('Mel Frequency Bins')
    plt.colorbar(im1, ax=axes[0])
    
    # Predicted mel-spectrogram
    im2 = axes[1].imshow(mel_pred.T, aspect='auto', origin='lower', cmap='viridis')
    axes[1].set_title(f'Predicted Mel-Spectrogram\nMCD: {sample_info["mcd"]:.4f}')
    axes[1].set_ylabel('Mel Frequency Bins')
    plt.colorbar(im2, ax=axes[1])
    
    # Difference
    min_frames = min(mel_pred.shape[0], mel_target.shape[0])
    diff = mel_pred[:min_frames] - mel_target[:min_frames]
    im3 = axes[2].imshow(diff.T, aspect='auto', origin='lower', cmap='RdBu', 
                         vmin=-1, vmax=1)
    axes[2].set_title('Difference (Predicted - Target)')
    axes[2].set_xlabel('Time Frames')
    axes[2].set_ylabel('Mel Frequency Bins')
    plt.colorbar(im3, ax=axes[2])
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

def create_summary_plots(results_df, output_dir):
    """Create summary visualization plots"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # MCD distribution
    plt.figure(figsize=(10, 6))
    plt.hist(results_df['mcd'], bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('Mel-Cepstral Distortion (MCD)')
    plt.ylabel('Frequency')
    plt.title('Distribution of MCD Scores')
    plt.axvline(results_df['mcd'].mean(), color='red', linestyle='--', 
                label=f'Mean: {results_df["mcd"].mean():.4f}')
    plt.legend()
    plt.savefig(output_dir / 'mcd_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Frame error vs duration
    plt.figure(figsize=(10, 6))
    plt.scatter(results_df['duration'], results_df['frame_error'], alpha=0.5)
    plt.xlabel('Duration (seconds)')
    plt.ylabel('Frame Length Error')
    plt.title('Frame Prediction Error vs Duration')
    plt.savefig(output_dir / 'frame_error_vs_duration.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Summary plots saved to {output_dir}")

# ============================================================================
# MAIN EVALUATION FUNCTION
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Evaluate FastSpeech2 Mel-Spectrogram Model")
    parser.add_argument("--checkpoint", default="models/final/ga_fastspeech2_best.pt",
                       help="Path to model checkpoint")
    parser.add_argument("--test_file", default="data/splits/val.csv",
                       help="Test data CSV file")
    parser.add_argument("--vocab_file", default="data/splits/phoneme_vocab.json",
                       help="Phoneme vocabulary file")
    parser.add_argument("--output_dir", default="evaluation_results",
                       help="Output directory for results")
    parser.add_argument("--num_samples", type=int, default=None,
                       help="Number of samples to evaluate (default: all)")
    parser.add_argument("--visualize", action="store_true",
                       help="Create visualization plots")
    parser.add_argument("--num_visualizations", type=int, default=5,
                       help="Number of sample visualizations to create")
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    model, config, vocab_size = load_model_and_config(args.checkpoint, device)
    
    # Create dataset
    dataset = EvaluationDataset(args.test_file, args.vocab_file)
    
    # Initialize evaluator
    evaluator = ModelEvaluator(model, device, args.vocab_file)
    
    # Run evaluation
    results = evaluator.evaluate_dataset(dataset, args.num_samples)
    
    # Generate report
    print("\nGenerating evaluation report...")
    report = evaluator.generate_report(results)
    
    # Print results
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    print(f"\nOverall Metrics:")
    print(f"  Total Samples: {report['overall_metrics']['total_samples']}")
    print(f"  Mean MCD: {report['overall_metrics']['mean_mcd']:.4f} ± {report['overall_metrics']['std_mcd']:.4f}")
    print(f"  Mean MSE: {report['overall_metrics']['mean_mse']:.4f}")
    print(f"  Mean MAE: {report['overall_metrics']['mean_mae']:.4f}")
    print(f"  Mean Frame Error: {report['overall_metrics']['mean_frame_error']:.2f} frames")
    print(f"  Mean Spectral Convergence: {report['overall_metrics']['mean_spectral_conv']:.4f}")
    
    print(f"\nBest Performing Samples:")
    for i, sample in enumerate(report['best_samples'], 1):
        print(f"  {i}. {sample['sample_id']}: MCD={sample['mcd']:.4f}")
        print(f"     Text: {sample['text'][:60]}...")
    
    print(f"\nWorst Performing Samples:")
    for i, sample in enumerate(report['worst_samples'], 1):
        print(f"  {i}. {sample['sample_id']}: MCD={sample['mcd']:.4f}")
        print(f"     Text: {sample['text'][:60]}...")
    
    # Save detailed results
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / 'detailed_results.csv', index=False)
    
    with open(output_dir / 'evaluation_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\nDetailed results saved to {output_dir}")
    
    # Create visualizations
    if args.visualize:
        print("\nCreating visualizations...")
        create_summary_plots(results_df, output_dir / 'plots')
        
        # Visualize sample predictions
        vis_dir = output_dir / 'sample_visualizations'
        vis_dir.mkdir(exist_ok=True)
        
        for i in range(min(args.num_visualizations, len(dataset))):
            sample = dataset[i]
            metrics, mel_pred, mel_target = evaluator.evaluate_sample(sample)
            
            visualize_sample_comparison(
                mel_pred, mel_target, metrics,
                vis_dir / f'sample_{i+1}_{sample["sample_id"]}.png'
            )
        
        print(f"Visualizations saved to {vis_dir}")
    
    print("\n" + "="*80)
    print("Evaluation completed successfully!")
    print("="*80)

if __name__ == "__main__":
    main()