#!/usr/bin/env python3
"""
Mel-Spectrogram Preprocessing Script
Converts raw normalized mel-spectrograms to linear-scale spectrograms
ready for Griffin-Lim vocoding.

Usage:
    python preprocess_mels.py
    python preprocess_mels.py --input_dir data/raw/mel --output_dir data/processed/mel
"""

import os
import numpy as np
import librosa
import json
import argparse
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

MEL_CONFIG = {
    'sample_rate': 24000,
    'n_fft': 2048,
    'hop_length': 300,
    'win_length': 1200,
    'n_mels': 80,
    'fmin': 0,
    'fmax': 12000
}

class MelPreprocessor:
    """Converts normalized mel-spectrograms to linear spectrograms"""
    
    def __init__(self, config=None):
        self.config = config or MEL_CONFIG
        
        # Create mel filter bank for mel-to-linear conversion
        self.mel_basis = librosa.filters.mel(
            sr=self.config['sample_rate'],
            n_fft=self.config['n_fft'],
            n_mels=self.config['n_mels'],
            fmin=self.config['fmin'],
            fmax=self.config['fmax']
        )
        
        # Pseudo-inverse for mel-to-linear approximation
        self.inv_mel_basis = np.linalg.pinv(self.mel_basis)
        
        print("Mel Preprocessor initialized")
        print(f"  Sample rate: {self.config['sample_rate']} Hz")
        print(f"  Mel bins: {self.config['n_mels']}")
        print(f"  Linear bins: {self.inv_mel_basis.shape[0]}")
    
    def denormalize_mel(self, mel_normalized):
        """
        Convert normalized mel [0, 1] back to dB scale [-80, 0]
        
        Args:
            mel_normalized: (frames, n_mels) normalized to [0, 1]
        
        Returns:
            mel_db: (frames, n_mels) in dB scale
        """
        # Reverse normalization: [0, 1] → [-80, 0] dB
        mel_db = (mel_normalized * 80.0) - 80.0
        return mel_db
    
    def mel_to_linear(self, mel_spectrogram):
        """
        Convert mel-scale spectrogram to linear-scale
        
        Args:
            mel_spectrogram: (frames, n_mels) in power scale
        
        Returns:
            linear_spectrogram: (frames, n_fft//2 + 1) in power scale
        """
        # Apply pseudo-inverse: (frames, n_mels) @ (n_mels, n_fft//2+1)
        linear_spec = np.dot(mel_spectrogram, self.inv_mel_basis.T)
        
        # Ensure non-negative (pseudo-inverse can produce small negatives)
        linear_spec = np.maximum(linear_spec, 0.0)
        
        return linear_spec
    
    def preprocess(self, mel_path):
        """
        Complete preprocessing pipeline
        
        Args:
            mel_path: Path to .npy file containing normalized mel
        
        Returns:
            linear_spec: Linear-scale spectrogram ready for Griffin-Lim
            metadata: Processing metadata
        """
        # Load mel-spectrogram
        mel_normalized = np.load(mel_path)
        
        # Validate shape
        if mel_normalized.shape[1] != self.config['n_mels']:
            # Transpose if needed
            if mel_normalized.shape[0] == self.config['n_mels']:
                mel_normalized = mel_normalized.T
            else:
                raise ValueError(f"Invalid mel shape: {mel_normalized.shape}")
        
        # Step 1: Denormalize to dB scale
        mel_db = self.denormalize_mel(mel_normalized)
        
        # Step 2: Convert dB to power scale
        mel_power = librosa.db_to_power(mel_db)
        
        # Step 3: Convert mel to linear frequency
        linear_spec = self.mel_to_linear(mel_power)
        
        # Create metadata
        metadata = {
            'original_shape': mel_normalized.shape,
            'output_shape': linear_spec.shape,
            'n_frames': linear_spec.shape[0],
            'n_freq_bins': linear_spec.shape[1],
            'min_value': float(linear_spec.min()),
            'max_value': float(linear_spec.max()),
            'mean_value': float(linear_spec.mean())
        }
        
        return linear_spec, metadata

def process_directory(input_dir, output_dir, config=None):
    """
    Process all mel-spectrograms in input directory
    
    Args:
        input_dir: Directory containing raw .npy mel files
        output_dir: Directory to save processed linear spectrograms
        config: Mel configuration dictionary
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Get all .npy files
    mel_files = sorted(list(input_path.glob('*.npy')))
    
    if len(mel_files) == 0:
        print(f"No .npy files found in {input_dir}")
        return
    
    print(f"\nFound {len(mel_files)} mel-spectrograms to process")
    
    # Initialize preprocessor
    preprocessor = MelPreprocessor(config)
    
    # Processing statistics
    stats = {
        'total': len(mel_files),
        'successful': 0,
        'failed': 0,
        'errors': []
    }
    
    # Process each file
    all_metadata = {}
    
    for mel_file in tqdm(mel_files, desc="Processing"):
        try:
            # Process
            linear_spec, metadata = preprocessor.preprocess(mel_file)
            
            # Save linear spectrogram
            output_file = output_path / mel_file.name
            np.save(output_file, linear_spec)
            
            # Store metadata
            all_metadata[mel_file.name] = metadata
            
            stats['successful'] += 1
            
        except Exception as e:
            stats['failed'] += 1
            stats['errors'].append({
                'file': mel_file.name,
                'error': str(e)
            })
            print(f"\nError processing {mel_file.name}: {e}")
    
    # Save metadata
    metadata_file = output_path / 'preprocessing_metadata.json'
    with open(metadata_file, 'w') as f:
        json.dump({
            'config': config or MEL_CONFIG,
            'statistics': stats,
            'file_metadata': all_metadata
        }, f, indent=2)
    
    # Print summary
    print("\n" + "="*70)
    print("PREPROCESSING SUMMARY")
    print("="*70)
    print(f"Total files: {stats['total']}")
    print(f"Successful: {stats['successful']}")
    print(f"Failed: {stats['failed']}")
    
    if stats['failed'] > 0:
        print(f"\nErrors encountered:")
        for error in stats['errors']:
            print(f"  - {error['file']}: {error['error']}")
    
    print(f"\nProcessed files saved to: {output_dir}")
    print(f"Metadata saved to: {metadata_file}")
    print("="*70)

def validate_preprocessing(input_dir, output_dir, num_samples=3):
    """
    Validate preprocessing by checking a few samples
    
    Args:
        input_dir: Raw mel directory
        output_dir: Processed mel directory
        num_samples: Number of samples to validate
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    mel_files = sorted(list(input_path.glob('*.npy')))[:num_samples]
    
    print("\n" + "="*70)
    print("VALIDATION CHECK")
    print("="*70)
    
    for mel_file in mel_files:
        raw_mel = np.load(input_path / mel_file.name)
        processed_mel = np.load(output_path / mel_file.name)
        
        print(f"\nFile: {mel_file.name}")
        print(f"  Raw shape: {raw_mel.shape}")
        print(f"  Raw range: [{raw_mel.min():.4f}, {raw_mel.max():.4f}]")
        print(f"  Processed shape: {processed_mel.shape}")
        print(f"  Processed range: [{processed_mel.min():.4f}, {processed_mel.max():.4f}]")
        print(f"  ✓ Shape transformation: {raw_mel.shape} → {processed_mel.shape}")

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess mel-spectrograms for Griffin-Lim vocoding"
    )
    parser.add_argument(
        '--input_dir', 
        default='data/raw/mel',
        help='Input directory containing raw mel-spectrograms'
    )
    parser.add_argument(
        '--output_dir',
        default='data/processed/mel',
        help='Output directory for processed spectrograms'
    )
    parser.add_argument(
        '--validate',
        action='store_true',
        help='Run validation check after processing'
    )
    
    args = parser.parse_args()
    
    print("="*70)
    print("MEL-SPECTROGRAM PREPROCESSING")
    print("="*70)
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    
    # Process all files
    process_directory(args.input_dir, args.output_dir)
    
    # Validate if requested
    if args.validate:
        validate_preprocessing(args.input_dir, args.output_dir)
    
    print("\nPreprocessing complete!")

if __name__ == "__main__":
    main()