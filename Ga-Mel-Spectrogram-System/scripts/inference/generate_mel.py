#!/usr/bin/env python3
"""
FastSpeech2 Mel-Spectrogram Inference Script
Generates mel-spectrograms from phoneme sequences

Usage:
    # From phonemes
    python generate_mel.py --phonemes "à m ò s k ɛ̀ ɛ̀" --output output.npy
    python3 scripts/inference/generate_mel.py --phonemes "à m ò s k ɛ̀ ɛ̀" --output ../Ga-Vocoder-System/output.npy
    
    # From text file with phonemes
    python generate_mel.py --phoneme_file phonemes.txt --output_dir mels_output
    
    # With visualization
    python generate_mel.py --phonemes "h è l oʊ" --output test.npy --visualize
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
import json
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))

# Import model architecture
from scripts.training.ga_fastspeech2_training import GaFastSpeech2

# ============================================================================
# MODEL LOADER
# ============================================================================

class FastSpeech2Inference:
    """Inference wrapper for FastSpeech2 model"""
    
    def __init__(self, checkpoint_path, vocab_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load vocabulary
        print(f"Loading vocabulary from {vocab_path}")
        with open(vocab_path, 'r', encoding='utf-8') as f:
            vocab_data = json.load(f)
        
        self.phoneme_vocab = vocab_data['vocab']
        self.id_to_phoneme = {v: k for k, v in self.phoneme_vocab.items()}
        
        # Load model
        print(f"Loading model from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Get model configuration
        if 'model_config' in checkpoint:
            config = checkpoint['model_config']
        else:
            # Default configuration
            config = {
                'd_model': 256,
                'num_layers': 4,
                'num_heads': 4,
                'd_ff': 1024,
                'mel_channels': 80
            }
        
        vocab_size = checkpoint.get('vocab_size', len(self.phoneme_vocab))
        
        # Initialize model
        self.model = GaFastSpeech2(
            vocab_size=vocab_size,
            d_model=config['d_model'],
            num_layers=config['num_layers'],
            num_heads=config['num_heads'],
            d_ff=config['d_ff'],
            mel_channels=config['mel_channels']
        ).to(self.device)
        
        # Load weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print("Model loaded successfully")
        print(f"  Vocabulary size: {vocab_size}")
        print(f"  Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def phonemes_to_ids(self, phoneme_string):
        """
        Convert phoneme string to IDs
        
        Args:
            phoneme_string: Space-separated phonemes (e.g., "h è l oʊ")
        
        Returns:
            phoneme_ids: Tensor of phoneme IDs
        """
        phonemes = phoneme_string.strip().split()
        
        # Add start and end tokens
        phoneme_ids = [self.phoneme_vocab['<sos>']]
        
        for phoneme in phonemes:
            if phoneme in self.phoneme_vocab:
                phoneme_ids.append(self.phoneme_vocab[phoneme])
            else:
                print(f"Warning: Unknown phoneme '{phoneme}', using <unk>")
                phoneme_ids.append(self.phoneme_vocab['<unk>'])
        
        phoneme_ids.append(self.phoneme_vocab['<eos>'])
        
        return torch.tensor(phoneme_ids, dtype=torch.long)
    
    def generate_mel(self, phoneme_string):
        """
        Generate mel-spectrogram from phoneme sequence
        
        Args:
            phoneme_string: Space-separated phonemes
        
        Returns:
            mel_spectrogram: (frames, 80) numpy array
            metadata: Generation metadata
        """
        # Convert phonemes to IDs
        phoneme_ids = self.phonemes_to_ids(phoneme_string)
        phoneme_ids = phoneme_ids.unsqueeze(0).to(self.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model(phoneme_ids, durations=None, mel_max_length=None)
        
        # Extract mel-spectrogram
        mel_output = outputs['mel_outputs'].cpu().numpy()[0]  # (frames, 80)
        predicted_durations = outputs['predicted_durations'].cpu().numpy()[0]
        
        # Metadata
        metadata = {
            'input_phonemes': phoneme_string,
            'n_phonemes': len(phoneme_string.split()),
            'n_frames': mel_output.shape[0],
            'predicted_duration_seconds': mel_output.shape[0] * 300 / 24000,  # hop_length/sr
            'mel_shape': mel_output.shape,
            'predicted_durations': predicted_durations.tolist()
        }
        
        return mel_output, metadata

# ============================================================================
# VISUALIZATION
# ============================================================================

def visualize_mel(mel_spectrogram, phonemes, save_path=None):
    """
    Create visualization of mel-spectrogram
    
    Args:
        mel_spectrogram: (frames, 80) mel array
        phonemes: Input phoneme string
        save_path: Path to save visualization (optional)
    """
    fig, ax = plt.subplots(figsize=(15, 6))
    
    # Plot mel-spectrogram
    im = ax.imshow(
        mel_spectrogram.T,
        aspect='auto',
        origin='lower',
        cmap='viridis',
        interpolation='nearest'
    )
    
    ax.set_xlabel('Time Frames', fontsize=12)
    ax.set_ylabel('Mel Frequency Bins', fontsize=12)
    ax.set_title(f'Generated Mel-Spectrogram\nPhonemes: {phonemes[:60]}...', fontsize=14)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Amplitude', rotation=270, labelpad=20)
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()

def visualize_waveform_style(mel_spectrogram, phonemes, save_path=None):
    """
    Create waveform-style visualization from mel energy
    
    Args:
        mel_spectrogram: (frames, 80) mel array
        phonemes: Input phoneme string
        save_path: Path to save visualization
    """
    # Calculate energy envelope (sum across frequency bins)
    energy = np.sum(mel_spectrogram, axis=1)
    
    # Create time axis
    time_frames = np.arange(len(energy))
    duration = len(energy) * 300 / 24000  # Convert frames to seconds
    time_seconds = np.linspace(0, duration, len(energy))
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8))
    
    # Waveform-style energy plot
    ax1.fill_between(time_seconds, energy, alpha=0.7, color='blue')
    ax1.plot(time_seconds, energy, color='darkblue', linewidth=1)
    ax1.set_xlabel('Time (seconds)', fontsize=12)
    ax1.set_ylabel('Energy', fontsize=12)
    ax1.set_title(f'Energy Envelope\nPhonemes: {phonemes[:60]}...', fontsize=14)
    ax1.grid(True, alpha=0.3)
    
    # Mel-spectrogram
    im = ax2.imshow(
        mel_spectrogram.T,
        aspect='auto',
        origin='lower',
        cmap='viridis',
        extent=[0, duration, 0, 80]
    )
    ax2.set_xlabel('Time (seconds)', fontsize=12)
    ax2.set_ylabel('Mel Frequency Bins', fontsize=12)
    ax2.set_title('Mel-Spectrogram', fontsize=14)
    
    cbar = plt.colorbar(im, ax=ax2)
    cbar.set_label('Amplitude', rotation=270, labelpad=20)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Waveform visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()

# ============================================================================
# BATCH PROCESSING
# ============================================================================

def process_phoneme_file(input_file, output_dir, model, visualize=False):
    """
    Process file containing multiple phoneme sequences
    
    Args:
        input_file: Text file with one phoneme sequence per line
        output_dir: Output directory for mel-spectrograms
        model: FastSpeech2Inference instance
        visualize: Whether to create visualizations
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Read phoneme sequences
    with open(input_file, 'r', encoding='utf-8') as f:
        phoneme_lines = [line.strip() for line in f if line.strip()]
    
    print(f"\nProcessing {len(phoneme_lines)} phoneme sequences...")
    
    results = []
    
    for i, phonemes in enumerate(phoneme_lines, 1):
        print(f"\n[{i}/{len(phoneme_lines)}] Generating mel for: {phonemes[:50]}...")
        
        try:
            # Generate mel
            mel, metadata = model.generate_mel(phonemes)
            
            # Save mel
            mel_filename = f"generated_mel_{i:04d}.npy"
            mel_path = output_path / mel_filename
            np.save(mel_path, mel)
            
            metadata['mel_file'] = str(mel_path)
            results.append(metadata)
            
            print(f"  Duration: {metadata['predicted_duration_seconds']:.2f}s")
            print(f"  Frames: {metadata['n_frames']}")
            print(f"  Saved: {mel_path}")
            
            # Visualize if requested
            if visualize:
                viz_path = output_path / f"visualization_{i:04d}.png"
                visualize_waveform_style(mel, phonemes, viz_path)
                
        except Exception as e:
            print(f"  Error: {e}")
            results.append({'error': str(e), 'phonemes': phonemes})
    
    # Save metadata
    metadata_file = output_path / 'generation_log.json'
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Generation complete!")
    print(f"  Mels saved to: {output_dir}")
    print(f"  Metadata: {metadata_file}")

# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate mel-spectrograms from phoneme sequences"
    )
    
    # Model paths
    parser.add_argument(
        '--checkpoint',
        default='models/final/ga_fastspeech2_best.pt',
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--vocab',
        default='data/splits/phoneme_vocab.json',
        help='Path to phoneme vocabulary'
    )
    
    # Input options
    parser.add_argument(
        '--phonemes',
        help='Phoneme sequence (space-separated)'
    )
    parser.add_argument(
        '--phoneme_file',
        help='File containing phoneme sequences (one per line)'
    )
    
    # Output options
    parser.add_argument(
        '--output',
        help='Output .npy file (for single phoneme sequence)'
    )
    parser.add_argument(
        '--output_dir',
        default='generated_mels',
        help='Output directory (for batch processing)'
    )
    
    # Visualization
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Create mel-spectrogram visualization'
    )
    parser.add_argument(
        '--waveform_style',
        action='store_true',
        help='Use waveform-style visualization'
    )
    
    args = parser.parse_args()
    
    print("="*70)
    print("FASTSPEECH2 MEL-SPECTROGRAM GENERATION")
    print("="*70)
    
    # Load model
    model = FastSpeech2Inference(args.checkpoint, args.vocab)
    
    # Single phoneme sequence
    if args.phonemes:
        print(f"\nInput phonemes: {args.phonemes}")
        
        # Generate
        mel, metadata = model.generate_mel(args.phonemes)
        
        # Save
        output_file = args.output or 'generated_mel.npy'
        np.save(output_file, mel)
        
        print(f"\n✓ Mel-spectrogram generated!")
        print(f"  Shape: {mel.shape}")
        print(f"  Duration: {metadata['predicted_duration_seconds']:.2f} seconds")
        print(f"  Saved to: {output_file}")
        
        # Visualize
        if args.visualize:
            viz_path = Path(output_file).with_suffix('.png')
            if args.waveform_style:
                visualize_waveform_style(mel, args.phonemes, viz_path)
            else:
                visualize_mel(mel, args.phonemes, viz_path)
        
        # Save metadata
        metadata_file = Path(output_file).with_suffix('.json')
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        print(f"  Metadata: {metadata_file}")
    
    # Batch processing
    elif args.phoneme_file:
        print(f"\nInput file: {args.phoneme_file}")
        print(f"Output directory: {args.output_dir}")
        
        process_phoneme_file(
            args.phoneme_file,
            args.output_dir,
            model,
            args.visualize
        )
    
    else:
        print("Error: Must specify either --phonemes or --phoneme_file")
        parser.print_help()
    
    print("\n" + "="*70)

if __name__ == "__main__":
    main()