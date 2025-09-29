#!/usr/bin/env python3
"""
Griffin-Lim Audio Synthesis Script
Converts mel-spectrograms or linear spectrograms to audio waveforms
Automatically detects and handles both formats

Usage:
    # Single file
    python synthesize.py --input mel.npy --output audio.wav
    python3 scripts/inference/synthesize.py --input output.npy --output audio_test.wav
    
    # Batch processing
    python synthesize.py --input_dir data/processed/mel --output_dir audio_output
    
    # Custom iterations
    python synthesize.py --input mel.npy --output audio.wav --n_iter 60
    
    # Compare iterations
    python synthesize.py --input mel.npy --output_dir comparison --compare_iterations
"""

import os
import numpy as np
import librosa
import soundfile as sf
import argparse
import json
from pathlib import Path
from tqdm import tqdm
import time
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

SYNTHESIS_CONFIG = {
    'sample_rate': 24000,
    'n_fft': 2048,
    'hop_length': 300,
    'win_length': 1200,
    'n_iter': 32,  # Default Griffin-Lim iterations
}

class GriffinLimVocoder:
    """Griffin-Lim phase reconstruction vocoder with automatic format detection"""
    
    def __init__(self, config=None):
        self.config = config or SYNTHESIS_CONFIG
        
        # Create mel filter bank for mel-to-linear conversion
        self.mel_basis = librosa.filters.mel(
            sr=self.config['sample_rate'],
            n_fft=self.config['n_fft'],
            n_mels=80
        )
        
        print("Griffin-Lim Vocoder initialized")
        print(f"  Sample rate: {self.config['sample_rate']} Hz")
        print(f"  FFT size: {self.config['n_fft']}")
        print(f"  Hop length: {self.config['hop_length']}")
        print(f"  Default iterations: {self.config['n_iter']}")
    
    def _preprocess_mel(self, mel_spec):
        """
        Convert raw mel-spectrogram to linear spectrogram
        
        Args:
            mel_spec: (frames, 80) normalized mel-spectrogram [0, 1]
        
        Returns:
            linear_spec: (frames, 1025) linear-scale spectrogram
        """
        # Denormalize: [0, 1] → [-80, 0] dB
        mel_db = (mel_spec * 80) - 80
        
        # Convert dB to power
        mel_power = librosa.db_to_power(mel_db)
        
        # Mel to linear (approximate inverse using filter bank)
        linear_spec = np.dot(mel_power, self.mel_basis)
        
        return linear_spec
    
    def synthesize(self, spec_input, n_iter=None):
        """
        Convert spectrogram to audio using Griffin-Lim
        Automatically detects and handles mel or linear spectrograms
        
        Args:
            spec_input: Either (frames, 80) mel or (frames, 1025) linear spectrogram
            n_iter: Number of Griffin-Lim iterations (default: config value)
        
        Returns:
            audio: Audio waveform at sample_rate
            synthesis_info: Metadata about synthesis
        """
        if n_iter is None:
            n_iter = self.config['n_iter']
        
        start_time = time.time()
        
        # Detect spectrogram format and preprocess if needed
        n_freq_bins = spec_input.shape[0] if spec_input.shape[0] in [80, 1025] else spec_input.shape[1]
        
        if n_freq_bins == 80:
            # Raw mel-spectrogram - needs preprocessing
            print(f"  Detected mel-spectrogram (80 bins) - preprocessing...")
            
            # Ensure shape is (frames, 80)
            if spec_input.shape[1] == 80:
                mel_spec = spec_input
            else:
                mel_spec = spec_input.T
            
            # Convert mel to linear
            linear_spec = self._preprocess_mel(mel_spec)
            spec_type = 'mel'
            
        elif n_freq_bins == 1025:
            # Already preprocessed linear spectrogram
            print(f"  Detected linear spectrogram (1025 bins)")
            
            # Ensure shape is (frames, 1025)
            if spec_input.shape[1] == 1025:
                linear_spec = spec_input
            else:
                linear_spec = spec_input.T
            
            spec_type = 'linear'
            
        else:
            raise ValueError(
                f"Unexpected spectrogram shape: {spec_input.shape}. "
                f"Expected (frames, 80) for mel or (frames, 1025) for linear spectrogram. "
                f"Detected {n_freq_bins} frequency bins."
            )
        
        # Transpose for librosa: (freq, time)
        S = linear_spec.T
        
        # Apply Griffin-Lim algorithm
        audio = librosa.griffinlim(
            S,
            n_iter=n_iter,
            hop_length=self.config['hop_length'],
            win_length=self.config['win_length'],
            n_fft=self.config['n_fft'],
            length=None  # Auto-determine length
        )
        
        synthesis_time = time.time() - start_time
        
        # Post-processing: normalize to prevent clipping
        audio = self._normalize_audio(audio)
        
        # Synthesis metadata
        synthesis_info = {
            'spectrogram_type': spec_type,
            'input_shape': spec_input.shape,
            'duration_seconds': len(audio) / self.config['sample_rate'],
            'n_samples': len(audio),
            'n_iterations': n_iter,
            'synthesis_time_seconds': synthesis_time,
            'peak_amplitude': float(np.abs(audio).max()),
            'rms_amplitude': float(np.sqrt(np.mean(audio**2)))
        }
        
        return audio, synthesis_info
    
    def _normalize_audio(self, audio, target_peak=0.95):
        """
        Normalize audio amplitude to prevent clipping
        
        Args:
            audio: Input audio waveform
            target_peak: Target peak amplitude (0.95 = -0.4dB)
        
        Returns:
            Normalized audio
        """
        peak = np.abs(audio).max()
        if peak > 0:
            audio = audio / peak * target_peak
        return audio
    
    def synthesize_with_trim(self, spec_input, n_iter=None, top_db=20):
        """
        Synthesize and trim silence from edges
        
        Args:
            spec_input: Mel or linear spectrogram
            n_iter: Griffin-Lim iterations
            top_db: Threshold for silence trimming
        
        Returns:
            audio: Trimmed audio
            synthesis_info: Metadata
        """
        audio, synthesis_info = self.synthesize(spec_input, n_iter)
        
        # Trim silence
        audio_trimmed, index = librosa.effects.trim(audio, top_db=top_db)
        
        synthesis_info['trimmed'] = True
        synthesis_info['original_samples'] = len(audio)
        synthesis_info['trimmed_samples'] = len(audio_trimmed)
        synthesis_info['trim_start_sample'] = int(index[0])
        synthesis_info['trim_end_sample'] = int(index[1])
        
        return audio_trimmed, synthesis_info

def synthesize_file(input_file, output_file, vocoder, n_iter=None, trim_silence=False):
    """
    Synthesize single file
    
    Args:
        input_file: Path to .npy spectrogram file
        output_file: Path to output .wav file
        vocoder: GriffinLimVocoder instance
        n_iter: Number of iterations
        trim_silence: Whether to trim silence
    
    Returns:
        success: Whether synthesis succeeded
        info: Synthesis metadata
    """
    try:
        # Load spectrogram
        spec = np.load(input_file)
        
        print(f"  Loaded spectrogram: shape {spec.shape}")
        
        # Synthesize
        if trim_silence:
            audio, info = vocoder.synthesize_with_trim(spec, n_iter)
        else:
            audio, info = vocoder.synthesize(spec, n_iter)
        
        # Save audio
        sf.write(output_file, audio, vocoder.config['sample_rate'])
        
        info['input_file'] = str(input_file)
        info['output_file'] = str(output_file)
        info['success'] = True
        
        return True, info
        
    except Exception as e:
        import traceback
        error_details = {
            'error': str(e),
            'input_file': str(input_file),
            'traceback': traceback.format_exc()
        }
        return False, error_details

def batch_synthesize(input_dir, output_dir, n_iter=None, trim_silence=False):
    """
    Batch process directory of spectrograms
    
    Args:
        input_dir: Directory containing .npy files
        output_dir: Directory for output .wav files
        n_iter: Number of Griffin-Lim iterations
        trim_silence: Whether to trim silence
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Get all .npy files
    spec_files = sorted(list(input_path.glob('*.npy')))
    
    # Skip metadata file if present
    spec_files = [f for f in spec_files if 'metadata' not in f.name.lower()]
    
    if len(spec_files) == 0:
        print(f"No .npy files found in {input_dir}")
        return
    
    print(f"\nFound {len(spec_files)} spectrograms to synthesize")
    
    # Initialize vocoder
    vocoder = GriffinLimVocoder()
    
    # Statistics
    stats = {
        'total': len(spec_files),
        'successful': 0,
        'failed': 0,
        'total_audio_duration': 0.0,
        'total_synthesis_time': 0.0
    }
    
    # Process each file
    all_info = {}
    failed_files = []
    
    for spec_file in tqdm(spec_files, desc="Synthesizing"):
        output_file = output_path / f"{spec_file.stem}.wav"
        
        success, info = synthesize_file(
            spec_file, output_file, vocoder, n_iter, trim_silence
        )
        
        if success:
            stats['successful'] += 1
            stats['total_audio_duration'] += info['duration_seconds']
            stats['total_synthesis_time'] += info['synthesis_time_seconds']
            all_info[spec_file.name] = info
        else:
            stats['failed'] += 1
            failed_files.append({
                'file': spec_file.name,
                'error': info.get('error', 'Unknown error')
            })
            print(f"\n✗ Error: {spec_file.name}: {info.get('error', 'Unknown error')}")
    
    # Save synthesis log
    log_file = output_path / 'synthesis_log.json'
    with open(log_file, 'w') as f:
        json.dump({
            'config': SYNTHESIS_CONFIG,
            'n_iter_used': n_iter or SYNTHESIS_CONFIG['n_iter'],
            'trim_silence': trim_silence,
            'statistics': stats,
            'file_info': all_info,
            'failed_files': failed_files
        }, f, indent=2)
    
    # Print summary
    print("\n" + "="*70)
    print("SYNTHESIS SUMMARY")
    print("="*70)
    print(f"Total files: {stats['total']}")
    print(f"Successful: {stats['successful']}")
    print(f"Failed: {stats['failed']}")
    print(f"\nTotal audio duration: {stats['total_audio_duration']:.2f} seconds")
    print(f"Total synthesis time: {stats['total_synthesis_time']:.2f} seconds")
    
    if stats['successful'] > 0:
        speedup = stats['total_audio_duration'] / stats['total_synthesis_time']
        print(f"Synthesis speedup: {speedup:.2f}x realtime")
    
    print(f"\nAudio files saved to: {output_dir}")
    print(f"Synthesis log saved to: {log_file}")
    
    if failed_files:
        print(f"\n⚠ {len(failed_files)} files failed - check synthesis_log.json for details")
    
    print("="*70)

def compare_iterations(input_file, output_dir, iterations=[16, 32, 48, 60]):
    """
    Compare different iteration counts
    
    Args:
        input_file: Input .npy spectrogram
        output_dir: Output directory for comparison
        iterations: List of iteration counts to test
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    vocoder = GriffinLimVocoder()
    
    print(f"\nComparing Griffin-Lim with different iteration counts")
    print(f"Input: {input_file}")
    
    results = []
    
    for n_iter in iterations:
        print(f"\nTesting {n_iter} iterations...")
        output_file = output_path / f"{Path(input_file).stem}_iter{n_iter}.wav"
        
        success, info = synthesize_file(input_file, output_file, vocoder, n_iter)
        
        if success:
            results.append({
                'n_iter': n_iter,
                'duration': info['duration_seconds'],
                'synthesis_time': info['synthesis_time_seconds'],
                'peak_amplitude': info['peak_amplitude'],
                'rms_amplitude': info['rms_amplitude'],
                'output_file': str(output_file)
            })
            print(f"  ✓ Duration: {info['duration_seconds']:.2f}s")
            print(f"    Synthesis time: {info['synthesis_time_seconds']:.2f}s")
        else:
            print(f"  ✗ Failed: {info.get('error')}")
    
    # Save comparison results
    comparison_file = output_path / 'iteration_comparison.json'
    with open(comparison_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Comparison results saved to: {comparison_file}")
    print(f"Listen to the audio files to assess quality vs speed tradeoff")

def main():
    parser = argparse.ArgumentParser(
        description="Griffin-Lim audio synthesis from mel-spectrograms",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single file synthesis
  python synthesize.py --input mel.npy --output audio.wav
  
  # Batch processing
  python synthesize.py --input_dir data/processed/mel --output_dir audio_output
  
  # High quality with more iterations
  python synthesize.py --input mel.npy --output audio.wav --n_iter 60
  
  # Compare different iteration counts
  python synthesize.py --input mel.npy --output_dir comparison --compare_iterations
        """
    )
    
    # Input/output
    parser.add_argument('--input', help='Input .npy file (single file mode)')
    parser.add_argument('--output', help='Output .wav file (single file mode)')
    parser.add_argument('--input_dir', help='Input directory (batch mode)')
    parser.add_argument('--output_dir', help='Output directory (batch mode)')
    
    # Synthesis parameters
    parser.add_argument('--n_iter', type=int, default=32,
                       help='Number of Griffin-Lim iterations (default: 32)')
    parser.add_argument('--trim_silence', action='store_true',
                       help='Trim silence from audio edges')
    
    # Utilities
    parser.add_argument('--compare_iterations', action='store_true',
                       help='Compare different iteration counts')
    parser.add_argument('--iterations', nargs='+', type=int,
                       default=[16, 32, 48, 60],
                       help='Iteration counts to compare')
    
    args = parser.parse_args()
    
    print("="*70)
    print("GRIFFIN-LIM AUDIO SYNTHESIS")
    print("="*70)
    
    # Mode selection
    if args.compare_iterations:
        if not args.input or not args.output_dir:
            print("Error: --compare_iterations requires --input and --output_dir")
            return
        compare_iterations(args.input, args.output_dir, args.iterations)
        
    elif args.input and args.output:
        # Single file mode
        print(f"Mode: Single file")
        print(f"Input: {args.input}")
        print(f"Output: {args.output}")
        print(f"Iterations: {args.n_iter}")
        
        vocoder = GriffinLimVocoder()
        success, info = synthesize_file(
            args.input, args.output, vocoder, 
            args.n_iter, args.trim_silence
        )
        
        if success:
            print(f"\n✓ Synthesis successful!")
            print(f"  Spectrogram type: {info['spectrogram_type']}")
            print(f"  Duration: {info['duration_seconds']:.2f} seconds")
            print(f"  Synthesis time: {info['synthesis_time_seconds']:.2f} seconds")
            print(f"  Peak amplitude: {info['peak_amplitude']:.3f}")
            print(f"  Output: {args.output}")
        else:
            print(f"\n✗ Synthesis failed: {info.get('error')}")
            if 'traceback' in info:
                print("\nDetailed error:")
                print(info['traceback'])
    
    elif args.input_dir and args.output_dir:
        # Batch mode
        print(f"Mode: Batch processing")
        print(f"Input directory: {args.input_dir}")
        print(f"Output directory: {args.output_dir}")
        print(f"Iterations: {args.n_iter}")
        
        batch_synthesize(
            args.input_dir, args.output_dir,
            args.n_iter, args.trim_silence
        )
    
    else:
        print("Error: Must specify either:")
        print("  - Single file: --input and --output")
        print("  - Batch: --input_dir and --output_dir")
        print("  - Comparison: --input, --output_dir, and --compare_iterations")
        parser.print_help()
        return
    
    print("\nSynthesis complete!")

if __name__ == "__main__":
    main()