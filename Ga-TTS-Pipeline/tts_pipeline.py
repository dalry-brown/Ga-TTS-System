#!/usr/bin/env python3
"""
Ga Text-to-Speech Pipeline
Complete end-to-end system: Text → Phonemes → Mel-Spectrogram → Audio

Usage:
    # Single text
    python tts_pipeline.py --text "Hello, world!" --output audio.wav
    
    # From file
    python tts_pipeline.py --input_file text.txt --output_dir output_audio
    
    # Interactive mode
    python tts_pipeline.py --interactive
"""

import sys
import os
from pathlib import Path
import argparse
import json
import time
from typing import Optional, Dict, List
import warnings

# Add parent directories to path for imports
ga_tts_root = Path(__file__).parent.parent
sys.path.insert(0, str(ga_tts_root / 'Ga-G2P-System' / 'scripts' / 'inference'))
sys.path.insert(0, str(ga_tts_root / 'Ga-Mel-Spectrogram-System' / 'scripts' / 'inference'))
sys.path.insert(0, str(ga_tts_root / 'Ga-Vocoder-System' / 'scripts' / 'inference'))

# Import the three pipeline components
try:
    from g2p_inference import G2PPredictor
    from generate_mel import FastSpeech2Predictor
    from synthesize import GriffinLimVocoder
    import numpy as np
    import soundfile as sf
except ImportError as e:
    print(f"Error importing required modules: {e}")
    print("Please ensure all three systems (G2P, Mel, Vocoder) are properly installed.")
    sys.exit(1)

warnings.filterwarnings('ignore')

class GaTTSPipeline:
    """
    Complete Ga Text-to-Speech Pipeline
    
    Orchestrates three models:
    1. G2P: Text → Phonemes
    2. FastSpeech2: Phonemes → Mel-Spectrogram
    3. Griffin-Lim: Mel-Spectrogram → Audio
    """
    
    def __init__(
        self,
        g2p_model_path: str,
        fastspeech2_model_path: str,
        device: Optional[str] = None,
        verbose: bool = True
    ):
        """
        Initialize the TTS pipeline
        
        Args:
            g2p_model_path: Path to G2P model checkpoint
            fastspeech2_model_path: Path to FastSpeech2 model checkpoint
            device: Device for inference ('cuda', 'cpu', or None for auto)
            verbose: Whether to print loading information
        """
        
        self.verbose = verbose
        self.device = device
        
        if verbose:
            print("="*70)
            print("INITIALIZING GA TEXT-TO-SPEECH PIPELINE")
            print("="*70)
        
        # Initialize G2P model
        if verbose:
            print("\n[1/3] Loading G2P model...")
        self.g2p = G2PPredictor(g2p_model_path, device=device, verbose=verbose)
        
        # Initialize FastSpeech2 model
        if verbose:
            print("\n[2/3] Loading FastSpeech2 model...")
        self.fastspeech2 = FastSpeech2Predictor(fastspeech2_model_path, device=device, verbose=verbose)
        
        # Initialize Griffin-Lim vocoder
        if verbose:
            print("\n[3/3] Loading Griffin-Lim vocoder...")
        self.vocoder = GriffinLimVocoder()
        
        if verbose:
            print("\n" + "="*70)
            print("PIPELINE READY")
            print("="*70)
    
    def synthesize(
        self,
        text: str,
        output_path: Optional[str] = None,
        save_intermediates: bool = False,
        intermediates_dir: Optional[str] = None,
        n_iter: int = 32
    ) -> Dict:
        """
        Convert text to speech
        
        Args:
            text: Input text to synthesize
            output_path: Path to save audio file (if None, audio not saved)
            save_intermediates: Whether to save intermediate outputs (phonemes, mel)
            intermediates_dir: Directory for intermediate files
            n_iter: Number of Griffin-Lim iterations
            
        Returns:
            Dictionary with audio data and metadata
        """
        
        if not text or not text.strip():
            raise ValueError("Empty text provided")
        
        start_time = time.time()
        
        if self.verbose:
            print(f"\nSynthesizing: \"{text}\"")
            print("-" * 70)
        
        # Step 1: Text → Phonemes (G2P)
        if self.verbose:
            print("[Step 1/3] Converting text to phonemes...")
        
        step1_start = time.time()
        phonemes = self.g2p.predict(text, preserve_punctuation=True)
        step1_time = time.time() - step1_start
        
        if self.verbose:
            print(f"  Phonemes: {phonemes}")
            print(f"  Time: {step1_time:.3f}s")
        
        # Step 2: Phonemes → Mel-Spectrogram (FastSpeech2)
        if self.verbose:
            print("\n[Step 2/3] Generating mel-spectrogram...")
        
        step2_start = time.time()
        mel_result = self.fastspeech2.predict(phonemes)
        mel_spectrogram = mel_result['mel']
        step2_time = time.time() - step2_start
        
        if self.verbose:
            print(f"  Mel shape: {mel_spectrogram.shape}")
            print(f"  Duration: {mel_result['duration']:.2f}s")
            print(f"  Time: {step2_time:.3f}s")
        
        # Step 3: Mel-Spectrogram → Audio (Griffin-Lim)
        if self.verbose:
            print("\n[Step 3/3] Synthesizing audio...")
        
        step3_start = time.time()
        audio, synthesis_info = self.vocoder.synthesize(mel_spectrogram, n_iter=n_iter)
        step3_time = time.time() - step3_start
        
        if self.verbose:
            print(f"  Audio duration: {synthesis_info['duration_seconds']:.2f}s")
            print(f"  Samples: {synthesis_info['n_samples']}")
            print(f"  Time: {step3_time:.3f}s")
        
        total_time = time.time() - start_time
        
        # Save audio if output path provided
        if output_path:
            sf.write(output_path, audio, self.vocoder.config['sample_rate'])
            if self.verbose:
                print(f"\n✓ Audio saved to: {output_path}")
        
        # Save intermediate files if requested
        if save_intermediates and intermediates_dir:
            intermediates_path = Path(intermediates_dir)
            intermediates_path.mkdir(parents=True, exist_ok=True)
            
            # Generate base filename from text (sanitized)
            base_name = "".join(c for c in text[:30] if c.isalnum() or c in (' ', '-', '_')).strip()
            base_name = base_name.replace(' ', '_')
            if not base_name:
                base_name = f"output_{int(time.time())}"
            
            # Save phonemes
            phonemes_file = intermediates_path / f"{base_name}_phonemes.txt"
            with open(phonemes_file, 'w', encoding='utf-8') as f:
                f.write(phonemes)
            
            # Save mel-spectrogram
            mel_file = intermediates_path / f"{base_name}_mel.npy"
            np.save(mel_file, mel_spectrogram)
            
            if self.verbose:
                print(f"\n✓ Intermediates saved to: {intermediates_dir}")
        
        # Compile results
        result = {
            'text': text,
            'phonemes': phonemes,
            'mel_shape': mel_spectrogram.shape,
            'audio': audio,
            'sample_rate': self.vocoder.config['sample_rate'],
            'duration': synthesis_info['duration_seconds'],
            'timing': {
                'g2p': step1_time,
                'fastspeech2': step2_time,
                'vocoder': step3_time,
                'total': total_time
            },
            'output_path': output_path
        }
        
        if self.verbose:
            print("\n" + "="*70)
            print("SYNTHESIS COMPLETE")
            print(f"Total time: {total_time:.3f}s")
            print(f"Realtime factor: {total_time / synthesis_info['duration_seconds']:.2f}x")
            print("="*70)
        
        return result
    
    def synthesize_batch(
        self,
        texts: List[str],
        output_dir: str,
        save_intermediates: bool = False,
        n_iter: int = 32
    ) -> List[Dict]:
        """
        Synthesize multiple texts
        
        Args:
            texts: List of texts to synthesize
            output_dir: Directory to save audio files
            save_intermediates: Whether to save intermediate outputs
            n_iter: Number of Griffin-Lim iterations
            
        Returns:
            List of result dictionaries
        """
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        if save_intermediates:
            intermediates_path = output_path / 'intermediates'
            intermediates_path.mkdir(exist_ok=True)
        else:
            intermediates_path = None
        
        results = []
        successful = 0
        
        print(f"\nProcessing {len(texts)} texts...")
        print("="*70)
        
        for i, text in enumerate(texts, 1):
            print(f"\n[{i}/{len(texts)}]")
            
            try:
                # Generate filename
                safe_name = "".join(c for c in text[:30] if c.isalnum() or c in (' ', '-', '_')).strip()
                safe_name = safe_name.replace(' ', '_')
                if not safe_name:
                    safe_name = f"output_{i}"
                
                output_file = output_path / f"{safe_name}.wav"
                
                # Synthesize
                result = self.synthesize(
                    text,
                    output_path=str(output_file),
                    save_intermediates=save_intermediates,
                    intermediates_dir=str(intermediates_path) if intermediates_path else None,
                    n_iter=n_iter
                )
                
                result['status'] = 'success'
                results.append(result)
                successful += 1
                
            except Exception as e:
                print(f"✗ Error: {e}")
                results.append({
                    'text': text,
                    'status': 'error',
                    'error': str(e)
                })
        
        # Save batch summary
        summary_file = output_path / 'synthesis_summary.json'
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump({
                'total': len(texts),
                'successful': successful,
                'failed': len(texts) - successful,
                'results': [{
                    'text': r['text'],
                    'status': r['status'],
                    'duration': r.get('duration'),
                    'output_path': r.get('output_path')
                } for r in results]
            }, f, indent=2)
        
        print("\n" + "="*70)
        print(f"BATCH SYNTHESIS COMPLETE")
        print(f"Successful: {successful}/{len(texts)}")
        print(f"Summary saved to: {summary_file}")
        print("="*70)
        
        return results
    
    def synthesize_from_file(
        self,
        input_file: str,
        output_dir: str,
        save_intermediates: bool = False,
        n_iter: int = 32
    ):
        """
        Synthesize texts from a file
        
        Args:
            input_file: Path to input file (one text per line)
            output_dir: Directory to save audio files
            save_intermediates: Whether to save intermediate outputs
            n_iter: Number of Griffin-Lim iterations
        """
        
        if not os.path.exists(input_file):
            raise FileNotFoundError(f"Input file not found: {input_file}")
        
        # Read texts
        with open(input_file, 'r', encoding='utf-8') as f:
            texts = [line.strip() for line in f if line.strip()]
        
        if not texts:
            raise ValueError(f"No texts found in {input_file}")
        
        # Batch synthesize
        return self.synthesize_batch(texts, output_dir, save_intermediates, n_iter)

def main():
    parser = argparse.ArgumentParser(
        description='Ga Text-to-Speech Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Synthesize single text
  python tts_pipeline.py --text "Hello, world!" --output audio.wav
  
  # Synthesize from file
  python tts_pipeline.py --input_file texts.txt --output_dir output_audio
  
  # Interactive mode
  python tts_pipeline.py --interactive
  
  # Save intermediate outputs (phonemes and mels)
  python tts_pipeline.py --text "Hello" --output audio.wav --save_intermediates
        """
    )
    
    # Model paths
    parser.add_argument('--g2p_model', type=str,
                       default='../Ga-G2P-System/models/final/G2P_best_model.pt',
                       help='Path to G2P model checkpoint')
    parser.add_argument('--fastspeech2_model', type=str,
                       default='../Ga-Mel-Spectrogram-System/models/final/ga_fastspeech2_best.pt',
                       help='Path to FastSpeech2 model checkpoint')
    
    # Input/output
    parser.add_argument('--text', type=str,
                       help='Single text to synthesize')
    parser.add_argument('--input_file', type=str,
                       help='Input file with texts (one per line)')
    parser.add_argument('--output', type=str,
                       help='Output audio file (for single text)')
    parser.add_argument('--output_dir', type=str, default='output_audio',
                       help='Output directory (for batch processing)')
    
    # Synthesis parameters
    parser.add_argument('--device', type=str, choices=['cuda', 'cpu'],
                       help='Device for inference')
    parser.add_argument('--n_iter', type=int, default=32,
                       help='Number of Griffin-Lim iterations (default: 32)')
    parser.add_argument('--save_intermediates', action='store_true',
                       help='Save intermediate outputs (phonemes, mel-spectrograms)')
    
    # Modes
    parser.add_argument('--interactive', action='store_true',
                       help='Run in interactive mode')
    parser.add_argument('--quiet', action='store_true',
                       help='Suppress verbose output')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    try:
        pipeline = GaTTSPipeline(
            g2p_model_path=args.g2p_model,
            fastspeech2_model_path=args.fastspeech2_model,
            device=args.device,
            verbose=not args.quiet
        )
    except Exception as e:
        print(f"Error initializing pipeline: {e}")
        return
    
    # Interactive mode
    if args.interactive:
        print("\n" + "="*70)
        print("INTERACTIVE TTS MODE")
        print("="*70)
        print("Enter text to synthesize (type 'quit' to exit)")
        print("Commands: 'help' - show help")
        
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        count = 1
        
        while True:
            try:
                text = input("\nEnter text: ").strip()
                
                if text.lower() == 'quit':
                    break
                elif text.lower() == 'help':
                    print("\nCommands:")
                    print("  <text>  - Synthesize text to speech")
                    print("  help    - Show this help")
                    print("  quit    - Exit")
                    continue
                elif not text:
                    continue
                
                # Generate output filename
                output_file = output_dir / f"interactive_{count:03d}.wav"
                
                # Synthesize
                result = pipeline.synthesize(
                    text,
                    output_path=str(output_file),
                    n_iter=args.n_iter
                )
                
                print(f"\n✓ Audio saved: {output_file}")
                count += 1
                
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except Exception as e:
                print(f"Error: {e}")
        
        return
    
    # Single text synthesis
    if args.text:
        try:
            if not args.output:
                args.output = f"output_{int(time.time())}.wav"
            
            pipeline.synthesize(
                args.text,
                output_path=args.output,
                save_intermediates=args.save_intermediates,
                intermediates_dir=args.output_dir if args.save_intermediates else None,
                n_iter=args.n_iter
            )
            
        except Exception as e:
            print(f"Error: {e}")
        return
    
    # File-based synthesis
    if args.input_file:
        try:
            pipeline.synthesize_from_file(
                args.input_file,
                args.output_dir,
                save_intermediates=args.save_intermediates,
                n_iter=args.n_iter
            )
        except Exception as e:
            print(f"Error: {e}")
        return
    
    # No arguments - show help
    parser.print_help()

if __name__ == "__main__":
    main()