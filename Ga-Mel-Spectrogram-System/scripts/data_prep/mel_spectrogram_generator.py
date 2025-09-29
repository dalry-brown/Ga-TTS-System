#!/usr/bin/env python3
"""
Mel-Spectrogram Generator for TTS Data
Generates mel-spectrograms for all audio files in data/raw/audio/
Saves them as .npy files in data/raw/mel/
"""

import pandas as pd
import numpy as np
import librosa
import os
from pathlib import Path
from tqdm import tqdm
import json

class MelSpectrogramGenerator:
    def __init__(self, 
                 project_root=".",
                 sample_rate=24000,
                 n_mels=80,
                 n_fft=2048,
                 hop_length=300,
                 win_length=1200,
                 fmin=0,
                 fmax=12000):
        
        self.project_root = Path(project_root)
        
        # Audio processing parameters
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.fmin = fmin
        self.fmax = fmax
        
        # Paths
        self.corpus_csv = self.project_root / "data" / "raw" / "audio-text-corpus.csv"
        self.audio_dir = self.project_root / "data" / "raw" / "audio"
        self.mel_dir = self.project_root / "data" / "raw" / "mel"
        
        # Create mel directory
        self.mel_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Mel-spectrogram Generator")
        print(f"Source audio: {self.audio_dir}")
        print(f"Target mel: {self.mel_dir}")
        print(f"Parameters: {self.n_mels} mels, {self.sample_rate} Hz, hop={self.hop_length}")
    
    def load_corpus_data(self):
        """Load the audio-text corpus CSV"""
        print(f"Loading corpus from: {self.corpus_csv}")
        
        if not self.corpus_csv.exists():
            raise FileNotFoundError(f"Corpus CSV not found: {self.corpus_csv}")
        
        df = pd.read_csv(self.corpus_csv)
        print(f"Loaded {len(df)} entries from corpus")
        
        return df
    
    def generate_mel_spectrogram(self, audio_path):
        """Generate mel-spectrogram from audio file"""
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=self.sample_rate)
            
            # Generate mel-spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=audio,
                sr=sr,
                n_mels=self.n_mels,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                fmin=self.fmin,
                fmax=self.fmax,
                power=2.0
            )
            
            # Convert to log scale (dB)
            mel_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            # Normalize to [0, 1] range
            mel_normalized = (mel_db + 80) / 80
            mel_normalized = np.clip(mel_normalized, 0, 1)
            
            # Transpose to (time, mel_bins) format
            mel_final = mel_normalized.T
            
            return mel_final
            
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            return None
    
    def process_all_audio(self, df):
        """Process all audio files and generate mel-spectrograms"""
        print("Generating mel-spectrograms for all audio files...")
        
        processed_entries = []
        failed_count = 0
        skipped_count = 0
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Generating mel-spectrograms"):
            # Get audio file path
            audio_file = row['audio_file']
            audio_path = self.project_root / audio_file
            
            if not audio_path.exists():
                print(f"Warning: Audio file not found: {audio_path}")
                failed_count += 1
                continue
            
            # Create mel filename (same base name as audio, but .npy extension)
            audio_filename = Path(audio_file).stem  # e.g., "audio_00000"
            mel_filename = f"{audio_filename}.npy"
            mel_path = self.mel_dir / mel_filename
            
            # Skip if mel file already exists
            if mel_path.exists():
                try:
                    # Verify existing file is valid
                    existing_mel = np.load(mel_path)
                    if existing_mel.shape[1] == self.n_mels:
                        # File exists and is valid, skip generation
                        updated_entry = row.copy()
                        updated_entry['mel_file'] = f"data/raw/mel/{mel_filename}"
                        updated_entry['mel_frames'] = existing_mel.shape[0]
                        updated_entry['mel_bins'] = existing_mel.shape[1]
                        processed_entries.append(updated_entry)
                        skipped_count += 1
                        continue
                except:
                    # File corrupted, will regenerate
                    pass
            
            # Generate mel-spectrogram
            mel_spec = self.generate_mel_spectrogram(audio_path)
            
            if mel_spec is None:
                failed_count += 1
                continue
            
            # Save mel-spectrogram as numpy array
            np.save(mel_path, mel_spec.astype(np.float32))
            
            # Create updated entry
            updated_entry = row.copy()
            updated_entry['mel_file'] = f"data/raw/mel/{mel_filename}"
            updated_entry['mel_frames'] = mel_spec.shape[0]  # Time frames
            updated_entry['mel_bins'] = mel_spec.shape[1]    # Mel bins
            
            processed_entries.append(updated_entry)
        
        processed_df = pd.DataFrame(processed_entries)
        
        print(f"Generated: {len(processed_df) - skipped_count} new mel-spectrograms")
        print(f"Skipped: {skipped_count} existing files")
        print(f"Total processed: {len(processed_df)}")
        if failed_count > 0:
            print(f"Failed: {failed_count} files")
        
        return processed_df
    
    def update_corpus_csv(self, df):
        """Update the corpus CSV with mel-spectrogram information"""
        # Create new CSV with mel information
        output_csv = self.project_root / "data" / "raw" / "audio-mel-corpus.csv"
        
        df.to_csv(output_csv, index=False)
        print(f"Updated corpus saved to: {output_csv}")
        
        # Show sample entries
        print("\nSample entries with mel information:")
        print("-" * 100)
        for i in range(min(3, len(df))):
            row = df.iloc[i]
            print(f"Audio: {row['audio_file']}")
            print(f"Mel: {row['mel_file']}")
            print(f"Mel shape: ({row['mel_frames']}, {row['mel_bins']})")
            print(f"Duration: {row['duration']:.2f}s")
            print(f"Text: {row['text'][:60]}...")
            print("-" * 100)
        
        return output_csv
    
    def analyze_mel_statistics(self, df):
        """Analyze mel-spectrogram statistics"""
        print("Analyzing mel-spectrogram statistics...")
        
        mel_frames = df['mel_frames'].values
        mel_durations = df['duration'].values
        
        # Calculate frame rate (frames per second)
        frame_rates = mel_frames / mel_durations
        expected_frame_rate = self.sample_rate / self.hop_length
        
        stats = {
            'total_spectrograms': int(len(df)),
            'mel_bins': int(df['mel_bins'].iloc[0]) if len(df) > 0 else 0,
            'frame_statistics': {
                'min_frames': int(mel_frames.min()),
                'max_frames': int(mel_frames.max()),
                'mean_frames': float(mel_frames.mean()),
                'median_frames': float(np.median(mel_frames))
            },
            'duration_statistics': {
                'min_duration': float(mel_durations.min()),
                'max_duration': float(mel_durations.max()),
                'mean_duration': float(mel_durations.mean()),
                'total_duration_hours': float(mel_durations.sum() / 3600)
            },
            'frame_rate': {
                'expected': float(expected_frame_rate),
                'actual_mean': float(frame_rates.mean()),
                'actual_std': float(frame_rates.std())
            },
            'mel_parameters': {
                'sample_rate': int(self.sample_rate),
                'n_mels': int(self.n_mels),
                'n_fft': int(self.n_fft),
                'hop_length': int(self.hop_length),
                'win_length': int(self.win_length),
                'fmin': int(self.fmin),
                'fmax': int(self.fmax)
            }
        }
        
        # Save statistics
        stats_file = self.project_root / "data" / "raw" / "mel_statistics.json"
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        # Print summary
        print(f"\nMel-Spectrogram Statistics:")
        print(f"=" * 50)
        print(f"Total spectrograms: {stats['total_spectrograms']}")
        print(f"Mel bins: {stats['mel_bins']}")
        print(f"Frame range: {stats['frame_statistics']['min_frames']} - {stats['frame_statistics']['max_frames']}")
        print(f"Average frames: {stats['frame_statistics']['mean_frames']:.1f}")
        print(f"Total duration: {stats['duration_statistics']['total_duration_hours']:.2f} hours")
        print(f"Expected frame rate: {stats['frame_rate']['expected']:.1f} frames/sec")
        print(f"Actual frame rate: {stats['frame_rate']['actual_mean']:.1f} ± {stats['frame_rate']['actual_std']:.1f}")
        print(f"Statistics saved to: {stats_file}")
        
        return stats
    
    def verify_mel_files(self, df):
        """Verify that all mel files were created successfully"""
        print("Verifying mel-spectrogram files...")
        
        missing_files = []
        corrupted_files = []
        
        for idx, row in df.iterrows():
            mel_file = self.project_root / row['mel_file']
            
            if not mel_file.exists():
                missing_files.append(mel_file)
                continue
            
            try:
                # Try to load the mel-spectrogram
                mel_data = np.load(mel_file)
                
                # Basic validation
                if mel_data.shape[1] != self.n_mels:
                    corrupted_files.append(f"{mel_file} - wrong mel bins: {mel_data.shape}")
                elif mel_data.shape[0] != row['mel_frames']:
                    corrupted_files.append(f"{mel_file} - wrong frames: {mel_data.shape[0]} vs {row['mel_frames']}")
                    
            except Exception as e:
                corrupted_files.append(f"{mel_file} - load error: {e}")
        
        # Report results
        total_files = len(df)
        valid_files = total_files - len(missing_files) - len(corrupted_files)
        
        print(f"Verification Results:")
        print(f"  Valid files: {valid_files}/{total_files}")
        print(f"  Missing files: {len(missing_files)}")
        print(f"  Corrupted files: {len(corrupted_files)}")
        
        if missing_files:
            print(f"Missing files: {missing_files[:5]}...")  # Show first 5
        
        if corrupted_files:
            print(f"Corrupted files: {corrupted_files[:5]}...")  # Show first 5
        
        return len(missing_files) == 0 and len(corrupted_files) == 0
    
    def run_generation(self):
        """Run the complete mel-spectrogram generation process"""
        print("Starting mel-spectrogram generation")
        print("=" * 60)
        
        try:
            # Step 1: Load corpus data
            df = self.load_corpus_data()
            
            if len(df) == 0:
                raise ValueError("No data found in corpus CSV")
            
            # Step 2: Generate mel-spectrograms
            processed_df = self.process_all_audio(df)
            
            if len(processed_df) == 0:
                raise ValueError("No mel-spectrograms were successfully generated")
            
            # Step 3: Update corpus CSV
            output_csv = self.update_corpus_csv(processed_df)
            
            # Step 4: Analyze statistics
            stats = self.analyze_mel_statistics(processed_df)
            
            # Step 5: Verify files
            verification_passed = self.verify_mel_files(processed_df)
            
            if verification_passed:
                print("\nAll mel-spectrograms generated and verified successfully!")
            else:
                print("\nSome mel-spectrograms may have issues. Check verification results above.")
            
            return True, processed_df, stats
            
        except Exception as e:
            print(f"Mel-spectrogram generation failed: {e}")
            import traceback
            traceback.print_exc()
            return False, None, None

def main():
    """Main function"""
    print("Mel-Spectrogram Generator for TTS Data")
    print("Generating mel-spectrograms for all audio in data/raw/audio/")
    print()
    
    # Create generator
    generator = MelSpectrogramGenerator()
    
    # Run generation
    success, df, stats = generator.run_generation()
    
    if success:
        print("\nGeneration completed successfully!")
        print("\nNext steps:")
        print("1. Check mel-spectrograms in data/raw/mel/")
        print("2. Review updated corpus in data/raw/audio-mel-corpus.csv")
        print("3. Use this data for TTS model training")
    else:
        print("\nGeneration failed. Please check the error messages above.")

if __name__ == "__main__":
    main()