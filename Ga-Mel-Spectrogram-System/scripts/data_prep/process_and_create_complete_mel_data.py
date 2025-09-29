#!/usr/bin/env python3
"""
Processed Corpus Creator
Creates final processed corpus CSV with all paths (audio, mel, text, phonemes)
Saves to data/processed/processed_corpus.csv
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
import os

class ProcessedCorpusCreator:
    def __init__(self, project_root="."):
        self.project_root = Path(project_root)
        
        # Input paths
        self.audio_mel_csv = self.project_root / "data" / "raw" / "audio-mel-corpus.csv"
        self.mel_stats_json = self.project_root / "data" / "raw" / "mel_statistics.json"
        
        # Output paths
        self.processed_dir = self.project_root / "data" / "processed"
        self.output_csv = self.processed_dir / "processed_corpus.csv"
        
        # Create processed directory
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Processed Corpus Creator")
        print(f"Input: {self.audio_mel_csv}")
        print(f"Output: {self.output_csv}")
    
    def load_data(self):
        """Load the audio-mel corpus and mel statistics"""
        print("Loading input data...")
        
        # Load audio-mel corpus
        if not self.audio_mel_csv.exists():
            raise FileNotFoundError(f"Audio-mel corpus not found: {self.audio_mel_csv}")
        
        df = pd.read_csv(self.audio_mel_csv)
        print(f"Loaded {len(df)} entries from audio-mel corpus")
        
        # Load mel statistics
        mel_stats = None
        if self.mel_stats_json.exists():
            with open(self.mel_stats_json, 'r') as f:
                mel_stats = json.load(f)
            print("Loaded mel-spectrogram statistics")
        
        return df, mel_stats
    
    def validate_files(self, df):
        """Validate that all referenced files exist"""
        print("Validating file existence...")
        
        missing_audio = []
        missing_mel = []
        
        for idx, row in df.iterrows():
            # Check audio file
            audio_path = self.project_root / row['audio_file']
            if not audio_path.exists():
                missing_audio.append(audio_path)
            
            # Check mel file
            mel_path = self.project_root / row['mel_file']
            if not mel_path.exists():
                missing_mel.append(mel_path)
        
        print(f"Validation results:")
        print(f"  Audio files: {len(df) - len(missing_audio)}/{len(df)} found")
        print(f"  Mel files: {len(df) - len(missing_mel)}/{len(df)} found")
        
        if missing_audio:
            print(f"  Missing audio files: {len(missing_audio)}")
            for i, path in enumerate(missing_audio[:3]):
                print(f"    {path}")
            if len(missing_audio) > 3:
                print(f"    ... and {len(missing_audio) - 3} more")
        
        if missing_mel:
            print(f"  Missing mel files: {len(missing_mel)}")
            for i, path in enumerate(missing_mel[:3]):
                print(f"    {path}")
            if len(missing_mel) > 3:
                print(f"    ... and {len(missing_mel) - 3} more")
        
        # Filter out entries with missing files
        valid_indices = []
        for idx, row in df.iterrows():
            audio_path = self.project_root / row['audio_file']
            mel_path = self.project_root / row['mel_file']
            
            if audio_path.exists() and mel_path.exists():
                valid_indices.append(idx)
        
        valid_df = df.iloc[valid_indices].reset_index(drop=True)
        
        if len(valid_df) < len(df):
            print(f"Filtered dataset: {len(valid_df)}/{len(df)} entries with valid files")
        
        return valid_df
    
    def create_processed_corpus(self, df, mel_stats):
        """Create the final processed corpus with clean structure"""
        print("Creating processed corpus...")
        
        processed_entries = []
        
        for idx, row in df.iterrows():
            # Create a clean entry with standardized columns
            entry = {
                # Identifiers
                'sample_id': f"ga_sample_{idx:05d}",
                'book': row.get('book', 'unknown'),
                
                # File paths (relative to project root)
                'audio_file': row['audio_file'],
                'mel_file': row['mel_file'],
                
                # Text content
                'text': str(row['text']).strip(),
                'phonemes': str(row['phonemes']).strip(),
                
                # Duration information
                'duration_seconds': float(row['duration']),
                'duration_minutes': float(row['duration']) / 60.0,
                
                # Mel-spectrogram information
                'mel_frames': int(row['mel_frames']),
                'mel_bins': int(row['mel_bins']),
                'mel_duration_frames': int(row['mel_frames']),
                
                # Calculated features
                'text_length': len(str(row['text'])),
                'phoneme_count': len(str(row['phonemes']).split()),
                'words_count': len(str(row['text']).split()),
                
                # Frame rate (for validation)
                'frame_rate': float(row['mel_frames']) / float(row['duration']) if float(row['duration']) > 0 else 0,
            }
            
            processed_entries.append(entry)
        
        processed_df = pd.DataFrame(processed_entries)
        
        print(f"Created processed corpus with {len(processed_df)} entries")
        return processed_df
    
    def add_statistics_and_metadata(self, df, mel_stats):
        """Add dataset statistics and metadata"""
        print("Adding dataset statistics...")
        
        # Calculate dataset statistics
        total_duration = df['duration_seconds'].sum()
        total_hours = total_duration / 3600
        
        dataset_stats = {
            'total_samples': len(df),
            'total_duration_seconds': float(total_duration),
            'total_duration_hours': float(total_hours),
            'average_duration_seconds': float(df['duration_seconds'].mean()),
            'min_duration_seconds': float(df['duration_seconds'].min()),
            'max_duration_seconds': float(df['duration_seconds'].max()),
            'total_text_length': int(df['text_length'].sum()),
            'total_phonemes': int(df['phoneme_count'].sum()),
            'total_words': int(df['words_count'].sum()),
            'unique_phonemes': len(set(' '.join(df['phonemes']).split())),
            'mel_frame_statistics': {
                'min_frames': int(df['mel_frames'].min()),
                'max_frames': int(df['mel_frames'].max()),
                'mean_frames': float(df['mel_frames'].mean()),
                'total_frames': int(df['mel_frames'].sum())
            }
        }
        
        # Add mel parameters if available
        if mel_stats and 'mel_parameters' in mel_stats:
            dataset_stats['mel_parameters'] = mel_stats['mel_parameters']
        
        # Save statistics
        stats_file = self.processed_dir / "dataset_statistics.json"
        with open(stats_file, 'w') as f:
            json.dump(dataset_stats, f, indent=2)
        
        print(f"Dataset statistics:")
        print(f"  Total samples: {dataset_stats['total_samples']}")
        print(f"  Total duration: {dataset_stats['total_duration_hours']:.2f} hours")
        print(f"  Average duration: {dataset_stats['average_duration_seconds']:.1f} seconds")
        print(f"  Total phonemes: {dataset_stats['total_phonemes']}")
        print(f"  Unique phonemes: {dataset_stats['unique_phonemes']}")
        print(f"Statistics saved to: {stats_file}")
        
        return dataset_stats
    
    def save_processed_corpus(self, df):
        """Save the processed corpus CSV"""
        print(f"Saving processed corpus to: {self.output_csv}")
        
        # Save main corpus
        df.to_csv(self.output_csv, index=False)
        
        print(f"Saved {len(df)} entries to processed corpus")
        
        # Show sample entries
        print("\nSample processed corpus entries:")
        print("-" * 120)
        
        for i in range(min(3, len(df))):
            row = df.iloc[i]
            print(f"ID: {row['sample_id']}")
            print(f"Audio: {row['audio_file']}")
            print(f"Mel: {row['mel_file']}")
            print(f"Text: {row['text'][:70]}...")
            print(f"Phonemes: {row['phonemes'][:70]}...")
            print(f"Duration: {row['duration_seconds']:.2f}s, Frames: {row['mel_frames']}, Words: {row['words_count']}")
            print("-" * 120)
        
        return self.output_csv
    
    def create_training_ready_files(self, df):
        """Create additional files ready for training"""
        print("Creating training-ready files...")
        
        # Create simple text file format for some TTS frameworks
        simple_format_file = self.processed_dir / "simple_corpus.txt"
        
        with open(simple_format_file, 'w', encoding='utf-8') as f:
            for _, row in df.iterrows():
                # Format: audio_path|text|phonemes
                f.write(f"{row['audio_file']}|{row['text']}|{row['phonemes']}\n")
        
        print(f"Simple format saved to: {simple_format_file}")
        
        # Create phoneme vocabulary file
        all_phonemes = set()
        for phonemes_str in df['phonemes']:
            phonemes = str(phonemes_str).split()
            all_phonemes.update(phonemes)
        
        phoneme_vocab = {
            'special_tokens': ['<pad>', '<sos>', '<eos>', '<unk>', '<sil>', '<sp>'],
            'phonemes': sorted(list(all_phonemes)),
            'vocab_size': len(all_phonemes) + 6  # +6 for special tokens
        }
        
        vocab_file = self.processed_dir / "phoneme_vocabulary.json"
        with open(vocab_file, 'w', encoding='utf-8') as f:
            json.dump(phoneme_vocab, f, indent=2, ensure_ascii=False)
        
        print(f"Phoneme vocabulary saved to: {vocab_file}")
        print(f"Vocabulary size: {phoneme_vocab['vocab_size']} tokens")
        
        return simple_format_file, vocab_file
    
    def run_creation(self):
        """Run the complete processed corpus creation"""
        print("Creating processed corpus from raw data")
        print("=" * 60)
        
        try:
            # Step 1: Load input data
            df, mel_stats = self.load_data()
            
            if len(df) == 0:
                raise ValueError("No data found in audio-mel corpus")
            
            # Step 2: Validate file existence
            valid_df = self.validate_files(df)
            
            if len(valid_df) == 0:
                raise ValueError("No entries with valid audio and mel files")
            
            # Step 3: Create processed corpus
            processed_df = self.create_processed_corpus(valid_df, mel_stats)
            
            # Step 4: Add statistics
            stats = self.add_statistics_and_metadata(processed_df, mel_stats)
            
            # Step 5: Save processed corpus
            output_file = self.save_processed_corpus(processed_df)
            
            # Step 6: Create training-ready files
            simple_file, vocab_file = self.create_training_ready_files(processed_df)
            
            print("\nProcessed corpus creation completed successfully!")
            print(f"Main corpus: {output_file}")
            print(f"Simple format: {simple_file}")
            print(f"Vocabulary: {vocab_file}")
            
            return True, processed_df, stats
            
        except Exception as e:
            print(f"Processed corpus creation failed: {e}")
            import traceback
            traceback.print_exc()
            return False, None, None

def main():
    """Main function"""
    print("Processed Corpus Creator")
    print("Creating final processed corpus with all file paths")
    print()
    
    # Create corpus creator
    creator = ProcessedCorpusCreator()
    
    # Run creation
    success, df, stats = creator.run_creation()
    
    if success:
        print("\nCreation completed successfully!")
        print("\nGenerated files:")
        print("- data/processed/processed_corpus.csv (main corpus)")
        print("- data/processed/simple_corpus.txt (training format)")
        print("- data/processed/phoneme_vocabulary.json (vocabulary)")
        print("- data/processed/dataset_statistics.json (statistics)")
        print("\nReady for TTS training!")
    else:
        print("\nCreation failed. Please check the error messages above.")

if __name__ == "__main__":
    main()