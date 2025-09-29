#!/usr/bin/env python3
"""
Simple TTS Data Importer
Copies data from GA_BIBLE_PROJECT into data/raw/ structure
No data splitting - just raw data import
"""

import pandas as pd
import os
import shutil
import librosa
import soundfile as sf
from pathlib import Path
from tqdm import tqdm

class SimpleTTSImporter:
    def __init__(self, 
                 bible_project_path="/mnt/c/Users/HP/Ga_Bible_Project",
                 tts_project_root="."):
        
        self.bible_path = Path(bible_project_path)
        self.tts_root = Path(tts_project_root)
        
        # Source CSV file from Bible project
        self.source_csv = self.bible_path / "organized_data_with_phonemes.csv"
        
        # Target paths in TTS project
        self.target_csv = self.tts_root / "data" / "raw" / "audio-text-corpus.csv"
        self.target_audio_dir = self.tts_root / "data" / "raw" / "audio"
        
        # Audio settings
        self.target_sample_rate = 24000
        
        print(f"Source: {self.bible_path}")
        print(f"Target: {self.tts_root}")
    
    def setup_directories(self):
        """Create necessary directories"""
        directories = [
            self.tts_root / "data" / "raw",
            self.target_audio_dir
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            print(f"Created directory: {directory}")
    
    def load_source_data(self):
        """Load data from Bible project CSV"""
        print(f"Loading source data from: {self.source_csv}")
        
        if not self.source_csv.exists():
            raise FileNotFoundError(f"Source CSV not found: {self.source_csv}")
        
        df = pd.read_csv(self.source_csv)
        print(f"Loaded {len(df)} entries from source")
        
        # Validate required columns
        required_columns = ['audio_file', 'text', 'duration', 'phonemes']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Clean data - remove entries without phonemes or invalid duration
        initial_count = len(df)
        
        df = df[
            df['phonemes'].notna() & 
            (df['phonemes'] != '') & 
            (df['phonemes'].str.strip() != '') &
            df['duration'].notna() & 
            (df['duration'] > 0)
        ].reset_index(drop=True)
        
        print(f"Valid entries after cleaning: {len(df)}/{initial_count}")
        
        return df
    
    def copy_and_process_audio(self, df):
        """Copy audio files and update dataframe with new paths"""
        print("Copying and processing audio files...")
        
        processed_entries = []
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing audio"):
            try:
                # Construct source audio path
                # Handle both forward and backward slashes
                audio_file_path = str(row['audio_file']).replace('\\', '/').replace('/', os.sep)
                source_audio_path = self.bible_path / audio_file_path
                
                if not source_audio_path.exists():
                    print(f"Warning: Audio file not found: {source_audio_path}")
                    continue
                
                # Load and process audio
                audio, sr = librosa.load(str(source_audio_path), sr=None)
                
                # Resample if necessary
                if sr != self.target_sample_rate:
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=self.target_sample_rate)
                
                # Light normalization
                audio = librosa.util.normalize(audio)
                
                # Create new filename with zero-padded index
                new_filename = f"audio_{idx:05d}.wav"
                target_audio_path = self.target_audio_dir / new_filename
                
                # Save processed audio
                sf.write(str(target_audio_path), audio, self.target_sample_rate)
                
                # Create new entry with updated path
                new_entry = row.copy()
                new_entry['audio_file'] = f"data/raw/audio/{new_filename}"
                
                processed_entries.append(new_entry)
                
            except Exception as e:
                print(f"Error processing {source_audio_path}: {e}")
                continue
        
        processed_df = pd.DataFrame(processed_entries)
        print(f"Successfully processed {len(processed_df)} audio files")
        
        return processed_df
    
    def save_corpus_csv(self, df):
        """Save the processed dataframe as audio-text-corpus.csv"""
        print(f"Saving corpus CSV to: {self.target_csv}")
        
        # Ensure the directory exists
        self.target_csv.parent.mkdir(parents=True, exist_ok=True)
        
        # Save CSV
        df.to_csv(self.target_csv, index=False)
        
        print(f"Saved {len(df)} entries to {self.target_csv}")
        
        # Print sample entries for verification
        print("\nSample entries:")
        print("-" * 80)
        for i in range(min(3, len(df))):
            row = df.iloc[i]
            print(f"Audio: {row['audio_file']}")
            print(f"Text: {row['text'][:80]}...")
            print(f"Duration: {row['duration']:.2f}s")
            print(f"Phonemes: {str(row['phonemes'])[:80]}...")
            print("-" * 80)
    
    def generate_summary(self, df):
        """Generate import summary"""
        total_duration = df['duration'].sum()
        total_hours = total_duration / 3600
        avg_duration = df['duration'].mean()
        
        # Count phonemes
        all_phonemes = []
        for phonemes_str in df['phonemes']:
            phonemes = str(phonemes_str).split()
            all_phonemes.extend(phonemes)
        
        unique_phonemes = len(set(all_phonemes))
        
        summary = {
            'import_completed': True,
            'total_samples': len(df),
            'total_duration_hours': round(total_hours, 2),
            'average_duration_seconds': round(avg_duration, 2),
            'unique_phonemes': unique_phonemes,
            'total_phoneme_tokens': len(all_phonemes),
            'target_sample_rate': self.target_sample_rate,
            'corpus_file': str(self.target_csv),
            'audio_directory': str(self.target_audio_dir)
        }
        
        print(f"\nImport Summary:")
        print("=" * 50)
        print(f"Total samples: {summary['total_samples']}")
        print(f"Total duration: {summary['total_duration_hours']:.2f} hours")
        print(f"Average duration: {summary['average_duration_seconds']:.1f} seconds")
        print(f"Unique phonemes: {summary['unique_phonemes']}")
        print(f"Sample rate: {summary['target_sample_rate']} Hz")
        print(f"Corpus saved to: {summary['corpus_file']}")
        print(f"Audio saved to: {summary['audio_directory']}")
        
        return summary
    
    def run_import(self):
        """Run the complete import process"""
        print("Starting simple TTS data import")
        print("=" * 50)
        
        try:
            # Step 1: Setup directories
            self.setup_directories()
            
            # Step 2: Load source data
            df = self.load_source_data()
            
            if len(df) == 0:
                raise ValueError("No valid data found in source CSV")
            
            # Step 3: Copy and process audio files
            processed_df = self.copy_and_process_audio(df)
            
            if len(processed_df) == 0:
                raise ValueError("No audio files were successfully processed")
            
            # Step 4: Save corpus CSV
            self.save_corpus_csv(processed_df)
            
            # Step 5: Generate summary
            summary = self.generate_summary(processed_df)
            
            print("\nImport completed successfully!")
            return True, summary
            
        except Exception as e:
            print(f"Import failed: {e}")
            import traceback
            traceback.print_exc()
            return False, None

def main():
    """Main function"""
    print("Simple TTS Data Importer")
    print("Importing data from GA_BIBLE_PROJECT to data/raw/")
    print()
    
    # Create importer
    importer = SimpleTTSImporter()
    
    # Run import
    success, summary = importer.run_import()
    
    if success:
        print("\nNext steps:")
        print("1. Review the data in data/raw/audio-text-corpus.csv")
        print("2. Check audio files in data/raw/audio/")
        print("3. Use this data for TTS training or further processing")
    else:
        print("\nImport failed. Please check the error messages above.")

if __name__ == "__main__":
    main()