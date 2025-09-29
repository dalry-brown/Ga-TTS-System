#!/usr/bin/env python3
"""
Data Splitting Script for Ga TTS System
Splits processed corpus into train/validation sets with stratification
"""

import pandas as pd
import numpy as np
import json
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
from collections import Counter
import argparse

def validate_files(df):
    """Validate that audio and mel files exist"""
    print("Validating file existence...")
    
    missing_audio = []
    missing_mel = []
    
    for idx, row in df.iterrows():
        if not os.path.exists(row['audio_file']):
            missing_audio.append(row['sample_id'])
        if not os.path.exists(row['mel_file']):
            missing_mel.append(row['sample_id'])
    
    if missing_audio:
        print(f"WARNING: {len(missing_audio)} missing audio files")
    if missing_mel:
        print(f"WARNING: {len(missing_mel)} missing mel files")
    
    # Filter out missing files
    valid_mask = df['audio_file'].apply(os.path.exists) & df['mel_file'].apply(os.path.exists)
    valid_df = df[valid_mask].copy()
    
    print(f"Valid samples: {len(valid_df)}/{len(df)}")
    return valid_df

def create_duration_bins(df, n_bins=5, min_samples_per_bin=2):
    """Create duration bins for stratified splitting"""
    df = df.copy()
    
    # Create initial duration bins
    df['duration_bin'] = pd.cut(df['duration_seconds'], 
                               bins=n_bins, 
                               labels=False, 
                               duplicates='drop')
    
    print("Initial duration bin distribution:")
    bin_counts = df['duration_bin'].value_counts().sort_index()
    
    # Check for bins with too few samples
    small_bins = bin_counts[bin_counts < min_samples_per_bin]
    
    if len(small_bins) > 0:
        print(f"Found {len(small_bins)} bins with < {min_samples_per_bin} samples")
        
        # Merge small bins with adjacent bins
        for small_bin in small_bins.index:
            # Find the best adjacent bin to merge with
            if small_bin > 0 and bin_counts.get(small_bin - 1, 0) > 0:
                # Merge with previous bin
                df.loc[df['duration_bin'] == small_bin, 'duration_bin'] = small_bin - 1
                print(f"  Merged bin {small_bin} into bin {small_bin - 1}")
            elif small_bin < df['duration_bin'].max() and bin_counts.get(small_bin + 1, 0) > 0:
                # Merge with next bin
                df.loc[df['duration_bin'] == small_bin, 'duration_bin'] = small_bin + 1
                print(f"  Merged bin {small_bin} into bin {small_bin + 1}")
            else:
                # Merge with the largest bin
                largest_bin = bin_counts.idxmax()
                df.loc[df['duration_bin'] == small_bin, 'duration_bin'] = largest_bin
                print(f"  Merged bin {small_bin} into largest bin {largest_bin}")
    
    # Show final distribution
    print("Final duration bin distribution:")
    final_bin_counts = df['duration_bin'].value_counts().sort_index()
    for bin_idx, count in final_bin_counts.items():
        duration_range = df[df['duration_bin'] == bin_idx]['duration_seconds']
        min_dur, max_dur = duration_range.min(), duration_range.max()
        print(f"  Bin {bin_idx}: ({min_dur:.2f}s - {max_dur:.2f}s) - {count} samples")
    
    return df

def extract_phoneme_vocabulary(df):
    """Extract phoneme vocabulary from dataset"""
    all_phonemes = set()
    
    for phonemes_str in df['phonemes']:
        if pd.notna(phonemes_str):
            # Split phonemes and add to vocabulary
            phonemes = phonemes_str.strip().split()
            all_phonemes.update(phonemes)
    
    # Create vocabulary with special tokens
    special_tokens = ['<pad>', '<sos>', '<eos>', '<unk>', '<sil>', '<sp>']
    phoneme_list = special_tokens + sorted(list(all_phonemes))
    
    vocab = {phoneme: idx for idx, phoneme in enumerate(phoneme_list)}
    
    print(f"Phoneme vocabulary size: {len(vocab)}")
    print(f"Special tokens: {special_tokens}")
    print(f"Regular phonemes: {len(all_phonemes)}")
    
    return vocab, phoneme_list

def save_training_config(train_df, val_df, vocab, output_dir):
    """Save training configuration"""
    config = {
        "dataset_info": {
            "total_samples": len(train_df) + len(val_df),
            "train_samples": len(train_df),
            "val_samples": len(val_df),
            "split_ratio": len(train_df) / (len(train_df) + len(val_df))
        },
        "data_stats": {
            "min_duration": float(train_df['duration_seconds'].min()),
            "max_duration": float(train_df['duration_seconds'].max()),
            "mean_duration": float(train_df['duration_seconds'].mean()),
            "total_duration_hours": float(train_df['duration_seconds'].sum() / 3600),
            "min_mel_frames": int(train_df['mel_frames'].min()),
            "max_mel_frames": int(train_df['mel_frames'].max()),
            "mean_mel_frames": float(train_df['mel_frames'].mean())
        },
        "vocabulary": {
            "size": len(vocab),
            "phonemes": len(vocab) - 6,  # Exclude special tokens
            "special_tokens": 6
        },
        "mel_config": {
            "mel_bins": 80,
            "sample_rate": 24000,
            "hop_length": 300,
            "n_fft": 2048
        }
    }
    
    config_path = output_dir / "training_config.json"
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    print(f"Training config saved to: {config_path}")
    return config

def save_datasets(train_df, val_df, vocab, phoneme_list, output_dir):
    """Save train/val datasets in multiple formats"""
    
    # Save CSV files
    train_csv = output_dir / "train.csv"
    val_csv = output_dir / "val.csv"
    
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    
    print(f"Saved train CSV: {train_csv} ({len(train_df)} samples)")
    print(f"Saved val CSV: {val_csv} ({len(val_df)} samples)")
    
    # Save simple TXT format for training scripts
    def save_simple_format(df, filepath):
        with open(filepath, 'w', encoding='utf-8') as f:
            for _, row in df.iterrows():
                # Format: audio_path|mel_path|phonemes|text
                line = f"{row['audio_file']}|{row['mel_file']}|{row['phonemes']}|{row['text']}\n"
                f.write(line)
    
    train_txt = output_dir / "train.txt"
    val_txt = output_dir / "val.txt"
    
    save_simple_format(train_df, train_txt)
    save_simple_format(val_df, val_txt)
    
    print(f"Saved train TXT: {train_txt}")
    print(f"Saved val TXT: {val_txt}")
    
    # Save vocabulary
    vocab_path = output_dir / "phoneme_vocab.json"
    vocab_data = {
        "vocab": vocab,
        "phoneme_list": phoneme_list,
        "size": len(vocab)
    }
    
    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump(vocab_data, f, indent=2, ensure_ascii=False)
    
    print(f"Saved vocabulary: {vocab_path}")

def split_dataset(input_file, output_dir, train_ratio=0.9, random_state=42):
    """Main function to split dataset"""
    
    print("Ga TTS Data Splitting")
    print("=" * 50)
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load processed corpus
    print(f"Loading data from: {input_file}")
    df = pd.read_csv(input_file)
    print(f"Loaded {len(df)} samples")
    
    # Validate files
    df = validate_files(df)
    
    if len(df) == 0:
        raise ValueError("No valid samples found!")
    
    # Create duration bins for stratification
    df = create_duration_bins(df)
    
    # Extract vocabulary
    vocab, phoneme_list = extract_phoneme_vocabulary(df)
    
    # Split data with stratification
    print(f"\nSplitting data: {train_ratio:.1%} train, {1-train_ratio:.1%} validation")
    
    try:
        # Try stratified split first
        train_df, val_df = train_test_split(
            df,
            test_size=1-train_ratio,
            random_state=random_state,
            stratify=df['duration_bin']
        )
        print("Using stratified split")
        
    except ValueError as e:
        print(f"Stratified split failed: {e}")
        print("Falling back to random split...")
        
        # Fall back to random split without stratification
        train_df, val_df = train_test_split(
            df,
            test_size=1-train_ratio,
            random_state=random_state
        )
        print("Using random split")
    
    # Remove duration_bin column (only needed for splitting)
    train_df = train_df.drop('duration_bin', axis=1)
    val_df = val_df.drop('duration_bin', axis=1)
    
    print(f"Train samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    
    # Save datasets
    save_datasets(train_df, val_df, vocab, phoneme_list, output_dir)
    
    # Save training config
    config = save_training_config(train_df, val_df, vocab, output_dir)
    
    # Summary
    print(f"\nDataset Split Summary:")
    print(f"=" * 50)
    print(f"Total samples: {len(train_df) + len(val_df)}")
    print(f"Train: {len(train_df)} ({len(train_df)/(len(train_df)+len(val_df))*100:.1f}%)")
    print(f"Validation: {len(val_df)} ({len(val_df)/(len(train_df)+len(val_df))*100:.1f}%)")
    print(f"Total duration: {config['data_stats']['total_duration_hours']:.2f} hours")
    print(f"Vocabulary size: {len(vocab)} phonemes")
    print(f"Files saved to: {output_dir}")
    
    return train_df, val_df, vocab

def main():
    parser = argparse.ArgumentParser(description="Split Ga TTS dataset")
    parser.add_argument("--input", "-i", 
                       default="data/processed/processed_corpus.csv",
                       help="Input processed corpus CSV file")
    parser.add_argument("--output", "-o",
                       default="data/splits",
                       help="Output directory for splits")
    parser.add_argument("--train_ratio", "-r",
                       type=float, default=0.9,
                       help="Training set ratio (default: 0.9)")
    parser.add_argument("--random_state", "-s",
                       type=int, default=42,
                       help="Random state for reproducibility")
    
    args = parser.parse_args()
    
    try:
        split_dataset(
            input_file=args.input,
            output_dir=args.output,
            train_ratio=args.train_ratio,
            random_state=args.random_state
        )
        print("\n✅ Data splitting completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Error during data splitting: {e}")
        raise

if __name__ == "__main__":
    main()