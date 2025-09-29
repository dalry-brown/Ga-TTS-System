import pandas as pd
import unicodedata
import re
from sklearn.model_selection import train_test_split
import os

def normalize_text(text):
    """Normalize Unicode text using NFC normalization"""
    return unicodedata.normalize('NFC', text.strip())

def clean_phonemes(phoneme_str):
    """Clean and standardize phoneme representation"""
    # Remove quotes and extra spaces
    phoneme_str = phoneme_str.strip('"\'')
    
    # Split on spaces and rejoin to normalize spacing
    phonemes = phoneme_str.split()
    
    # Join with single spaces
    return ' '.join(phonemes)

def prepare_ga_g2p_data(csv_path):
    """Prepare Ga data for neural G2P training"""
    
    print("🔄 Loading Ga dataset...")
    
    # Load the CSV
    df = pd.read_csv(csv_path, encoding='utf-8')
    print(f"Loaded {len(df)} rows")
    
    # Show sample data
    print("\n📊 Sample data:")
    print(df.head(3))
    
    # Clean and normalize
    print("\n🧹 Cleaning data...")
    df['word'] = df['word'].apply(normalize_text)
    df['phoneme'] = df['phoneme'].apply(lambda x: clean_phonemes(str(x)))
    df['meaning'] = df['meaning'].apply(lambda x: normalize_text(str(x)))
    
    # Remove any rows with missing data
    initial_count = len(df)
    df = df.dropna()
    print(f"Removed {initial_count - len(df)} rows with missing data")
    
    # Create G2P format: input_text → output_phonemes
    g2p_data = []
    
    for _, row in df.iterrows():
        word = row['word']
        phonemes = row['phoneme']
        
        # Format: "word" -> "phoneme sequence"
        g2p_data.append({
            'input': word,
            'target': phonemes,
            'meaning': row['meaning']
        })
    
    print(f"\n✅ Prepared {len(g2p_data)} G2P pairs")
    
    # Show some examples
    print("\n🔍 Sample G2P pairs:")
    for i in range(min(5, len(g2p_data))):
        item = g2p_data[i]
        print(f"  {item['input']:15} → {item['target']}")
    
    # Split data: 80% train, 10% val, 10% test
    train_data, temp_data = train_test_split(g2p_data, test_size=0.2, random_state=42)
    val_data, test_data = train_test_split(temp_data, test_size=0.5, random_state=42)
    
    print(f"\n📊 Data splits:")
    print(f"  Training:   {len(train_data):,} pairs")
    print(f"  Validation: {len(val_data):,} pairs") 
    print(f"  Test:       {len(test_data):,} pairs")
    
    # Save splits
    os.makedirs('data/splits', exist_ok=True)
    
    # Save as simple text files for training
    def save_split(data, filename):
        with open(filename, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(f"{item['input']}\t{item['target']}\n")
    
    save_split(train_data, 'data/splits/train.txt')
    save_split(val_data, 'data/splits/val.txt')
    save_split(test_data, 'data/splits/test.txt')
    
    # Also save with meanings for reference
    def save_with_meaning(data, filename):
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("word\tphonemes\tmeaning\n")
            for item in data:
                f.write(f"{item['input']}\t{item['target']}\t{item['meaning']}\n")
    
    save_with_meaning(train_data, 'data/splits/train_with_meanings.txt')
    save_with_meaning(val_data, 'data/splits/val_with_meanings.txt')
    save_with_meaning(test_data, 'data/splits/test_with_meanings.txt')
    
    print(f"\n💾 Saved all splits to data/splits/")
    
    return len(train_data), len(val_data), len(test_data)

def analyze_dataset():
    """Analyze the prepared dataset"""
    
    print("\n📈 Dataset Analysis:")
    
    # Load train data for analysis
    with open('data/splits/train.txt', 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Analyze word lengths
    word_lengths = []
    phoneme_lengths = []
    
    for line in lines:
        word, phonemes = line.strip().split('\t')
        word_lengths.append(len(word))
        phoneme_lengths.append(len(phonemes.split()))
    
    print(f"  Average word length: {sum(word_lengths)/len(word_lengths):.1f} characters")
    print(f"  Average phoneme sequence length: {sum(phoneme_lengths)/len(phoneme_lengths):.1f} phonemes")
    print(f"  Max word length: {max(word_lengths)} characters")
    print(f"  Max phoneme sequence: {max(phoneme_lengths)} phonemes")
    
    # Analyze character and phoneme vocabularies
    all_chars = set()
    all_phonemes = set()
    
    for line in lines:
        word, phonemes = line.strip().split('\t')
        all_chars.update(word)
        all_phonemes.update(phonemes.split())
    
    print(f"  Unique characters: {len(all_chars)}")
    print(f"  Unique phonemes: {len(all_phonemes)}")
    
    print(f"\n🔤 Character vocabulary: {sorted(all_chars)}")
    print(f"\n🔊 Phoneme vocabulary: {sorted(all_phonemes)}")

if __name__ == "__main__":
    # Process the data
    train_size, val_size, test_size = prepare_ga_g2p_data('data/processed/cleaned_ga_lexicon.csv')
    
    # Analyze the dataset
    analyze_dataset()
    
    print(f"\n🎉 Data preparation complete!")
    print(f"   Ready to train neural G2P model with {train_size:,} training examples")