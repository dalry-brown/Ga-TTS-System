import pandas as pd
import re

# Script to fix quoting issues and clean phoneme clusters in a CSV file
def clean_phoneme_clusters(phoneme_str):
    """Clean phoneme clusters and superscripts in phoneme sequences"""
    
    # Convert to string and normalize spaces
    phoneme_str = str(phoneme_str).strip().strip('"\'')
    
    # Define clusters that should NOT have spaces
    clusters_to_fix = [
        'gb', 'gʷ', 'hʷ', 'dʒ', 'dʒʷ', 'kp', 'kʷ', 
        'ŋm', 'ŋʷ', 'ʃʷ', 'tʃ', 'tʃʷ'
    ]
    
    # Fix each cluster by removing spaces between its components
    for cluster in clusters_to_fix:
        # Create spaced version (e.g., "g b" for "gb")
        spaced_cluster = ' '.join(list(cluster))
        # Replace spaced version with non-spaced version
        phoneme_str = phoneme_str.replace(spaced_cluster, cluster)
    
    # Handle superscripts more generally
    # Pattern: consonant + space + superscript character
    superscript_pattern = r'([bcdfghjklmnpqrstvwxyzɲŋʃʒθðʔ])\s+([ʷʰʲⁿ])'
    phoneme_str = re.sub(superscript_pattern, r'\1\2', phoneme_str, flags=re.IGNORECASE)
    
    # Handle specific superscript cases that might be missed
    specific_superscripts = [
        ('ʃ ʷ', 'ʃʷ'), ('t ʃ', 'tʃ'), ('d ʒ', 'dʒ'), ('g ʷ', 'gʷ'),
        ('k ʷ', 'kʷ'), ('h ʷ', 'hʷ'), ('ŋ ʷ', 'ŋʷ'), ('ŋ m', 'ŋm'),
        ('k p', 'kp'), ('g b', 'gb'), ('t ʃ ʷ', 'tʃʷ'), ('d ʒ ʷ', 'dʒʷ'),
    ]
    
    for spaced, fixed in specific_superscripts:
        phoneme_str = phoneme_str.replace(spaced, fixed)
    
    # Clean up multiple spaces
    phoneme_str = re.sub(r'\s+', ' ', phoneme_str).strip()
    
    return phoneme_str

def parse_csv_line(line, line_num):
    """Parse a single CSV line manually"""
    
    line = line.strip()
    
    # Remove trailing comma if present
    if line.endswith(','):
        line = line[:-1]
    
    # Handle quoted fields properly
    fields = []
    current_field = ""
    in_quotes = False
    i = 0
    
    while i < len(line):
        char = line[i]
        
        if char == '"':
            in_quotes = not in_quotes
        elif char == ',' and not in_quotes:
            fields.append(current_field.strip().strip('"'))
            current_field = ""
            i += 1
            continue
        
        current_field += char
        i += 1
    
    # Add the last field
    fields.append(current_field.strip().strip('"'))
    
    # Must have exactly 3 fields
    if len(fields) != 3:
        return None, f"Expected 3 fields, got {len(fields)}: {fields}"
    
    word, phoneme, meaning = fields
    
    # Clean and validate
    word = word.strip()
    phoneme = clean_phoneme_clusters(phoneme)  # Apply phoneme cleaning here!
    meaning = meaning.strip()
    
    if not word or not phoneme:
        return None, f"Empty word or phoneme: '{word}', '{phoneme}'"
    
    return {'word': word, 'phoneme': phoneme, 'meaning': meaning}, None

def fix_csv_comprehensive(input_file, output_file):
    """Fix all CSV issues and clean phonemes in one go"""
    
    print(f"🔧 Comprehensively cleaning and clustering CSV components: {input_file}")
    
    good_rows = []
    bad_rows = []
    phoneme_changes = 0
    
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Process header
    header_line = lines[0].strip()
    print(f"Header: {header_line}")
    
    # Process data lines
    for line_num, line in enumerate(lines[1:], start=2):
        row_data, error = parse_csv_line(line, line_num)
        
        if row_data:
            # Check if phonemes were changed during cleaning
            original_phoneme = line.split(',')[1].strip().strip('"\'')
            if clean_phoneme_clusters(original_phoneme) != original_phoneme:
                phoneme_changes += 1
                if phoneme_changes <= 5:  # Show first 5 changes
                    print(f"  Line {line_num}: Phoneme cleaned")
            
            good_rows.append(row_data)
        else:
            bad_rows.append((line_num, error, line.strip()[:100]))
            if len(bad_rows) <= 10:  # Show first 10 errors
                print(f"  ❌ Line {line_num}: {error}")
    
    print(f"\n📊 Results:")
    print(f"  ✅ Successfully parsed: {len(good_rows)} rows")
    print(f"  ❌ Failed to parse: {len(bad_rows)} rows")
    print(f"  🔧 Phonemes cleaned: {phoneme_changes} rows")
    
    if bad_rows:
        print(f"\nFirst few problematic lines:")
        for line_num, error, content in bad_rows[:5]:
            print(f"  Line {line_num}: {error}")
            print(f"    Content: {content}...")
    
    # Create DataFrame and save
    if good_rows:
        df = pd.DataFrame(good_rows)
        
        # Show sample results
        print(f"\n📊 Sample cleaned data:")
        print(df.head(3)[['word', 'phoneme']])
        
        # Save to CSV
        df.to_csv(output_file, index=False, encoding='utf-8', quoting=1)  # Quote all fields
        print(f"\n💾 Saved {len(df)} clean rows to: {output_file}")
        
        return len(df)
    else:
        print("❌ No valid rows found!")
        return 0

if __name__ == "__main__":
    input_file = 'data/raw/ga_lexicon.csv'
    output_file = 'data/processed/cleaned_ga_lexicon.csv'
    
    try:
        row_count = fix_csv_comprehensive(input_file, output_file)
        
        if row_count > 0:
            print(f"\n🎉 CSV comprehensive fix complete!")
            print(f"   {row_count} rows successfully processed")
            print(f"   Phonemes cleaned automatically")
            print(f"   Ready for G2P training!")
            
            # Test loading with pandas to make sure it works
            print(f"\n🔍 Verification test:")
            test_df = pd.read_csv(output_file)
            print(f"   ✅ Pandas can load {len(test_df)} rows successfully")
            
        else:
            print("❌ No valid data could be extracted")
            
    except FileNotFoundError:
        print(f"❌ Input file not found: {input_file}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")