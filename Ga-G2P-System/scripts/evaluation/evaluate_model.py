import torch
import torch.nn as nn
import json
import os
import argparse
from tqdm import tqdm
import numpy as np
from collections import defaultdict
import editdistance

class G2PModel(nn.Module):
    """G2P Model - copied from training script for evaluation"""
    
    def __init__(self, char_vocab_size, phoneme_vocab_size, d_model=256, nhead=8, num_layers=3, dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        self.char_vocab_size = char_vocab_size
        self.phoneme_vocab_size = phoneme_vocab_size
        
        # Embeddings with proper scaling
        self.char_embedding = nn.Embedding(char_vocab_size, d_model)
        self.phoneme_embedding = nn.Embedding(phoneme_vocab_size, d_model)
        
        # Initialize embeddings
        nn.init.xavier_uniform_(self.char_embedding.weight)
        nn.init.xavier_uniform_(self.phoneme_embedding.weight)
        
        # Positional encoding - registered as buffer
        self.register_buffer('pos_encoding', self.create_positional_encoding(1000, d_model))
        
        # Scale factor - registered as buffer
        self.register_buffer('scale', torch.sqrt(torch.FloatTensor([d_model])))
        
        # Transformer
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        
        # Output projection
        self.output_projection = nn.Linear(d_model, phoneme_vocab_size)
        nn.init.xavier_uniform_(self.output_projection.weight)
        
        self.dropout = nn.Dropout(dropout)
    
    def create_positional_encoding(self, max_len, d_model):
        """Create positional encoding"""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           -(torch.log(torch.tensor(10000.0)) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        return pe
    
    def forward(self, src, tgt):
        """Forward pass"""
        # Source (character) encoding
        src_embedded = self.char_embedding(src) * self.scale
        src_embedded = src_embedded + self.pos_encoding[:src_embedded.size(1)]
        src_embedded = self.dropout(src_embedded)
        
        # Target (phoneme) encoding
        tgt_embedded = self.phoneme_embedding(tgt) * self.scale
        tgt_embedded = tgt_embedded + self.pos_encoding[:tgt_embedded.size(1)]
        tgt_embedded = self.dropout(tgt_embedded)
        
        # Create target mask (causal mask)
        tgt_mask = self.transformer.generate_square_subsequent_mask(tgt.size(1)).to(tgt.device)
        
        # Create padding masks
        src_key_padding_mask = (src == 0)  # PAD = 0
        tgt_key_padding_mask = (tgt == 0)
        
        # Transformer forward
        output = self.transformer(
            src_embedded, 
            tgt_embedded, 
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask
        )
        
        # Project to vocabulary
        logits = self.output_projection(output)
        
        return logits
    
    def generate(self, src, max_len=50):
        """Generate phoneme sequence from character sequence (greedy decoding)"""
        self.eval()
        device = src.device
        batch_size = src.size(0)
        
        # Start with SOS token
        tgt = torch.full((batch_size, 1), 2, dtype=torch.long, device=device)  # 2 = <SOS>
        
        with torch.no_grad():
            for _ in range(max_len):
                # Get predictions
                logits = self.forward(src, tgt)
                
                # Get next token (greedy)
                next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                
                # Append to sequence
                tgt = torch.cat([tgt, next_token], dim=1)
                
                # Stop if all sequences have generated EOS (3 = <EOS>)
                if (next_token == 3).all():
                    break
        
        return tgt

class LengthFilteredEvaluator:
    """G2P Evaluator with length-based filtering"""
    
    def __init__(self, model_path, device=None):
        """Initialize evaluator with trained model"""
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
            
        print(f"Using device: {self.device}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Load vocabularies
        self.char_vocab = checkpoint['char_vocab']
        self.phoneme_vocab = checkpoint['phoneme_vocab']
        
        # Create reverse vocabularies for decoding
        self.idx_to_char = {v: k for k, v in self.char_vocab.items()}
        self.idx_to_phoneme = {v: k for k, v in self.phoneme_vocab.items()}
        
        # Initialize and load model
        model_config = checkpoint['model_config']
        self.model = G2PModel(**model_config).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"Loaded model from epoch {checkpoint['epoch']}")
        print(f"Model validation loss: {checkpoint['val_loss']:.4f}")
        
    def encode_word(self, word):
        """Encode a word to character indices"""
        tokens = list(word.lower())
        encoded = [self.char_vocab['<SOS>']]
        
        for char in tokens:
            encoded.append(self.char_vocab.get(char, self.char_vocab['<UNK>']))
        
        encoded.append(self.char_vocab['<EOS>'])
        return torch.tensor([encoded], dtype=torch.long, device=self.device)
    
    def decode_phonemes(self, phoneme_indices):
        """Decode phoneme indices to phoneme string"""
        phonemes = []
        for idx in phoneme_indices:
            if idx == self.phoneme_vocab['<SOS>']:
                continue
            elif idx == self.phoneme_vocab['<EOS>']:
                break
            elif idx == self.phoneme_vocab['<PAD>']:
                continue
            else:
                phonemes.append(self.idx_to_phoneme.get(idx.item(), '<UNK>'))
        
        return ' '.join(phonemes)
    
    def predict_single(self, word):
        """Predict phonemes for a single word"""
        with torch.no_grad():
            # Encode input
            input_ids = self.encode_word(word)
            
            # Generate phonemes
            output_ids = self.model.generate(input_ids, max_len=50)
            
            # Decode output
            predicted_phonemes = self.decode_phonemes(output_ids[0])
            
            return predicted_phonemes
    
    def calculate_metrics(self, test_data):
        """Calculate evaluation metrics for a dataset"""
        
        total_examples = len(test_data)
        exact_matches = 0
        phoneme_accuracies = []
        word_error_rates = []
        phoneme_error_rates = []
        
        results = []
        
        for word, true_phonemes in tqdm(test_data, desc="Evaluating"):
            # Get prediction
            predicted_phonemes = self.predict_single(word)
            
            # Store result
            result = {
                'word': word,
                'true_phonemes': true_phonemes,
                'predicted_phonemes': predicted_phonemes,
                'exact_match': predicted_phonemes == true_phonemes
            }
            results.append(result)
            
            # Calculate metrics
            if predicted_phonemes == true_phonemes:
                exact_matches += 1
            
            # Phoneme-level accuracy
            true_phoneme_list = true_phonemes.split()
            pred_phoneme_list = predicted_phonemes.split()
            
            # Calculate phoneme accuracy
            if len(true_phoneme_list) > 0:
                correct_phonemes = sum(1 for t, p in zip(true_phoneme_list, pred_phoneme_list) if t == p)
                phoneme_accuracy = correct_phonemes / max(len(true_phoneme_list), len(pred_phoneme_list))
                phoneme_accuracies.append(phoneme_accuracy)
            
            # Error rates
            wer = editdistance.eval(true_phoneme_list, pred_phoneme_list) / max(len(true_phoneme_list), 1)
            word_error_rates.append(wer)
            
            per = editdistance.eval(true_phonemes.replace(' ', ''), predicted_phonemes.replace(' ', '')) / max(len(true_phonemes.replace(' ', '')), 1)
            phoneme_error_rates.append(per)
        
        # Calculate final metrics
        metrics = {
            'total_examples': total_examples,
            'word_accuracy': exact_matches / total_examples,
            'phoneme_accuracy': np.mean(phoneme_accuracies) if phoneme_accuracies else 0,
            'word_error_rate': np.mean(word_error_rates),
            'phoneme_error_rate': np.mean(phoneme_error_rates)
        }
        
        return metrics, results
    
    def evaluate_by_length(self, test_file):
        """Evaluate model with length-based filtering"""
        
        # Load test data
        test_data = []
        with open(test_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    word, true_phonemes = parts
                    test_data.append((word, true_phonemes))
        
        print(f"Loaded {len(test_data)} total test examples")
        
        # Filter short words (length 1-5)
        short_words = [(word, phonemes) for word, phonemes in test_data if 1 <= len(word) <= 5]
        
        print(f"Found {len(short_words)} words with length 1-5 characters")
        print(f"Remaining {len(test_data) - len(short_words)} words with length 6+ characters")
        
        # Evaluate short words (1-5 characters)
        print("\n" + "="*60)
        print("EVALUATING SHORT WORDS (LENGTH 1-5 CHARACTERS)")
        print("="*60)
        
        short_metrics, short_results = self.calculate_metrics(short_words)
        
        print(f"\nShort Words (1-5 chars) Results:")
        print(f"  Total examples: {short_metrics['total_examples']}")
        print(f"  Word Accuracy: {short_metrics['word_accuracy']:.4f} ({short_metrics['word_accuracy']*100:.2f}%)")
        print(f"  Phoneme Accuracy: {short_metrics['phoneme_accuracy']:.4f} ({short_metrics['phoneme_accuracy']*100:.2f}%)")
        print(f"  Word Error Rate: {short_metrics['word_error_rate']:.4f}")
        print(f"  Phoneme Error Rate: {short_metrics['phoneme_error_rate']:.4f}")
        
        # Evaluate all words
        print("\n" + "="*60)
        print("EVALUATING ALL WORDS (COMPLETE TEST SET)")
        print("="*60)
        
        all_metrics, all_results = self.calculate_metrics(test_data)
        
        print(f"\nAll Words Results:")
        print(f"  Total examples: {all_metrics['total_examples']}")
        print(f"  Word Accuracy: {all_metrics['word_accuracy']:.4f} ({all_metrics['word_accuracy']*100:.2f}%)")
        print(f"  Phoneme Accuracy: {all_metrics['phoneme_accuracy']:.4f} ({all_metrics['phoneme_accuracy']*100:.2f}%)")
        print(f"  Word Error Rate: {all_metrics['word_error_rate']:.4f}")
        print(f"  Phoneme Error Rate: {all_metrics['phoneme_error_rate']:.4f}")
        
        # Performance comparison
        print("\n" + "="*60)
        print("PERFORMANCE COMPARISON")
        print("="*60)
        
        word_acc_diff = short_metrics['word_accuracy'] - all_metrics['word_accuracy']
        phoneme_acc_diff = short_metrics['phoneme_accuracy'] - all_metrics['phoneme_accuracy']
        wer_diff = short_metrics['word_error_rate'] - all_metrics['word_error_rate']
        per_diff = short_metrics['phoneme_error_rate'] - all_metrics['phoneme_error_rate']
        
        print(f"Short words vs All words:")
        print(f"  Word Accuracy difference: {word_acc_diff:+.4f} ({word_acc_diff*100:+.2f}%)")
        print(f"  Phoneme Accuracy difference: {phoneme_acc_diff:+.4f} ({phoneme_acc_diff*100:+.2f}%)")
        print(f"  Word Error Rate difference: {wer_diff:+.4f} (negative is better for short words)")
        print(f"  Phoneme Error Rate difference: {per_diff:+.4f} (negative is better for short words)")
        
        if word_acc_diff > 0.1:  # 10% better
            print(f"\n✅ Short words perform SIGNIFICANTLY better than overall average")
        elif word_acc_diff > 0.05:  # 5% better
            print(f"\n🔶 Short words perform moderately better than overall average")
        elif word_acc_diff > 0:
            print(f"\n📈 Short words perform slightly better than overall average")
        else:
            print(f"\n❌ Short words do NOT perform better than overall average")
        
        # Error analysis for short words
        print("\n" + "="*60)
        print("ERROR ANALYSIS FOR SHORT WORDS")
        print("="*60)
        
        self.analyze_short_word_errors(short_results)
        
        # Length distribution analysis
        print("\n" + "="*60)
        print("LENGTH DISTRIBUTION ANALYSIS")
        print("="*60)
        
        self.analyze_length_distribution(test_data)
        
        return {
            'short_words': {
                'metrics': short_metrics,
                'results': short_results[:50]  # First 50 examples
            },
            'all_words': {
                'metrics': all_metrics,
                'results': all_results[:100]  # First 100 examples
            },
            'comparison': {
                'word_accuracy_diff': word_acc_diff,
                'phoneme_accuracy_diff': phoneme_acc_diff,
                'word_error_rate_diff': wer_diff,
                'phoneme_error_rate_diff': per_diff
            }
        }
    
    def analyze_short_word_errors(self, results):
        """Analyze error patterns in short words"""
        
        incorrect = [r for r in results if not r['exact_match']]
        
        print(f"Short word errors: {len(incorrect)} out of {len(results)}")
        
        if len(incorrect) > 0:
            print(f"\nWorst short word predictions:")
            for i, result in enumerate(incorrect[:10]):
                print(f"  {i+1:2d}. '{result['word']}' -> '{result['predicted_phonemes']}' (true: '{result['true_phonemes']}')")
        
        # Group by exact word length
        by_length = defaultdict(lambda: {'correct': 0, 'total': 0})
        for result in results:
            length = len(result['word'])
            by_length[length]['total'] += 1
            if result['exact_match']:
                by_length[length]['correct'] += 1
        
        print(f"\nAccuracy by exact word length (1-5 chars):")
        for length in sorted(by_length.keys()):
            correct = by_length[length]['correct']
            total = by_length[length]['total']
            accuracy = correct / total if total > 0 else 0
            print(f"  Length {length}: {accuracy:.3f} ({correct}/{total})")
    
    def analyze_length_distribution(self, test_data):
        """Analyze the distribution of word lengths in test data"""
        
        length_counts = defaultdict(int)
        for word, _ in test_data:
            length_counts[len(word)] += 1
        
        print(f"Word length distribution in test set:")
        total_words = len(test_data)
        short_words_count = sum(count for length, count in length_counts.items() if 1 <= length <= 5)
        
        print(f"  Short words (1-5 chars): {short_words_count} ({short_words_count/total_words*100:.1f}%)")
        print(f"  Long words (6+ chars): {total_words - short_words_count} ({(total_words - short_words_count)/total_words*100:.1f}%)")
        
        print(f"\nDetailed length breakdown:")
        for length in sorted(length_counts.keys()):
            count = length_counts[length]
            percentage = count / total_words * 100
            print(f"  Length {length:2d}: {count:4d} words ({percentage:5.1f}%)")
    
    def interactive_test(self):
        """Interactive testing mode"""
        print("\nInteractive G2P Testing (type 'quit' to exit)")
        print("Enter words to see their phonetic predictions")
        print("=" * 50)
        
        while True:
            word = input("\nEnter word: ").strip()
            
            if word.lower() == 'quit':
                break
            
            if not word:
                continue
            
            try:
                phonemes = self.predict_single(word)
                word_length = len(word)
                category = "SHORT (1-5 chars)" if 1 <= word_length <= 5 else "LONG (6+ chars)"
                
                print(f"Word: '{word}' (Length: {word_length}, Category: {category})")
                print(f"Predicted phonemes: {phonemes}")
            except Exception as e:
                print(f"Error: {e}")

def main():
    parser = argparse.ArgumentParser(description='Length-Filtered G2P Model Evaluation')
    parser.add_argument('--model_path', type=str, default='models/final/G2P_best_model.pt',
                       help='Path to trained model checkpoint')
    parser.add_argument('--test_file', type=str, default='data/splits/test.txt',
                       help='Path to test data file')
    parser.add_argument('--interactive', action='store_true',
                       help='Run interactive testing mode')
    parser.add_argument('--output_file', type=str, default='length_filtered_results.json',
                       help='Path to save evaluation results')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.model_path):
        print(f"Error: Model file not found at {args.model_path}")
        return
    
    # Check if test file exists
    if not os.path.exists(args.test_file):
        print(f"Error: Test file not found at {args.test_file}")
        return
    
    # Initialize evaluator
    evaluator = LengthFilteredEvaluator(args.model_path)
    
    # Run length-filtered evaluation
    print(f"Running length-filtered evaluation on {args.test_file}")
    results = evaluator.evaluate_by_length(args.test_file)
    
    # Save results
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nDetailed results saved to {args.output_file}")
    
    # Interactive mode
    if args.interactive:
        evaluator.interactive_test()

if __name__ == "__main__":
    main()