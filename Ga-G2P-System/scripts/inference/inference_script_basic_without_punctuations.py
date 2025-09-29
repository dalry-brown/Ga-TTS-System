import torch
import torch.nn as nn
import json
import os
import argparse
from typing import List, Union, Dict, Optional
import warnings

class G2PModel(nn.Module):
    """G2P Model for inference"""
    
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

class G2PPredictor:
    """Production-ready G2P inference system"""
    
    def __init__(self, model_path: str, device: Optional[str] = None, verbose: bool = True):
        """
        Initialize G2P predictor
        
        Args:
            model_path: Path to trained model checkpoint
            device: Device to run inference on ('cuda', 'cpu', or None for auto)
            verbose: Whether to print loading information
        """
        
        # Device selection
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        if verbose:
            print(f"Initializing G2P predictor on {self.device}")
            if torch.cuda.is_available() and self.device.type == 'cuda':
                print(f"GPU: {torch.cuda.get_device_name(0)}")
        
        # Suppress warnings for cleaner inference
        warnings.filterwarnings("ignore", category=UserWarning)
        
        # Load model
        self._load_model(model_path, verbose)
        
        if verbose:
            print("G2P predictor ready for inference")
    
    def _load_model(self, model_path: str, verbose: bool):
        """Load model and vocabularies"""
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        # Load vocabularies
        self.char_vocab = checkpoint['char_vocab']
        self.phoneme_vocab = checkpoint['phoneme_vocab']
        
        # Create reverse vocabularies for decoding
        self.idx_to_char = {v: k for k, v in self.char_vocab.items()}
        self.idx_to_phoneme = {v: k for k, v in self.phoneme_vocab.items()}
        
        # Initialize model
        model_config = checkpoint['model_config']
        self.model = G2PModel(**model_config).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Store model info
        self.model_info = {
            'epoch': checkpoint['epoch'],
            'val_loss': checkpoint['val_loss'],
            'config': model_config
        }
        
        if verbose:
            print(f"Loaded model from epoch {self.model_info['epoch']} (val_loss: {self.model_info['val_loss']:.4f})")
    
    def encode_word(self, word: str) -> torch.Tensor:
        """Encode a word to character indices"""
        word = word.strip().lower()
        
        if not word:
            raise ValueError("Empty word provided")
        
        tokens = list(word)
        encoded = [self.char_vocab['<SOS>']]
        
        for char in tokens:
            encoded.append(self.char_vocab.get(char, self.char_vocab['<UNK>']))
        
        encoded.append(self.char_vocab['<EOS>'])
        return torch.tensor([encoded], dtype=torch.long, device=self.device)
    
    def decode_phonemes(self, phoneme_indices: torch.Tensor) -> str:
        """Decode phoneme indices to phoneme string"""
        phonemes = []
        
        for idx in phoneme_indices:
            idx_val = idx.item()
            
            if idx_val == self.phoneme_vocab['<SOS>']:
                continue
            elif idx_val == self.phoneme_vocab['<EOS>']:
                break
            elif idx_val == self.phoneme_vocab['<PAD>']:
                continue
            else:
                phoneme = self.idx_to_phoneme.get(idx_val, '<UNK>')
                if phoneme != '<UNK>':  # Skip unknown tokens
                    phonemes.append(phoneme)
        
        return ' '.join(phonemes)
    
    def predict(self, word: str, max_len: int = 50) -> str:
        """
        Predict phonemes for a single word
        
        Args:
            word: Input word to convert to phonemes
            max_len: Maximum length of generated phoneme sequence
            
        Returns:
            Predicted phoneme sequence as space-separated string
        """
        
        if not isinstance(word, str):
            raise TypeError(f"Word must be string, got {type(word)}")
        
        word = word.strip()
        if not word:
            raise ValueError("Empty word provided")
        
        with torch.no_grad():
            # Encode input
            try:
                input_ids = self.encode_word(word)
            except Exception as e:
                raise ValueError(f"Failed to encode word '{word}': {e}")
            
            # Generate phonemes
            output_ids = self.model.generate(input_ids, max_len=max_len)
            
            # Decode output
            predicted_phonemes = self.decode_phonemes(output_ids[0])
            
            return predicted_phonemes
    
    def predict_batch(self, words: List[str], max_len: int = 50) -> List[Dict[str, str]]:
        """
        Predict phonemes for multiple words
        
        Args:
            words: List of words to convert
            max_len: Maximum length of generated phoneme sequences
            
        Returns:
            List of dictionaries with 'word' and 'phonemes' keys
        """
        
        results = []
        
        for word in words:
            try:
                phonemes = self.predict(word, max_len)
                results.append({
                    'word': word,
                    'phonemes': phonemes,
                    'status': 'success'
                })
            except Exception as e:
                results.append({
                    'word': word,
                    'phonemes': '',
                    'status': 'error',
                    'error': str(e)
                })
        
        return results
    
    def predict_from_file(self, input_file: str, output_file: str, max_len: int = 50):
        """
        Predict phonemes for words from a file
        
        Args:
            input_file: Path to file with one word per line
            output_file: Path to save results (word\tphonemes format)
            max_len: Maximum length of generated phoneme sequences
        """
        
        if not os.path.exists(input_file):
            raise FileNotFoundError(f"Input file not found: {input_file}")
        
        # Read words
        with open(input_file, 'r', encoding='utf-8') as f:
            words = [line.strip() for line in f if line.strip()]
        
        print(f"Processing {len(words)} words...")
        
        # Predict phonemes
        results = self.predict_batch(words, max_len)
        
        # Save results
        successful = 0
        with open(output_file, 'w', encoding='utf-8') as f:
            for result in results:
                if result['status'] == 'success':
                    f.write(f"{result['word']}\t{result['phonemes']}\n")
                    successful += 1
                else:
                    print(f"Error processing '{result['word']}': {result['error']}")
        
        print(f"Successfully processed {successful}/{len(words)} words")
        print(f"Results saved to {output_file}")
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model"""
        return {
            'model_info': self.model_info,
            'vocabularies': {
                'char_vocab_size': len(self.char_vocab),
                'phoneme_vocab_size': len(self.phoneme_vocab)
            },
            'device': str(self.device)
        }

def main():
    parser = argparse.ArgumentParser(description='G2P Inference Script')
    parser.add_argument('--model_path', type=str, default='models/final/G2P_best_model.pt',
                       help='Path to trained model checkpoint')
    parser.add_argument('--input_file', type=str,
                       help='Path to input file (one word per line)')
    parser.add_argument('--output_file', type=str,
                       help='Path to output file (word\\tphonemes format)')
    parser.add_argument('--word', type=str,
                       help='Single word to predict phonemes for')
    parser.add_argument('--words', type=str, nargs='+',
                       help='Multiple words to predict phonemes for')
    parser.add_argument('--device', type=str, choices=['cuda', 'cpu'],
                       help='Device to run inference on')
    parser.add_argument('--max_len', type=int, default=50,
                       help='Maximum length of generated phoneme sequence')
    parser.add_argument('--interactive', action='store_true',
                       help='Run in interactive mode')
    parser.add_argument('--info', action='store_true',
                       help='Show model information and exit')
    
    args = parser.parse_args()
    
    # Initialize predictor
    try:
        predictor = G2PPredictor(args.model_path, device=args.device)
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Show model info and exit
    if args.info:
        info = predictor.get_model_info()
        print("\nModel Information:")
        print(f"  Epoch: {info['model_info']['epoch']}")
        print(f"  Validation Loss: {info['model_info']['val_loss']:.4f}")
        print(f"  Character Vocabulary Size: {info['vocabularies']['char_vocab_size']}")
        print(f"  Phoneme Vocabulary Size: {info['vocabularies']['phoneme_vocab_size']}")
        print(f"  Device: {info['device']}")
        print(f"  Model Config: {info['model_info']['config']}")
        return
    
    # File-based prediction
    if args.input_file and args.output_file:
        try:
            predictor.predict_from_file(args.input_file, args.output_file, args.max_len)
        except Exception as e:
            print(f"Error processing file: {e}")
        return
    
    # Single word prediction
    if args.word:
        try:
            phonemes = predictor.predict(args.word, args.max_len)
            print(f"Word: {args.word}")
            print(f"Phonemes: {phonemes}")
        except Exception as e:
            print(f"Error predicting phonemes for '{args.word}': {e}")
        return
    
    # Multiple words prediction
    if args.words:
        results = predictor.predict_batch(args.words, args.max_len)
        for result in results:
            if result['status'] == 'success':
                print(f"{result['word']} → {result['phonemes']}")
            else:
                print(f"{result['word']} → ERROR: {result['error']}")
        return
    
    # Interactive mode
    if args.interactive:
        print("\nInteractive G2P Prediction")
        print("Enter words to get phoneme predictions (type 'quit' to exit)")
        print("Commands: 'info' - show model info, 'help' - show help")
        print("=" * 60)
        
        while True:
            try:
                word = input("\nEnter word: ").strip()
                
                if word.lower() == 'quit':
                    break
                elif word.lower() == 'info':
                    info = predictor.get_model_info()
                    print(f"Model from epoch {info['model_info']['epoch']} (val_loss: {info['model_info']['val_loss']:.4f})")
                    continue
                elif word.lower() == 'help':
                    print("Commands:")
                    print("  <word>  - Predict phonemes for word")
                    print("  info    - Show model information")
                    print("  help    - Show this help")
                    print("  quit    - Exit")
                    continue
                elif not word:
                    continue
                
                phonemes = predictor.predict(word, args.max_len)
                print(f"Phonemes: {phonemes}")
                
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except Exception as e:
                print(f"Error: {e}")
        
        return
    
    # No arguments provided - show help
    parser.print_help()

if __name__ == "__main__":
    main()