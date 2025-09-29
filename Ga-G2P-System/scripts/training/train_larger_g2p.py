import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from tqdm import tqdm
import json
import os
import random

class G2PDataset(Dataset):
    """Dataset for G2P training"""
    
    def __init__(self, data_file, char_vocab=None, phoneme_vocab=None, max_len=50):
        self.data = []
        self.max_len = max_len
        
        # Load data
        with open(data_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    word, phonemes = parts
                    # Filter out very long sequences that might be problematic
                    if len(word) <= 20 and len(phonemes.split()) <= 25:
                        self.data.append((word, phonemes))
        
        print(f"Loaded {len(self.data)} training examples")
        
        # Build vocabularies if not provided
        if char_vocab is None or phoneme_vocab is None:
            self.char_vocab, self.phoneme_vocab = self.build_vocabularies()
        else:
            self.char_vocab = char_vocab
            self.phoneme_vocab = phoneme_vocab
    
    def build_vocabularies(self):
        """Build character and phoneme vocabularies"""
        
        chars = set()
        phonemes = set()
        
        for word, phoneme_seq in self.data:
            chars.update(word.lower())  # Lowercase for consistency
            phonemes.update(phoneme_seq.split())
        
        # Add special tokens
        char_vocab = {
            '<PAD>': 0, '<UNK>': 1, '<SOS>': 2, '<EOS>': 3
        }
        for i, char in enumerate(sorted(chars)):
            char_vocab[char] = i + 4
        
        phoneme_vocab = {
            '<PAD>': 0, '<UNK>': 1, '<SOS>': 2, '<EOS>': 3
        }
        for i, phoneme in enumerate(sorted(phonemes)):
            phoneme_vocab[phoneme] = i + 4
        
        print(f"Character vocab size: {len(char_vocab)}")
        print(f"Phoneme vocab size: {len(phoneme_vocab)}")
        
        return char_vocab, phoneme_vocab
    
    def encode_sequence(self, sequence, vocab, is_phoneme=False, add_special=True):
        """Encode a sequence using vocabulary"""
        
        if is_phoneme:
            tokens = sequence.split()
        else:
            tokens = list(sequence.lower())  # Lowercase for consistency
        
        encoded = []
        if add_special:
            encoded.append(vocab['<SOS>'])
            
        for token in tokens:
            encoded.append(vocab.get(token, vocab['<UNK>']))
            
        if add_special:
            encoded.append(vocab['<EOS>'])
        
        return encoded
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        word, phonemes = self.data[idx]
        
        # Encode sequences
        input_ids = self.encode_sequence(word, self.char_vocab, is_phoneme=False)
        target_ids = self.encode_sequence(phonemes, self.phoneme_vocab, is_phoneme=True)
        
        # Pad sequences
        input_ids = input_ids[:self.max_len]  # Truncate if too long
        target_ids = target_ids[:self.max_len]
        
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'target_ids': torch.tensor(target_ids, dtype=torch.long),
            'word': word,
            'phonemes': phonemes
        }

class LargerG2PModel(nn.Module):
    """Larger G2P Model with increased capacity"""
    
    def __init__(self, char_vocab_size, phoneme_vocab_size, d_model=256, nhead=8, num_layers=4, dropout=0.1):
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
        
        # Larger Transformer architecture
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=d_model * 4,  # Feedforward will be 1024 with d_model=256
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
        """Forward pass - training mode with teacher forcing"""
        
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
    
    def generate(self, src, max_len=50, phoneme_vocab=None):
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

def collate_fn(batch):
    """Improved collate function with proper padding"""
    
    input_ids = [item['input_ids'] for item in batch]
    target_ids = [item['target_ids'] for item in batch]
    
    # Pad to max length in batch
    max_input_len = max(len(seq) for seq in input_ids)
    max_target_len = max(len(seq) for seq in target_ids)
    
    padded_inputs = torch.zeros(len(batch), max_input_len, dtype=torch.long)
    padded_targets = torch.zeros(len(batch), max_target_len, dtype=torch.long)
    
    for i, (inp, tgt) in enumerate(zip(input_ids, target_ids)):
        padded_inputs[i, :len(inp)] = inp
        padded_targets[i, :len(tgt)] = tgt
    
    return {
        'input_ids': padded_inputs,
        'target_ids': padded_targets
    }

def get_device_config():
    """Intelligent device selection and configuration"""
    
    if torch.cuda.is_available():
        device = torch.device('cuda')
        device_name = torch.cuda.get_device_name(0)
        # Adjust batch sizes for larger model - may need smaller batches
        train_batch_size = 12  # Reduced from 16 due to larger model
        val_batch_size = 6     # Reduced from 8 due to larger model
        print(f"Using GPU: {device_name}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print(f"Batch sizes reduced for larger model: Train={train_batch_size}, Val={val_batch_size}")
        return device, train_batch_size, val_batch_size, False
    else:
        device = torch.device('cpu')
        # Even smaller batch sizes for CPU with larger model
        train_batch_size = 2
        val_batch_size = 1
        print("GPU not available - falling back to CPU")
        print("Warning: CPU training will be very slow with larger model!")
        print("Consider using smaller model or fewer epochs for CPU training")
        return device, train_batch_size, val_batch_size, True

def train_larger_g2p():
    """Train larger G2P model"""
    
    print("Starting Larger G2P Model Training...")
    
    # Intelligent device selection
    device, train_batch_size, val_batch_size, is_cpu = get_device_config()
    
    # Load datasets
    print("Loading datasets...")
    train_dataset = G2PDataset('data/splits/train.txt')
    val_dataset = G2PDataset('data/splits/val.txt', 
                           char_vocab=train_dataset.char_vocab,
                           phoneme_vocab=train_dataset.phoneme_vocab)
    
    # Show some examples
    print("\nTraining examples:")
    for i in range(3):
        example = train_dataset[i]
        print(f"   {example['word']} → {example['phonemes']}")
    
    # Create necessary directories for larger model experiment
    os.makedirs('models/g2p', exist_ok=True)
    os.makedirs('models/larger_model/checkpoints', exist_ok=True)
    os.makedirs('models/larger_model/final', exist_ok=True)
    
    # Save vocabularies
    with open('models/g2p/char_vocab.json', 'w', encoding='utf-8') as f:
        json.dump(train_dataset.char_vocab, f, indent=2, ensure_ascii=False)
    with open('models/g2p/phoneme_vocab.json', 'w', encoding='utf-8') as f:
        json.dump(train_dataset.phoneme_vocab, f, indent=2, ensure_ascii=False)
    
    # Create data loaders with device-appropriate batch sizes
    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=val_batch_size, shuffle=False, collate_fn=collate_fn)
    
    print(f"Batch sizes - Train: {train_batch_size}, Val: {val_batch_size}")
    
    # Initialize larger model
    model = LargerG2PModel(
        char_vocab_size=len(train_dataset.char_vocab),
        phoneme_vocab_size=len(train_dataset.phoneme_vocab),
        d_model=256,     # Doubled from 128
        nhead=8,         # Keep same
        num_layers=4,    # Doubled from 2
        dropout=0.1
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    print("Note: This is significantly larger than the baseline model")
    
    # Optimizer - slightly lower learning rate for larger model
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-5)  # Reduced from 5e-4
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    criterion = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)
    
    # Training configuration
    num_epochs = 30  # Keep same as original
    if is_cpu:
        print("Training on CPU - this will take significantly longer with the larger model")
        print("Consider reducing epochs or using GPU if possible")
    
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 7
    
    try:
        for epoch in range(num_epochs):
            # Training
            model.train()
            train_loss = 0
            train_batches = 0
            
            pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
            for batch in pbar:
                input_ids = batch['input_ids'].to(device)
                target_ids = batch['target_ids'].to(device)
                
                # Teacher forcing: use target[:-1] as input, target[1:] as labels
                tgt_input = target_ids[:, :-1]
                tgt_labels = target_ids[:, 1:]
                
                # Forward pass
                logits = model(input_ids, tgt_input)
                
                # Calculate loss
                loss = criterion(
                    logits.reshape(-1, logits.size(-1)),
                    tgt_labels.reshape(-1)
                )
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)  # Gradient clipping
                optimizer.step()
                
                train_loss += loss.item()
                train_batches += 1
                
                # Show GPU memory usage if available
                if torch.cuda.is_available():
                    gpu_memory = torch.cuda.memory_allocated() / 1e9
                    pbar.set_postfix({'loss': f'{loss.item():.4f}', 'GPU_GB': f'{gpu_memory:.1f}'})
                else:
                    pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            avg_train_loss = train_loss / train_batches
            
            # Validation
            model.eval()
            val_loss = 0
            val_batches = 0
            
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch['input_ids'].to(device)
                    target_ids = batch['target_ids'].to(device)
                    
                    tgt_input = target_ids[:, :-1]
                    tgt_labels = target_ids[:, 1:]
                    
                    logits = model(input_ids, tgt_input)
                    loss = criterion(
                        logits.reshape(-1, logits.size(-1)),
                        tgt_labels.reshape(-1)
                    )
                    
                    val_loss += loss.item()
                    val_batches += 1
            
            avg_val_loss = val_loss / val_batches
            scheduler.step(avg_val_loss)
            
            print(f'Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}, Val Loss = {avg_val_loss:.4f}')
            
            # Clear GPU cache if using GPU
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Save checkpoint every 5 epochs
            if (epoch + 1) % 5 == 0:
                checkpoint_path = f'models/larger_model/checkpoints/G2P_epoch_{epoch+1}.pt'
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'train_loss': avg_train_loss,
                    'val_loss': avg_val_loss,
                    'char_vocab': train_dataset.char_vocab,
                    'phoneme_vocab': train_dataset.phoneme_vocab,
                    'device': str(device),
                    'model_config': {
                        'char_vocab_size': len(train_dataset.char_vocab),
                        'phoneme_vocab_size': len(train_dataset.phoneme_vocab),
                        'd_model': 256,
                        'nhead': 8,
                        'num_layers': 4
                    }
                }, checkpoint_path)
                print(f'Saved checkpoint: {checkpoint_path}')
            
            # Save best model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                
                best_model_path = 'models/larger_model/final/G2P_best_model.pt'
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'train_loss': avg_train_loss,
                    'val_loss': avg_val_loss,
                    'char_vocab': train_dataset.char_vocab,
                    'phoneme_vocab': train_dataset.phoneme_vocab,
                    'device': str(device),
                    'model_config': {
                        'char_vocab_size': len(train_dataset.char_vocab),
                        'phoneme_vocab_size': len(train_dataset.phoneme_vocab),
                        'd_model': 256,
                        'nhead': 8,
                        'num_layers': 4
                    }
                }, best_model_path)
                print(f'Saved new best model (val_loss: {avg_val_loss:.4f}) → {best_model_path}')
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                print(f"Early stopping after {patience} epochs without improvement")
                break
    
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        print("You can resume from the latest checkpoint if needed")
    
    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        raise
    
    finally:
        # Clean up GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    print("Training completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    
    if is_cpu:
        print("Training was done on CPU - consider using GPU for faster training next time")

if __name__ == "__main__":
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    
    train_larger_g2p()