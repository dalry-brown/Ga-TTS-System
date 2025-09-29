#!/usr/bin/env python3
"""
Complete Ga FastSpeech2 Training Script
Dataset: 6.93 hours, 2182 samples from Ga Bible corpus
Optimized for GPU training with proper memory management
Adapted for current data structure
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import pandas as pd
import librosa
import soundfile as sf
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from collections import Counter
import math
import argparse


# Model Components
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=3000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * 
                           -(math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.qkv_projection = nn.Linear(d_model, d_model * 3)
        self.output_projection = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x, mask=None):
        batch_size, seq_len, d_model = x.shape
        
        qkv = self.qkv_projection(x).view(batch_size, seq_len, 3, self.num_heads, self.d_k)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention = F.softmax(scores, dim=-1)
        attention = self.dropout(attention)
        context = torch.matmul(attention, v)
        
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        return self.output_projection(context)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        attn_out = self.attention(self.norm1(x), mask)
        x = x + self.dropout(attn_out)
        
        ff_out = self.feed_forward(self.norm2(x))
        x = x + self.dropout(ff_out)
        
        return x


class DurationPredictor(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.conv1 = nn.Conv1d(d_model, d_model // 2, 3, padding=1)
        self.conv2 = nn.Conv1d(d_model // 2, d_model // 4, 3, padding=1)
        self.linear = nn.Linear(d_model // 4, 1)
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        x = x.transpose(1, 2)
        x = F.relu(self.conv1(x))
        x = self.dropout(x)
        x = F.relu(self.conv2(x))
        x = self.dropout(x)
        x = x.transpose(1, 2)
        durations = self.linear(x).squeeze(-1)
        return F.softplus(durations) + 1.0


class LengthRegulator(nn.Module):
    def forward(self, x, durations, mel_max_length=None):
        expanded = []
        
        for batch_idx in range(x.size(0)):
            phoneme_seq = x[batch_idx]
            duration_seq = durations[batch_idx]
            
            expanded_seq = []
            for phoneme_idx, duration in enumerate(duration_seq):
                duration_int = max(1, int(torch.round(duration).item()))
                phoneme_feature = phoneme_seq[phoneme_idx]
                repeated_feature = phoneme_feature.unsqueeze(0).repeat(duration_int, 1)
                expanded_seq.append(repeated_feature)
            
            if expanded_seq:
                batch_expanded = torch.cat(expanded_seq, dim=0)
                expanded.append(batch_expanded)
            else:
                expanded.append(torch.zeros(1, x.size(-1), device=x.device))
        
        if mel_max_length is None:
            mel_max_length = max(seq.size(0) for seq in expanded)
        
        mel_max_length = min(mel_max_length, 1000)
        
        padded_seqs = []
        for seq in expanded:
            if seq.size(0) > mel_max_length:
                seq = seq[:mel_max_length]
            elif seq.size(0) < mel_max_length:
                padding = torch.zeros(mel_max_length - seq.size(0), seq.size(-1), device=seq.device)
                seq = torch.cat([seq, padding], dim=0)
            padded_seqs.append(seq)
        
        return torch.stack(padded_seqs)


class PostNet(nn.Module):
    def __init__(self, n_mel_channels=80):
        super().__init__()
        hidden_dim = 512
        
        self.convolutions = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(n_mel_channels, hidden_dim, 5, padding=2),
                nn.BatchNorm1d(hidden_dim),
                nn.Tanh(),
                nn.Dropout(0.1)
            ),
            nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, 5, padding=2),
                nn.BatchNorm1d(hidden_dim),
                nn.Tanh(),
                nn.Dropout(0.1)
            ),
            nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, 5, padding=2),
                nn.BatchNorm1d(hidden_dim),
                nn.Tanh(),
                nn.Dropout(0.1)
            ),
            nn.Conv1d(hidden_dim, n_mel_channels, 5, padding=2)
        ])
        
    def forward(self, x):
        x = x.transpose(1, 2)
        for conv in self.convolutions:
            x = conv(x)
        return x.transpose(1, 2) * 0.1


class GaFastSpeech2(nn.Module):
    """FastSpeech2 model for Ga TTS - Optimized for 6.93 hour dataset"""
    
    def __init__(self, vocab_size, d_model=256, num_layers=4, num_heads=4, 
                 d_ff=1024, mel_channels=80, dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.mel_channels = mel_channels
        
        # Embeddings
        self.phoneme_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model)
        
        # Phoneme encoder
        self.phoneme_encoder = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # Duration predictor
        self.duration_predictor = DurationPredictor(d_model)
        self.length_regulator = LengthRegulator()
        
        # Mel decoder
        self.mel_decoder = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # Output layers
        self.mel_projection = nn.Linear(d_model, mel_channels)
        self.postnet = PostNet(mel_channels)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() > 1:
                if 'embedding' in name:
                    nn.init.normal_(param, 0, 0.1)
                else:
                    nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
    
    def forward(self, phonemes, durations=None, mel_max_length=None):
        # Phoneme embedding
        x = self.phoneme_embedding(phonemes) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        
        # Phoneme encoding
        for layer in self.phoneme_encoder:
            x = layer(x)
        
        # Duration prediction
        predicted_durations = self.duration_predictor(x)
        
        # Use ground truth or predicted durations
        if self.training and durations is not None:
            expand_durations = durations
        else:
            expand_durations = predicted_durations
        
        # Length regulation
        mel_features = self.length_regulator(x, expand_durations, mel_max_length)
        mel_features = self.pos_encoding(mel_features)
        
        # Mel decoding
        for layer in self.mel_decoder:
            mel_features = layer(mel_features)
        
        # Mel projection
        mel_before_postnet = self.mel_projection(mel_features)
        mel_after_postnet = mel_before_postnet + self.postnet(mel_before_postnet)
        
        return {
            'mel_outputs': mel_after_postnet,
            'mel_outputs_postnet': mel_before_postnet, 
            'predicted_durations': predicted_durations
        }


# Dataset and Data Loading - Adapted for current structure
class GaDataset(Dataset):
    def __init__(self, csv_file, phoneme_to_idx):
        self.phoneme_to_idx = phoneme_to_idx
        
        # Load CSV data - adapted for current structure
        self.data = pd.read_csv(csv_file)
        
        # Filter valid samples - adapted column names
        valid_mask = (
            self.data['phonemes'].notna() & 
            self.data['audio_file'].notna() &
            self.data['text'].notna() &
            self.data['duration_seconds'].notna()
        )
        self.data = self.data[valid_mask].reset_index(drop=True)
        
        print(f"Dataset loaded: {len(self.data)} samples")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # Process phonemes
        phonemes_str = str(row['phonemes']).strip().strip('"')
        phonemes = ['<sos>'] + phonemes_str.split() + ['<eos>']
        
        # Convert to indices
        phoneme_indices = [
            self.phoneme_to_idx.get(p, self.phoneme_to_idx.get('<unk>', 0)) 
            for p in phonemes
        ]
        
        # Load mel-spectrogram from current structure
        mel_spectrogram = self._load_mel_spectrogram(row['mel_file'])
        
        # Calculate durations
        phoneme_count = len(phoneme_indices)
        mel_length = mel_spectrogram.shape[0]
        
        if phoneme_count > 0:
            base_duration = mel_length / phoneme_count
            durations = [max(1.0, base_duration + np.random.normal(0, 0.3)) 
                        for _ in range(phoneme_count)]
            
            # Normalize to actual mel length
            duration_sum = sum(durations)
            if duration_sum > 0:
                durations = [d * mel_length / duration_sum for d in durations]
        else:
            durations = [1.0]
        
        return {
            'phonemes': torch.LongTensor(phoneme_indices),
            'mel_spectrogram': torch.FloatTensor(mel_spectrogram),
            'durations': torch.FloatTensor(durations),
            'text': str(row['text'])
        }
    
    def _load_mel_spectrogram(self, mel_path):
        """Load mel-spectrogram from .npy file"""
        if not os.path.exists(mel_path):
            print(f"Warning: Mel file not found: {mel_path}")
            return np.zeros((100, 80), dtype=np.float32)
        
        try:
            # Load mel-spectrogram from .npy file
            mel_spectrogram = np.load(mel_path)  # Shape: (frames, mel_bins)
            
            # Ensure correct shape (frames, 80)
            if mel_spectrogram.shape[1] != 80:
                mel_spectrogram = mel_spectrogram.T
            
            # Normalize to [0, 1] range
            mel_spectrogram = (mel_spectrogram - mel_spectrogram.min()) / (mel_spectrogram.max() - mel_spectrogram.min() + 1e-8)
            
            return mel_spectrogram.astype(np.float32)
            
        except Exception as e:
            print(f"Error loading mel file {mel_path}: {e}")
            return np.zeros((100, 80), dtype=np.float32)


def collate_fn(batch):
    """Efficient batch collation"""
    batch.sort(key=lambda x: len(x['phonemes']), reverse=True)
    
    phoneme_lengths = [len(item['phonemes']) for item in batch]
    mel_lengths = [item['mel_spectrogram'].size(0) for item in batch]
    
    max_phoneme_len = max(phoneme_lengths)
    max_mel_len = min(max(mel_lengths), 800)
    batch_size = len(batch)
    
    phonemes_padded = torch.zeros(batch_size, max_phoneme_len, dtype=torch.long)
    mels_padded = torch.zeros(batch_size, max_mel_len, 80, dtype=torch.float)
    durations_padded = torch.zeros(batch_size, max_phoneme_len, dtype=torch.float)
    
    for i, item in enumerate(batch):
        phoneme_len = min(len(item['phonemes']), max_phoneme_len)
        mel_len = min(item['mel_spectrogram'].size(0), max_mel_len)
        
        phonemes_padded[i, :phoneme_len] = item['phonemes'][:phoneme_len]
        mels_padded[i, :mel_len] = item['mel_spectrogram'][:mel_len]
        durations_padded[i, :phoneme_len] = item['durations'][:phoneme_len]
    
    return {
        'phonemes': phonemes_padded,
        'mel_spectrogram': mels_padded,
        'durations': durations_padded
    }


# Training Functions
def train_epoch(model, train_loader, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    
    pbar = tqdm(train_loader, desc="Training")
    for batch in pbar:
        try:
            phonemes = batch['phonemes'].to(device)
            mel_targets = batch['mel_spectrogram'].to(device)
            durations = batch['durations'].to(device)
            
            # Forward pass
            outputs = model(phonemes, durations, mel_targets.size(1))
            
            # Calculate losses
            mel_loss = F.mse_loss(outputs['mel_outputs'], mel_targets)
            postnet_loss = F.mse_loss(outputs['mel_outputs_postnet'], mel_targets)
            duration_loss = F.mse_loss(outputs['predicted_durations'], durations)
            
            total_loss_batch = mel_loss + postnet_loss + duration_loss
            
            # Backward pass
            optimizer.zero_grad()
            total_loss_batch.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += total_loss_batch.item()
            
            pbar.set_postfix({
                'loss': f"{total_loss_batch.item():.4f}",
                'mel': f"{mel_loss.item():.4f}",
                'dur': f"{duration_loss.item():.4f}"
            })
            
        except RuntimeError as e:
            if "out of memory" in str(e):
                print("GPU OOM, skipping batch...")
                torch.cuda.empty_cache()
                continue
            else:
                raise e
    
    return total_loss / len(train_loader)


def validate(model, val_loader, device):
    """Validation step"""
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for batch in val_loader:
            try:
                phonemes = batch['phonemes'].to(device)
                mel_targets = batch['mel_spectrogram'].to(device)
                durations = batch['durations'].to(device)
                
                outputs = model(phonemes, durations, mel_targets.size(1))
                
                mel_loss = F.mse_loss(outputs['mel_outputs'], mel_targets)
                postnet_loss = F.mse_loss(outputs['mel_outputs_postnet'], mel_targets)
                duration_loss = F.mse_loss(outputs['predicted_durations'], durations)
                
                total_loss += (mel_loss + postnet_loss + duration_loss).item()
                
            except RuntimeError as e:
                if "out of memory" in str(e):
                    torch.cuda.empty_cache()
                    continue
                else:
                    raise e
    
    return total_loss / len(val_loader)


def main():
    """Main training function"""
    print("=== Ga FastSpeech2 Training ===")
    print("Dataset: 6.93 hours, 2182 samples")
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Load vocabulary from current structure
    vocab_file = "data/splits/phoneme_vocab.json"
    with open(vocab_file, 'r') as f:
        vocab_data = json.load(f)
    phoneme_to_idx = vocab_data['vocab']
    vocab_size = len(phoneme_to_idx)
    
    print(f"Vocabulary: {vocab_size} phonemes")
    
    # Create model
    model = GaFastSpeech2(
        vocab_size=vocab_size,
        d_model=256,
        num_layers=4,
        num_heads=4,
        d_ff=1024,
        mel_channels=80
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    
    # Create datasets using current structure
    train_dataset = GaDataset("data/splits/train.csv", phoneme_to_idx)
    val_dataset = GaDataset("data/splits/val.csv", phoneme_to_idx)
    
    # Create data loaders
    batch_size = 4 if device.type == 'cuda' else 2
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0
    )
    
    print(f"Batches: {len(train_loader)} train, {len(val_loader)} val")
    
    # Training setup
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-6)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.8, patience=5)
    
    # Training loop - Create directory structure
    checkpoint_dir = Path("models/checkpoints")
    final_dir = Path("models/final")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    final_dir.mkdir(parents=True, exist_ok=True)
    
    num_epochs = 100
    best_loss = float('inf')
    patience_counter = 0
    patience = 15
    
    print("\n=== Starting Training ===")
    
    try:
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # Training
            train_loss = train_epoch(model, train_loader, optimizer, device)
            print(f"Train Loss: {train_loss:.4f}")
            
            # Validation every 5 epochs
            if (epoch + 1) % 5 == 0:
                val_loss = validate(model, val_loader, device)
                print(f"Validation Loss: {val_loss:.4f}")
                
                scheduler.step(val_loss)
                
                # Save best model to models/final - overwrites if better
                if val_loss < best_loss:
                    best_loss = val_loss
                    patience_counter = 0
                    
                    checkpoint = {
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'loss': val_loss,
                        'vocab_size': vocab_size,
                        'model_config': {
                            'd_model': 256,
                            'num_layers': 4,
                            'num_heads': 4,
                            'd_ff': 1024,
                            'mel_channels': 80
                        }
                    }
                    
                    torch.save(checkpoint, final_dir / "ga_fastspeech2_best.pt")
                    print(f"New best model saved to models/final (loss: {val_loss:.4f})")
                else:
                    patience_counter += 1
                
                if patience_counter >= patience:
                    print("Early stopping - no improvement for 15 validation cycles")
                    break
            
            # Regular checkpoint - save to models/checkpoints
            if (epoch + 1) % 10 == 0:
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': train_loss,
                    'vocab_size': vocab_size
                }
                torch.save(checkpoint, checkpoint_dir / f"ga_fastspeech2_epoch_{epoch+1}.pt")
                print(f"Checkpoint saved to models/checkpoints: epoch {epoch+1}")
                
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
        
        print(f"\nTraining Complete! Best validation loss: {best_loss:.4f}")
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': train_loss,
            'vocab_size': vocab_size
        }
        torch.save(checkpoint, checkpoint_dir / "ga_fastspeech2_interrupted.pt")
        
    except Exception as e:
        print(f"\nTraining error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()