# Ga Text-to-Speech Pipeline

Complete end-to-end Ga language TTS system that converts text to audio in three stages:

1. **G2P (Grapheme-to-Phoneme)**: Text → Phonemes
2. **FastSpeech2**: Phonemes → Mel-Spectrogram  
3. **Griffin-Lim Vocoder**: Mel-Spectrogram → Audio

## Directory Structure

```
Ga-TTS-Pipeline/
├── tts_pipeline.py           # Main pipeline script
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── output_audio/            # Default output directory
│   ├── intermediates/       # Phonemes and mel files (optional)
│   └── synthesis_summary.json
└── examples/
    └── sample_texts.txt     # Example texts for testing
```

## Installation

```bash
# Navigate to pipeline directory
cd Ga-Text-to-Speech-System/Ga-TTS-Pipeline

# Install dependencies (if not already installed)
pip install torch numpy soundfile
```

## Model Requirements

The pipeline requires trained models from all three systems:

- **G2P Model**: `../Ga-G2P-System/models/final/G2P_best_model.pt`
- **FastSpeech2 Model**: `../Ga-Mel-Spectrogram-System/models/final/ga_fastspeech2_best.pt`
- **Vocoder**: Griffin-Lim (no training required)

## Usage

### Single Text Synthesis

```bash
# Basic usage
python3 tts_pipeline.py --text "Amos kɛɛ akɛ" --output audio.wav

# With custom Griffin-Lim iterations
python tts_pipeline.py --text "Amos kɛɛ akɛ" --output amos.wav --n_iter 48

# Save intermediate outputs (phonemes and mel-spectrograms)
python tts_pipeline.py --text "Amos kɛɛ akɛ" --output amos.wav --save_intermediates
```

### Batch Processing from File

```bash
# Create a text file with one sentence per line
echo "Hello, world!" > texts.txt
echo "Amos kɛɛ akɛ, \"Yehowa miihũu tamɔ.\"" >> texts.txt

# Process all texts
python tts_pipeline.py --input_file texts.txt --output_dir batch_output

# With intermediate outputs
python tts_pipeline.py --input_file texts.txt --output_dir batch_output --save_intermediates
```

### Interactive Mode

```bash
python tts_pipeline.py --interactive
```

In interactive mode:
- Enter text to synthesize
- Type `help` for commands
- Type `quit` to exit
- Audio files saved to `output_audio/`

### Advanced Options

```bash
# Specify custom model paths
python tts_pipeline.py \
  --g2p_model path/to/g2p_model.pt \
  --fastspeech2_model path/to/fastspeech2_model.pt \
  --text "Hello" \
  --output audio.wav

# Use CPU instead of GPU
python tts_pipeline.py --text "Hello" --output audio.wav --device cpu

# Quiet mode (minimal output)
python tts_pipeline.py --text "Hello" --output audio.wav --quiet
```

## Features

### Punctuation Handling
The pipeline preserves punctuation in phoneme generation:
- Commas, periods, quotes, etc. are maintained
- Only actual words are converted to phonemes
- Natural sentence structure is preserved

**Example:**
```
Input:  Hello, world! How are you?
Output: h ɛ l oʊ, w ɔ̀ r l d! h aʊ à r j uː?
```

### Intermediate Outputs
With `--save_intermediates`:
- **Phonemes**: `.txt` files with phoneme sequences
- **Mel-spectrograms**: `.npy` files for debugging/analysis
- Useful for debugging individual pipeline stages

### Batch Summary
Batch processing creates `synthesis_summary.json`:
```json
{
  "total": 10,
  "successful": 10,
  "failed": 0,
  "results": [...]
}
```

## Performance

Typical processing times (on GPU):
- **G2P**: ~0.01-0.05s per sentence
- **FastSpeech2**: ~0.1-0.5s per sentence
- **Griffin-Lim**: ~0.5-2s per sentence (depends on audio length)

**Realtime Factor**: Usually 0.5-2x (faster than realtime to 2x realtime)

## Troubleshooting

### Model Not Found
```
Error: Model file not found: ../Ga-G2P-System/models/final/G2P_best_model.pt
```
**Solution**: Ensure all models are trained and in correct locations, or specify custom paths with `--g2p_model` and `--fastspeech2_model`

### Import Errors
```
Error importing required modules: No module named 'g2p_inference'
```
**Solution**: Ensure all three system directories exist with proper structure

### CUDA Out of Memory
```
RuntimeError: CUDA out of memory
```
**Solution**: Use `--device cpu` or process shorter texts

### Poor Audio Quality
- Increase Griffin-Lim iterations: `--n_iter 60`
- Check intermediate outputs: `--save_intermediates`
- Verify mel-spectrograms are reasonable

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                          TEXT INPUT                             │
│  "Amos kɛɛ akɛ, \"Yehowa miihũu tamɔ.\""                       │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    STAGE 1: G2P MODEL                           │
│  Text → Phonemes                                                │
│  "à m ò s k ɛ̀ ɛ̀ à k ɛ̀, \"j è h ò w à..."                    │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                  STAGE 2: FASTSPEECH2 MODEL                     │
│  Phonemes → Mel-Spectrogram                                     │
│  Shape: (frames × 80)                                           │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                 STAGE 3: GRIFFIN-LIM VOCODER                    │
│  Mel-Spectrogram → Audio Waveform                               │
│  24kHz, 16-bit WAV                                              │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                         AUDIO OUTPUT                            │
│  audio.wav (ready to play)                                      │
└─────────────────────────────────────────────────────────────────┘
```

## Example Output

```bash
$ python tts_pipeline.py --text "Hello, world!" --output hello.wav

======================================================================
INITIALIZING GA TEXT-TO-SPEECH PIPELINE
======================================================================

[1/3] Loading G2P model...
Loaded model from epoch 27 (val_loss: 1.4186)

[2/3] Loading FastSpeech2 model...
Loaded model from epoch 68 (val_loss: 1.0234)

[3/3] Loading Griffin-Lim vocoder...
Griffin-Lim Vocoder initialized

======================================================================
PIPELINE READY
======================================================================

Synthesizing: "Hello, world!"
----------------------------------------------------------------------
[Step 1/3] Converting text to phonemes...
  Phonemes: h ɛ l oʊ, w ɔ̀ r l d!
  Time: 0.023s

[Step 2/3] Generating mel-spectrogram...
  Mel shape: (234, 80)
  Duration: 2.92s
  Time: 0.156s

[Step 3/3] Synthesizing audio...
  Audio duration: 2.92s
  Samples: 70080
  Time: 1.234s

✓ Audio saved to: hello.wav

======================================================================
SYNTHESIS COMPLETE
Total time: 1.413s
Realtime factor: 0.48x
======================================================================
```

## Notes

- The pipeline preserves punctuation and whitespace in phoneme generation
- Longer texts may take more time but maintain quality
- GPU recommended for faster synthesis
- Griffin-Lim quality is decent but neural vocoders (HiFi-GAN) would improve quality further

## Future Improvements

- Neural vocoder integration (HiFi-GAN, WaveGlow)
- Prosody control (speed, pitch)
- Speaker embeddings for voice variation
- Streaming synthesis for long texts
- Web interface