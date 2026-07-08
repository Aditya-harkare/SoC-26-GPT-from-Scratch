# GPT From Scratch - Sherlock Holmes Text Generator

## Overview

This project implements a decoder-only GPT (Generative Pre-trained Transformer) completely from scratch in PyTorch by following Andrej Karpathy's famous lecture:

> "Let's build GPT: from scratch, in code, spelled out."

Instead of Shakespeare's writings, the model is trained on the complete Sherlock Holmes collection and learns to generate text in Arthur Conan Doyle's writing style.

The implementation follows the original architecture while using a different training dataset.

## Features

- Character-level GPT implementation
- Decoder-only Transformer architecture
- Multi-Head Self Attention
- Feed Forward Network
- Residual Connections
- Layer Normalization
- Autoregressive text generation
- Training on Sherlock Holmes corpus
- Automatic checkpoint saving
- Automatic generated text export

## Project Structure

```text
GPT-From-Scratch/
│
├── data/
│   └── input.txt
│
├── checkpoints/
│
├── outputs/
│   └── generated_text.txt

├── src/
│   └── train.py
│
├── requirements.txt
└── README.md
```

## Model Architecture

| Parameter | Value |
|-----------|------:|
| Model Type | Decoder-only GPT |
| Embedding Size | 384 |
| Attention Heads | 6 |
| Transformer Blocks | 6 |
| Context Length | 256 |
| Batch Size | 64 |
| Parameters | ~10.8 Million |
| Learning Rate | 3e-4 |

## Dataset

The model is trained on the complete Sherlock Holmes collection by Arthur Conan Doyle.

The dataset is used as a single text corpus for next-character prediction.

Dataset is there data/input.txt

## Training

Run:

```bash
python src/train.py
```

The script will:

1. Train the GPT model
2. Save the model checkpoint
3. Generate Sherlock Holmes style text
4. Save generated text to `outputs/generated_text.txt`

### Check the generated output in `outputs/generated_text.txt`