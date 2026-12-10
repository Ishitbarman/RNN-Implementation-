# 🔁 RNN Implementation — Sentiment Classification from Scratch

A minimal **Simple RNN** built with the Keras functional API that classifies short sentences as **positive or negative**, plus tooling to look *inside* the network and inspect its hidden state word by word.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ishitbarman/RNN-Implementation-/blob/main/rnn.ipynb)

## Overview

The goal of this notebook is understanding, not scale: a small hand-written dataset of positive sentences ("I love this product", "The food tasted delicious") and negative ones ("I hate this product", "This movie bored me") keeps everything easy to follow.

**Steps**
1. Tokenise sentences with the Keras `Tokenizer` and pad them to equal length
2. Build the model: `Input → Embedding(16-dim, masking) → SimpleRNN(8 units) → Dense(1, sigmoid)` (~32K parameters)
3. Train with Adam and binary cross-entropy for 25 epochs
4. **Inspect the internals**
   - an intermediate model that exposes the embedding and RNN outputs
   - a copy of the RNN with `return_sequences=True` (using the trained weights) to see how the hidden state evolves after each word

## Key Concepts Shown

- Word embeddings and padding masks
- How a recurrent layer carries information across time steps
- Reusing trained layers to build "inspection" models

## Tech Stack

Python · TensorFlow / Keras · NumPy

## Project Structure

```
└── rnn.ipynb   # Dataset, model, training and hidden-state inspection
```

## Run It

**Easiest:** click the *Open in Colab* badge above.

**Locally:**
```bash
pip install tensorflow numpy jupyter
jupyter notebook rnn.ipynb
```
