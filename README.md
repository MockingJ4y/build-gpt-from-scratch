# Build GPT From Scratch

A character-level, decoder-only Transformer (GPT) built step by step in PyTorch and trained on the
[Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) dataset.

This repo follows Andrej Karpathy's
[Zero To Hero: "Let's build GPT"](https://karpathy.ai/zero-to-hero.html) lecture. It contains the
exploratory notebook and a clean, runnable script of the final model.

## What's inside

| Path | Description |
|---|---|
| `notebooks/gpt_dev.ipynb` | Step-by-step walkthrough: tokenization, batching, bigram baseline, the "mathematical trick" behind self-attention, scaled dot-product attention, LayerNorm, and the full model |
| `gpt.py` | The final model as a script: auto-downloads data, trains, saves a checkpoint, and generates text |
| `requirements.txt` | Python dependencies |

## Concepts covered

- Character-level tokenization (`encode` / `decode`)
- Train/validation split and `get_batch` with context windows (`block_size`)
- Bigram language model baseline
- Causal self-attention: averaging via `tril` matmul → softmax masking → query/key/value
- Why attention is scaled by `1/sqrt(head_size)`
- Multi-head attention, feed-forward layers, residual connections, LayerNorm
- Autoregressive text generation

## Quick start

```bash
git clone https://github.com/MockingJ4y/build-gpt-from-scratch.git
cd build-gpt-from-scratch

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python gpt.py train                       # trains (~5000 steps) and saves gpt_ckpt.pt
python gpt.py generate --tokens 500       # sample from the trained model
```

The dataset is downloaded automatically into `data/` on first run. A GPU is used if available;
the default small config (~0.2M parameters) also trains on CPU.

To follow the walkthrough instead, run `jupyter notebook notebooks/gpt_dev.ipynb`
(or open it in Google Colab).

## Hyperparameters

Defined at the top of `gpt.py`:

| Name | Value |
|---|---|
| `batch_size` | 16 |
| `block_size` | 32 |
| `n_embd` | 64 |
| `n_head` | 4 |
| `n_layer` | 4 |
| `learning_rate` | 1e-3 |
| `max_iters` | 5000 |
| `dropout` | 0.0 |

## Credits

Code and lecture by [Andrej Karpathy](https://karpathy.ai) (MIT licensed). See `LICENSE`.
