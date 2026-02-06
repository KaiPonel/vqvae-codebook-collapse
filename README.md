# VQ-VAE Codebook Collapse Experiments

This repository contains the code for experiments investigating codebook collapse in Vector Quantized Variational Autoencoders (VQ-VAE), focusing on the effects of different update mechanisms and dead code restart strategies.

## Overview

We compare four VQ-VAE configurations:
1. **Gradient Baseline** - Standard gradient-based codebook updates
2. **Gradient + Restart** - Gradient updates with dead code restart mechanism
3. **EMA Baseline** - Exponential Moving Average codebook updates
4. **EMA + Restart** - EMA updates with dead code restart mechanism

Experiments are conducted on **MNIST** and **FashionMNIST** datasets.

## Project Structure

```
├── src/
│   ├── train.py              # Training loop and logic
│   ├── model.py              # VQ-VAE architecture
│   ├── vq_layers.py          # Vector quantization layers (Gradient & EMA)
│   ├── run_experiments.py    # Experiment runner (all configs × seeds)
│   ├── evaluate.py           # Generate plots and tables from results
│   ├── evaluate_samples.py   # Generate qualitative reconstructions
│   ├── checkpoints/          # Saved model checkpoints
│   ├── results/              # Experiment results (JSON)
│   └── plots/export/         # Generated figures and tables
├── data/                     # Downloaded datasets (auto-created)
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run All Experiments
```bash
cd src
python run_experiments.py
```

This will train all 4 configurations across 20 seeds (42-61) for both datasets.

### Generate Plots and Tables
```bash
cd src
python evaluate.py
```

Outputs are saved to `src/plots/export/`.

### Generate Qualitative Reconstructions
```bash
cd src
python evaluate_samples.py
```

## Configuration

Key hyperparameters (in `run_experiments.py`):
- **Training steps**: 20,000
- **Codebook size**: 512 embeddings
- **Embedding dimension**: 64
- **Batch size**: 128
- **EMA decay**: 0.99
- **Restart threshold**: 1.0 (for restart variants)

## Results

The experiments demonstrate that:
- **Gradient baseline** suffers from severe codebook collapse (~25% utilization)
- **EMA** improves utilization but with high variance
- **Restart mechanisms** achieve near-100% codebook utilization for both methods

## License

MIT License
