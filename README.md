# DiffRepairer: A Transformer-based Diffusion Model for scRNA-seq Denoising

## Overview

DiffRepairer is a deep learning framework for repairing and denoising single-cell RNA-seq (scRNA-seq) data. The project leverages a conditional diffusion model with a Transformer backbone to learn the underlying distribution of high-quality gene expression profiles. By training the model to reverse a simulated degradation process, it can effectively restore noisy, sparse, or partially degraded single-cell data to a cleaner state.

The core idea is to train a model that can reverse a diffusion process, starting from pure noise and conditioned on a degraded expression profile, to generate a verisimilar high-quality single-cell expression vector.

## Features

- **Diffusion Model Core**: Utilizes a Denoising Diffusion Probabilistic Model (DDPM) to generate accurate, high-quality gene expression profiles.
- **Conditional Generation**: Conditions the denoising process on the degraded scRNA-seq data to guide the restoration.
- **Flexible Backbones**: Implements a powerful `ConditionalLatentTransformer` as the denoising network, showcasing the effectiveness of attention-based architectures.
- **RNA Degradation Simulation**: Includes scripts to simulate realistic scRNA-seq degradation patterns, such as 3' bias, gene dropout, and technical noise, creating paired datasets for training.
- **Multiple Datasets**: Provides complete data processing, training, and evaluation pipelines for several public scRNA-seq datasets, including:
    - PBMC3k
    - PBMC68k
    - Pancreas
    - Liver
    - Brain
    - CITE-seq
- **Comprehensive Benchmarking**: Compares the model's performance against established denoising and imputation methods like Denoising Autoencoders (DAE), Variational Autoencoders (VAE), MAGIC, and CQN.
- **Biological Validation**: Includes an extensive suite of scripts for downstream biological validation, assessing cell type separation, marker gene recovery, and differential gene expression (DEG) analysis fidelity.

## Project Structure

```
├── common/
│   ├── diffusion.py       # Core DDPM and ConditionalLatentTransformer implementation
│   ├── data.py            # PyTorch Dataset and DataLoader classes
│   └── network.py       # Defines the Transformer and MLP models
├── datasets/
│   ├── PBMC68k/
│   │   ├── data_processing.py
│   │   ├── train.py
│   │   ├── run_full_evaluation.py
│   │   └── biological_evaluation.py
│   ├── ... (other datasets)
│   └── _TEMPLATE/         # Template for adding a new dataset
├── configs/
│   └── config.yaml        # Global configuration for training and model parameters
└── README.md
```

## How It Works

### 1. Data Processing

Raw scRNA-seq data (e.g., from `.mtx` files) is processed into a format suitable for the model. This pipeline is defined in `datasets/<dataset_name>/data_processing.py` and involves:

- **Quality Control** and filtering of cells and genes.
- **Normalization** (e.g., to TPM) and log-transformation.
- **Highly Variable Gene** (HVG) selection.
- **Simulated Degradation**: A paired dataset is created by applying simulated noise, dropout, and other effects to the clean data, resulting in `(degraded, clean)` pairs.
- **Data Splitting**: The data is split into training, validation, and test sets.

### 2. Model Architecture

The core of the project is the conditional denoising model, implemented in `common/diffusion.py`. The primary architecture is the `ConditionalLatentTransformer`, which uses a Transformer encoder to process the concatenated noisy data, timestep embedding, degraded data embedding (as a condition), and optional cell-type embeddings.

### 3. Training

The training process is handled by scripts in `datasets/<dataset_name>/train.py`.

- A `Dataset` class from `common/data.py` loads the processed `(degraded, clean)` pairs.
- The `DDPM` class from `common/diffusion.py` manages the forward (noising) and reverse (denoising) processes.
- In each training step:
    1. A `clean` expression vector is selected.
    2. Noise is added at a random `timestep`.
    3. The `ConditionalLatentTransformer` is tasked to predict the original `clean` vector (`x0` prediction) based on the `noisy` vector, the `timestep`, and the conditioning `degraded` profile.
    4. The Mean Squared Error between the predicted vector and the `clean` vector is used as the loss function.
- Model checkpoints are saved periodically to the `datasets/<dataset_name>/checkpoints/` directory.

### 4. Evaluation and Inference

The `run_full_evaluation.py` and `biological_evaluation.py` scripts in each dataset directory perform a comprehensive evaluation:

1. **Inference**: The script loads a trained model checkpoint and runs the reverse diffusion process on the test set's degraded samples to generate repaired expression profiles.
2. **Benchmarking**: It also runs baseline methods (DAE, VAE, MAGIC, etc.) on the same test data.
3. **Technical Metrics**: It calculates performance metrics like Mean Squared Error (MSE), Pearson Correlation, and Precision-Recall AUC to assess reconstruction accuracy.
4. **Biological Validation**: It performs downstream analyses to measure the biological relevance of the repaired data, including:
    - **Cell Type Separation**: Using metrics like the Silhouette Score.
    - **Marker Gene Recovery**: Assessing the expression of known marker genes.
    - **DEG Fidelity**: Comparing differentially expressed genes found in repaired vs. clean data.

## How to Run

### 1. Setup Environment

First, install the required Python packages.

```bash
pip install -r requirements.txt
```

### 2. Data

Place the raw data for a new dataset into a `datasets/<new_dataset>/raw/` directory. You will need to adapt the `data_processing.py` script from the `_TEMPLATE` directory to properly load and process your specific data format.

### 3. Training a Model

To train a model on a specific dataset, run the corresponding training script. For example, to train the model on the PBMC68k dataset:

```bash
python datasets/PBMC68k/train.py
```

You can adjust hyperparameters for training, model architecture, and degradation simulation in the central `configs/config.yaml` file. Checkpoints will be saved in `datasets/PBMC68k/checkpoints/`.

### 4. Running Evaluation

After training, you can run the full evaluation pipeline, which includes inference, benchmarking, and technical/biological analysis.

```bash
# Run technical evaluation and inference for all models
python datasets/PBMC68k/run_full_evaluation.py

# Run in-depth biological validation and scoring
python datasets/PBMC68k/biological_evaluation.py
```

This will save all predicted expression profiles, metrics, and figures to the `datasets/PBMC68k/reports/` directory.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.


