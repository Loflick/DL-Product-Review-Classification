# Deep Learning Approaches to Product Review Classification

Predicting overall Amazon product ratings (1.0–5.0 stars) from aggregated product reviews using four deep learning architectures: **MLP**, **1D CNN**, **Bi-LSTM**, and **Transformer**.

- **Dataset:** [McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) (all 34 product categories)
- **Embeddings (773-d per review):** [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) (768-d semantic vector) + [nlptown/bert-base-multilingual-uncased-sentiment](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment) (5-star sentiment probabilities)

## Installation & Dependencies

Python 3.10+ and a CUDA- or ROCm-enabled GPU are recommended for embedding extraction and training.

1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # venv\Scripts\activate         # Windows
   ```

2. Install PyTorch ([pytorch.org](https://pytorch.org/get-started/locally/)), then install the remaining dependencies:
   ```bash
   pip install numpy pandas scipy scikit-learn h5py requests tqdm \
       keras tensorflow transformers sentence-transformers torch
   ```

3. For CNN (`trainCNN.py`), Keras 3 is configured to use the PyTorch backend (`KERAS_BACKEND=torch`):
   ```bash
   export KERAS_BACKEND=torch
   ```

---

## Data Preparation

Run every command from the **repository root**.

### 1. Download and Split the Dataset
```bash
python preprocessing/downloadData.py
```
`downloadData.py` streams item metadata across all 34 Amazon Reviews 2023 categories, filters for items with at least 5 ratings (`min_ratings=5`), performs a stratified 80/10/10 train/validation/test split (`random_state=25269876`), and downloads up to `10` reviews per item (minimum `1` review, at least `3` words per review).

### 2. Generate Review Embeddings
```bash
python preprocessing/updatedEmbed.py
```
`updatedEmbed.py` encodes up to `10` reviews per product (concatenating review title and body) using `BAAI/bge-base-en-v1.5` (768-d, L2-normalized) and `nlptown/bert-base-multilingual-uncased-sentiment` (5-d softmax probabilities).

### Generated Files

| Split | Items | Reviews | Embeddings (`float16`) | Metadata |
| :--- | :--- | :--- | :--- | :--- |
| Train | `trainItems.jsonl` | `trainReviews.jsonl` | `train_embeds.npy` | `train_meta.npz` |
| Validation | `validationItems.jsonl` | `validationReviews.jsonl` | `validation_embeds.npy` | `validation_meta.npz` |
| Test | `testItems.json` | `testReviews.jsonl` | `test_embeds.npy` | `test_meta.npz` |

- `trainItems.jsonl` / `validationItems.jsonl` / `testItems.json`: One JSON object per item (`title`, `category`, `rating`, `rating_number`, `parent_asin`).
- `*Reviews.jsonl`: One JSON object per review (`title`, `text`, `category`, `parent_asin`).
- `*_embeds.npy`: `float16` array of shape `(n_items, 10, 773)`, zero-padded for items with fewer than 10 reviews.
- `*_meta.npz`: Contains `asins`, `counts` (valid reviews per item), `targets` (average product rating in `1.0–5.0`), `embed_dim` (`773`), and `max_reviews` (`10`), aligned row-for-row with `*_embeds.npy`.

---

## Training & Evaluation

After running Steps 1 and 2, run any model from the **repository root**:

| Model | Description | Command |
| :--- | :--- | :--- |
| **MLP** | Trains `MLP` with masked self-attention and evaluates MAE, Off-by-1, Macro-F1, and QWK. | `python models/MLP/runMLP.py` |
| **CNN** | Trains 3 seeds (`0, 1, 2`) of `CNN.py` via Keras 3 (`KERAS_BACKEND=torch`) with memory-mapped `.npy` loading, `sqrt`-inverse class weights, and `QWKCallback`. | `python models/CNN/trainCNN.py` |
| **LSTM** | Runs random hyperparameter search (`--trials`, default `12`) and multi-seed ensemble + cutoff calibration (`--seeds`, default `3`), saving `search_results.json` and `lstm_bge_sent.pth`. | `python models/LSTM/runLSTM.py --trials 20 --seeds 3` |
| **Transformer** | Trains `ProductReviewTransformer` with memory-mapped `.npy` loading, top-3 checkpoint averaging, and cutoff optimization (edit `param_grid` in `transformer.py` for sweeps/ensembles). | `python models/transformer/transformer.py` |

All models report **MAE**, **Off-by-1 Accuracy**, **Macro-F1**, and **Quadratic Weighted Kappa (QWK)** on the held-out test split.
```
