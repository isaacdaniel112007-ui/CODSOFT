# AI Image Caption Generator (CODSOFT Task 3)

An end-to-end Deep Learning application for **CODSOFT Internship — Task 3** that generates natural-language descriptions for uploaded images by combining **Computer Vision (ResNet50)** and **Natural Language Processing (LSTM)** in a dark-themed **Streamlit** web dashboard.

---

## 1. Project Introduction & Objectives

Image captioning bridges visual perception and human language. Given an input photograph, the system extracts high-level semantic visual features using a pretrained Convolutional Neural Network (CNN) and feeds them into a Recurrent Neural Network (RNN) sequence decoder to predict a fluent English sentence word by word.

### Core Objectives
- Accept user-uploaded images (`JPG`, `JPEG`, `PNG`) with validation and visual diagnostics.
- Extract 2048-dimensional visual feature vectors using **ResNet50** (pretrained on ImageNet, final classification layer removed).
- Train and run an **LSTM-based RNN decoder** on the **Flickr8k** dataset with vocabulary tokenization and `<start>` / `<end>` sequence control.
- Evaluate caption quality quantitatively using **BLEU-1 through BLEU-4** scores.
- Provide a modern, responsive dark-themed web interface for generating, regenerating, copying, downloading, and tracking captions.

---

## 2. Features

- **Image Upload & Validation:** Supports `.jpg`, `.jpeg`, and `.png` up to 15 MB, validates corrupted/invalid files, normalizes EXIF orientation, and computes resolution/sharpness metrics via Pillow & OpenCV.
- **CNN–RNN Captioning Pipeline:** Separates offline Flickr8k training (`python -m training.train`) from live web inference (`streamlit run app.py`).
- **Greedy & Top-K Decoding:** Uses deterministic **Greedy Decoding** by default and optionally supports **Top-K Temperature Sampling** when exploring alternative phrasings via **Regenerate Caption**.
- **Caption Management:** One-click clipboard copy, `.txt` report download, and per-session **Recent Caption History**.
- **Checkpoint Safety:** Clearly reports missing model weights or dataset files and never fabricates hardcoded or random captions.
- **Hardware Flexibility:** Runs on CPU out of the box and automatically accelerates with CUDA GPU when available.

---

## 3. Technologies Used

| Category | Technology |
| :--- | :--- |
| Programming Language | Python |
| Deep Learning | PyTorch (`torch`, `torchvision`) |
| Computer Vision | Pretrained ResNet50 (ImageNet) |
| Sequence Modeling (NLP) | PyTorch Embedding + LSTM Decoder |
| Image Processing | Pillow (`PIL`) and OpenCV (`cv2`) |
| Evaluation | NLTK Corpus BLEU (`BLEU-1` to `BLEU-4`) |
| Data Utilities | NumPy, Pandas, tqdm |
| Web Interface | Streamlit |
| Benchmark Dataset | Flickr8k |

---

## 4. Model Architecture

```text
Input Image
   │
   ▼  (Resize 224×224, RGB, ImageNet Mean/Std Normalization)
Pretrained ResNet50 (fc classification layer removed)
   │
   ▼  (2048-dimensional visual feature vector)
Linear Projection + LayerNorm + ReLU + Dropout
   │
   ▼  (Primes LSTM hidden & cell state at timestep 0)
Embedding Layer + LSTM Decoder
   │
   ▼  (Linear vocabulary projection + Greedy / Top-K decoding)
Word Prediction (<start> → w1 → w2 → ... → <end>)
   │
   ▼
Generated Caption
```

### Key Architectural Details
1. **ResNet50 Encoder (`models/encoder.py`):** Loads `ResNet50_Weights.DEFAULT`, strips the final `fc` layer, freezes backbone parameters, and outputs `(batch_size, 2048)` feature vectors.
2. **LSTM Decoder (`models/decoder.py`):** Projects the 2048-D feature vector to `embed_size` (`256`), primes the `512`-unit LSTM at timestep 0, and predicts vocabulary logits over word embeddings.
3. **Vocabulary & Special Tokens (`training/vocabulary.py`):** Cleans captions, filters rare words below `VOCAB_FREQ_THRESHOLD=5`, and maps `<pad>` (`0`), `<start>` (`1`), `<end>` (`2`), and `<unk>` (`3`).
4. **Feature Caching (`training/dataset.py`):** Extracts all Flickr8k 2048-D ResNet50 vectors once and caches them to `checkpoints/flickr8k_features.pkl` for fast multi-epoch training.

---

## 5. Project Folder Structure

```text
Task-3-Image-Caption-Generator/
│
├── .gitignore
├── .streamlit/
│   └── config.toml
├── app.py                      # Dark-themed Streamlit web dashboard
├── config.py                   # Centralized paths & hyperparameters
├── requirements.txt            # Python dependencies
├── README.md
│
├── models/
│   ├── __init__.py
│   ├── encoder.py              # Pretrained ResNet50 feature extractor (2048-D)
│   ├── decoder.py              # Embedding + LSTM caption decoder
│   └── caption_model.py        # Unified encoder-decoder model & checkpoint I/O
│
├── training/
│   ├── __init__.py
│   ├── vocabulary.py           # Text cleaning, tokenization & Vocabulary class
│   ├── dataset.py              # Flickr8k loader, splits, feature caching & collate
│   ├── train.py                # Model training & validation pipeline
│   └── evaluate.py             # Corpus BLEU-1..4 evaluation script
│
├── utils/
│   ├── __init__.py
│   ├── image_processing.py     # Pillow & OpenCV validation and preprocessing
│   └── caption_generator.py    # Inference service & .txt export formatter
│
├── tests/
│   └── test_pipeline.py        # Unit & integration tests (offline-safe)
│
├── checkpoints/                # Saved model weights & vocab (ignored by Git)
├── sample_images/              # Optional sample photos for quick UI testing
└── outputs/                    # Training history CSV & BLEU JSON reports
```

---

## 6. Installation Instructions (Windows PowerShell)

1. **Navigate to the project directory:**
   ```powershell
   cd Task-3-Image-Caption-Generator
   ```

2. **Create a virtual environment:**
   ```powershell
   python -m venv venv
   ```

3. **Activate the virtual environment:**
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once.)*

4. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

---

## 7. Flickr8k Dataset Download & Setup

Because the Flickr8k dataset is large (~1 GB), it is excluded from Git and must be downloaded locally before training.

1. Download **Flickr8k** from Kaggle (`adityajn105/flickr8k`) or the official UIUC archive.
2. Extract the archive into `data/flickr8k/` so the directory matches one of these supported layouts:

   **Layout A (Kaggle format — recommended):**
   ```text
   data/
   └── flickr8k/
       ├── Images/
       │   ├── 1000268201_693b08cb0e.jpg
       │   └── ...
       └── captions.txt
   ```

   **Layout B (Classic UIUC format):**
   ```text
   data/
   └── flickr8k/
       ├── Flicker8k_Dataset/
       │   └── *.jpg
       └── Flickr8k.token.txt
   ```

---

## 8. Model Training & Evaluation Commands

### Train the Model
Run from the project root directory with the virtual environment activated:
```powershell
python -m training.train
```

Optional flags:
```powershell
python -m training.train --epochs 20 --batch-size 64 --lr 0.0003
```

Training outputs:
- Best checkpoint: `checkpoints/caption_model.pth`
- Vocabulary file: `checkpoints/vocab.pkl`
- Cached ResNet50 features: `checkpoints/flickr8k_features.pkl`
- Epoch metrics log: `outputs/training_history.csv`
- Test split BLEU report: `outputs/evaluation_results.json`

### Evaluate a Saved Checkpoint (BLEU-1 to BLEU-4)
```powershell
python -m training.evaluate
```

---

## 9. Running the Streamlit Application

Once `checkpoints/caption_model.pth` and `checkpoints/vocab.pkl` exist from training, launch the web app:

```powershell
streamlit run app.py
```

The dashboard will open in your default browser at `http://localhost:8501`.

*(You can also launch `streamlit run app.py` prior to training to inspect the UI; the app will clearly indicate that trained weights are missing and show setup instructions without producing fake captions.)*

---

## 10. Running Automated Tests

To verify the architecture, vocabulary, image validation, checkpoint serialization, and BLEU scoring pipeline offline:

```powershell
python -m unittest discover -s tests -v
```

---

## 11. Sample Output Format

After training on Flickr8k and uploading a photo in the Streamlit app, the output card presents:

- **Image Preview & Diagnostics:** Width, height, file size, and OpenCV Laplacian sharpness score.
- **Generated Caption Card:** Natural-language description produced by the trained ResNet50 + LSTM model (for example, `"A brown dog is running across a grassy field."` on an outdoor dog photo once trained).
- **Inference Metadata:** Decoding strategy (`greedy` or `sample`), latency in milliseconds, compute device (`cpu` or `cuda`), and timestamp.
- **Downloadable `.txt` Export:** Clean text summary containing image info, inference metadata, and the predicted caption.

*(Actual caption quality and BLEU scores depend on your local training run on Flickr8k.)*

---

## 12. Future Enhancements

- Add **Bahdanau / Luong Visual Attention** over ResNet50 spatial feature maps (`7×7×2048`) to highlight image regions per generated word.
- Implement **Beam Search Decoding** alongside Greedy and Top-K sampling for higher BLEU scores.
- Support larger datasets such as **Flickr30k** or **MS COCO**.
- Add Vision Transformer (**ViT** / **CLIP**) encoder options and TensorBoard training visualization.
