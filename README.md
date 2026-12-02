# ✍️ Writer Recognition CNN

A deep-learning-based handwriting writer identification system that distinguishes between **two writers** using a Convolutional Neural Network (CNN). The project uses **PyTorch** for model training and inference, and **Streamlit** for an interactive dashboard that explains predictions and visualizes the CNN's feature maps.

> **Project scope:** This model classifies an input handwriting image as one of the two writers represented in its training dataset. It is an educational machine-learning demonstration, not a forensic identity-verification system.

---

## ✨ Features

- **Handwriting classification:** Predicts which of the two trained writers most likely produced an uploaded image.
- **Prediction probabilities:** Displays the model's Softmax probabilities for both writer classes.
- **CNN architecture walkthrough:** Explains the model's convolution, activation, pooling, flattening, and classification stages.
- **Feature-map visualization:** Displays activations captured from the model's three convolutional layers.
- **Validation evaluation:** Computes validation accuracy, a confusion matrix, and per-writer precision, recall, and F1-score.
- **Real validation examples:** Shows held-out images alongside their actual labels and CNN predictions.
- **Interactive dashboard:** Presents the model's workflow and theory through a Streamlit application.

## 🧠 Model Architecture

The project uses a custom CNN named `Simple_CNN`.

| Stage | Layer / Operation | Output shape |
|---|---|---|
| Input | RGB image | `3 × 64 × 64` |
| Block 1 | Conv2d (3 → 32, 3×3, padding=1) + ReLU | `32 × 64 × 64` |
|  | MaxPool2d (2×2) | `32 × 32 × 32` |
| Block 2 | Conv2d (32 → 64, 3×3, padding=1) + ReLU | `64 × 32 × 32` |
|  | MaxPool2d (2×2) | `64 × 16 × 16` |
| Block 3 | Conv2d (64 → 128, 3×3, padding=1) + ReLU | `128 × 16 × 16` |
|  | MaxPool2d (2×2) | `128 × 8 × 8` |
| Feature vector | Flatten | `8,192` |
| Classifier | Linear (8,192 → 256) + ReLU | `256` |
| Regularization | Dropout (0.5) | `256` |
| Output | Linear (256 → 2) | `2 logits` |
| Prediction | Softmax | `2 probabilities` |

### How the CNN works

1. **Preprocessing:** Each image is converted to RGB, resized to `64 × 64`, converted to a tensor, and normalized.
2. **Convolution:** Learnable 3×3 filters scan the image and generate feature maps. Early layers can respond to local edges and strokes; deeper layers combine visual patterns.
3. **ReLU:** Applies `f(x) = max(0, x)` to introduce non-linearity.
4. **Max pooling:** Reduces the spatial dimensions while retaining strong activations.
5. **Flattening:** Converts the final `128 × 8 × 8` feature maps into a vector of 8,192 values.
6. **Fully connected layers:** Combine the extracted features to produce two output logits.
7. **Softmax:** Converts the logits into two probabilities. The class with the larger probability is selected as the prediction.

## 🛠️ Technologies

- Python
- PyTorch
- Torchvision
- Streamlit
- NumPy
- Pandas
- Pillow
- Matplotlib

## 📁 Project Structure

```text
writer-recognition-cnn/
│
├── app.py                  # Streamlit dashboard
├── train_cnn.py            # Dataset loading, CNN definition and training
├── best_cnn.pth            # Saved model checkpoint (generated after training)
├── requirements.txt        # Python dependencies
│
└── data/
    ├── train/
    │   ├── Writer1/
    │   │   └── *.png
    │   └── Writer2/
    │       └── *.png
    │
    └── val/
        ├── Writer1/
        │   └── *.png
        └── Writer2/
            └── *.png
```

**Dataset format:** The code uses `torchvision.datasets.ImageFolder`. Each writer must have a separate folder. The folder names become the class labels.

The training and validation folders must contain the same two writer folder names. Keep validation images separate from training images.

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/writer-recognition-cnn.git
cd writer-recognition-cnn
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate it:

**Windows**

```bash
.venv\Scripts\activate
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

If you do not have a `requirements.txt` yet, you can install the main packages with:

```bash
pip install torch torchvision streamlit numpy pandas pillow matplotlib
```

> For GPU acceleration, install the PyTorch build compatible with your CUDA version using the official [PyTorch installation guide](https://pytorch.org/get-started/locally/).

## 🚀 Training the CNN

1. Arrange your images in the `data/train` and `data/val` folders as shown above.
2. Check the dataset paths in `train_cnn.py`.
3. Run:

```bash
python train_cnn.py
```

The training script uses the following configuration:

| Hyperparameter | Value |
|---|---:|
| Input image size | `64 × 64` |
| Batch size | `32` |
| Epochs | `10` |
| Learning rate | `0.001` |
| Optimizer | Adam |
| Loss function | CrossEntropyLoss |
| Dropout | `0.5` |

The script prints training and validation loss and accuracy after each epoch. It saves `best_cnn.pth` whenever validation accuracy improves.

## 🖥️ Run the Dashboard

After the trained checkpoint has been created, run:

```bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal, usually:

```text
http://localhost:8501
```

Open that URL in your browser.

### Dashboard sections

| Section | What it demonstrates |
|---|---|
| Live Identification | Upload an image and compare the two writer probabilities |
| Inside the CNN | Inspect architecture, output dimensions, parameter count, and feature maps |
| Validation Evidence | Evaluate held-out samples, confusion matrix, and per-writer metrics |
| CNN Theory | Learn the mathematics and purpose of each CNN stage |

## 📊 Evaluation

The dashboard evaluates the checkpoint on the images in `data/val` and reports:

- **Accuracy:** Fraction of validation samples classified correctly.
- **Precision:** Of the samples predicted as a writer, the fraction that actually belongs to that writer.
- **Recall:** Of the actual samples belonging to a writer, the fraction correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **Confusion matrix:** Counts correct and incorrect predictions for each actual/predicted writer combination.

No performance figures are stated here because results depend on the dataset and trained checkpoint. Run the model on your held-out validation set to obtain your actual results.

## 🔬 Important Notes and Limitations

- The model recognizes only the **two writer classes** it was trained on. It does not have an unknown-writer or rejection class.
- Softmax probabilities are relative to these two classes; they are not necessarily calibrated confidence values.
- An unfamiliar writer may still receive a high probability for one of the two known classes.
- Validation results are meaningful only when validation images are independent of training images and the split avoids data leakage.
- Handwriting appearance can vary with pen, paper, writing speed, text content, image quality, and scanning conditions.
- A correct prediction on a small validation set does not prove reliable real-world or forensic identification.

## 🔮 Possible Future Improvements

- Add Grad-CAM to highlight image regions influencing a prediction.
- Save epoch-by-epoch training history and plot loss/accuracy curves.
- Add data augmentation to improve robustness.
- Evaluate on a larger, independently collected test set.
- Add an unknown-writer rejection mechanism.
- Compare the CNN with transfer-learning and Siamese-network approaches.

## 👨‍💻 Author

**Your Name**

- GitHub: [YOUR_GITHUB_PROFILE](https://github.com/YOUR_USERNAME)

## 📄 License

Choose a license before publishing or reusing this project. For example, you may add an MIT License by creating a `LICENSE` file and including the appropriate copyright notice.
