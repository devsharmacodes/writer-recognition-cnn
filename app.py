"""
WriterScope AI — Two-Writer Handwriting Recognition Dashboard

Run from your project folder:
    streamlit run app.py

"""

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from PIL import Image
from torch.utils.data import DataLoader

# Reuse the exact model, transforms and datasets from your training script.
# train_cnn.py must be in the same folder as app.py.
from train_cnn import model as base_model, val_tfms, device, train_data, val_data


# ---------------------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_cnn.pth"

st.set_page_config(
    page_title="WriterScope AI | Two-Writer Recognition",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .main-title {font-size:2.25rem; font-weight:800; letter-spacing:-1px;}
      .sub-title {color:#8492a6; font-size:0.96rem;}
      .section-kicker {color:#5b8def; font-size:0.76rem; font-weight:800;
                       letter-spacing:1.5px; text-transform:uppercase;}
      div[data-testid="stMetric"] {
          background:rgba(128,128,128,0.07); border:1px solid rgba(128,128,128,0.16);
          padding:14px; border-radius:12px;
      }
      .small-note {font-size:0.85rem; color:#8492a6;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, None, None

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True,
    )

    base_model.load_state_dict(checkpoint["model"])
    base_model.eval()

    classes = checkpoint.get("classes", train_data.classes)
    history = checkpoint.get("history", None)

    return base_model, classes, history


def image_to_tensor(pil_image):
    """Apply exactly the validation preprocessing used during training."""
    pil_image = pil_image.convert("RGB")
    return val_tfms(pil_image).unsqueeze(0).to(device)


def denormalize(tensor):
    """Undo Normalize(mean=.5, std=.5) for display."""
    return ((tensor.detach().cpu() * 0.5) + 0.5).clamp(0, 1)


def predict_one(net, tensor):
    net.eval()
    with torch.inference_mode():
        logits = net(tensor)
        probabilities = F.softmax(logits, dim=1)[0]
    return probabilities.cpu().numpy(), logits.cpu().numpy()[0]


def get_feature_maps(net, tensor):
    """
    Capture the outputs of the three actual Conv2d layers:
    features[0], features[3], features[6].
    """
    captured = {}
    layer_indices = [0, 3, 6]
    handles = []

    for layer_index in layer_indices:
        layer = net.features[layer_index]

        def save_output(module, inputs, output, key=layer_index):
            captured[key] = output.detach().cpu()

        handles.append(layer.register_forward_hook(save_output))

    net.eval()
    with torch.inference_mode():
        _ = net(tensor)

    for handle in handles:
        handle.remove()

    return captured


# ---------------------------------------------------------------------
# VALIDATION EVALUATION
# ---------------------------------------------------------------------
@st.cache_data(show_spinner="Evaluating the validation dataset...")
def evaluate_validation(_model, _dataset, _model_signature):
    """
    Run inference over the held-out validation dataset.
    The underscore-prefixed objects are intentionally excluded from
    Streamlit's hashing; model_signature invalidates the cached result
    when the checkpoint changes.
    """
    loader = DataLoader(_dataset, batch_size=64, shuffle=False)
    all_true, all_pred, all_probs = [], [], []

    _model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            logits = _model(images)
            probs = F.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            all_true.extend(labels.cpu().numpy().tolist())
            all_pred.extend(preds.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    return (
        np.asarray(all_true, dtype=int),
        np.asarray(all_pred, dtype=int),
        np.asarray(all_probs, dtype=float),
    )


def show_feature_maps(feature_dict):
    """Display a representative selection of channels from each Conv layer."""
    titles = {
        0: "Conv layer 1 · 32 channels",
        3: "Conv layer 2 · 64 channels",
        6: "Conv layer 3 · 128 channels",
    }

    for layer_index in [0, 3, 6]:
        if layer_index not in feature_dict:
            continue

        fmap = feature_dict[layer_index][0]
        count = min(8, fmap.shape[0])

        st.markdown(f"**{titles[layer_index]}**")
        fig, axes = plt.subplots(2, 4, figsize=(11, 4))
        for channel, ax in enumerate(axes.flat):
            if channel < count:
                ax.imshow(fmap[channel].numpy(), cmap="viridis")
                ax.set_title(f"Filter {channel + 1}", fontsize=9)
            ax.axis("off")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


# ---------------------------------------------------------------------
# HEADER + SIDEBAR
# ---------------------------------------------------------------------
net, classes, training_history = load_model()

with st.sidebar:
    st.markdown("## ✍️ WriterScope AI")
    st.caption("Two-writer handwriting recognition")
    st.divider()
    st.markdown("### Project configuration")
    st.write("**Architecture:** Simple_CNN")
    st.write("**Input:** 64 × 64 × 3")
    st.write("**Optimizer:** Adam")
    st.write("**Learning rate:** 0.001")
    st.write("**Loss:** CrossEntropyLoss")
    st.write("**Training epochs:** 10")
    st.write("**Device:**", str(device).upper())
    st.divider()
    st.caption("Research demonstration · PyTorch + Streamlit")

st.markdown('<div class="section-kicker">DEEP LEARNING · COMPUTER VISION</div>', unsafe_allow_html=True)
st.markdown('<div class="main-title">WriterScope AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">An explainable CNN system for distinguishing handwriting from two enrolled writers.</div>',
    unsafe_allow_html=True,
)
st.write("")

if net is None:
    st.error("Trained checkpoint not found. Run `python train_cnn.py` first.")
    st.stop()

if len(classes) != 2:
    st.warning(
        f"This dashboard is designed for two writers, but the checkpoint contains "
        f"{len(classes)} classes: {classes}. Check your data/train and data/val folders."
    )

if len(classes) != 2:
    st.stop()

if train_data.classes != list(classes) or val_data.classes != list(classes):
    st.warning(
        "The class-folder order in the current dataset does not match the checkpoint. "
        "Make sure data/train and data/val contain the same two folder names."
    )

# Stable-enough cache key from checkpoint file metadata.
model_signature = f"{MODEL_PATH.stat().st_mtime_ns}-{MODEL_PATH.stat().st_size}"

# ---------------------------------------------------------------------
# TOP-LEVEL NAVIGATION
# ---------------------------------------------------------------------
tab_live, tab_cnn, tab_evidence, tab_theory = st.tabs(
    ["🔎 Live Identification", "🧠 Inside the CNN", "🧪 Validation Evidence", "📚 CNN Theory"]
)


# =====================================================================
# TAB 1 — LIVE IDENTIFICATION
# =====================================================================
with tab_live:
    st.markdown("### Identify a handwriting sample")
    st.caption(
        "Upload a sample. The same resize, tensor conversion and normalization "
        "used during validation will be applied before inference."
    )

    uploaded_file = st.file_uploader(
        "Choose a handwriting image",
        type=["png", "jpg", "jpeg", "bmp"],
        key="writer_upload",
    )

    if uploaded_file is None:
        st.info("Upload a handwriting image to start the live prediction.")
    else:
        try:
            pil_image = Image.open(uploaded_file).convert("RGB")
            input_tensor = image_to_tensor(pil_image)
            probabilities, logits = predict_one(net, input_tensor)

            predicted_index = int(np.argmax(probabilities))
            predicted_writer = classes[predicted_index]
            confidence = float(probabilities[predicted_index] * 100)

            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Predicted writer", predicted_writer)
            col_b.metric("Model confidence", f"{confidence:.2f}%")
            col_c.metric("Number of writer classes", "2")

            st.divider()
            image_col, result_col = st.columns([1, 1.15])

            with image_col:
                st.markdown("#### Input image")
                st.image(pil_image, caption="Original uploaded handwriting", use_container_width=True)
                st.markdown("#### Model input")
                shown = denormalize(input_tensor.squeeze(0)).permute(1, 2, 0).numpy()
                st.image(shown, caption="64 × 64 RGB · normalized for the CNN", use_container_width=True)

            with result_col:
                st.markdown("#### Writer probability comparison")
                prob_df = pd.DataFrame({
                    "Writer": classes,
                    "Probability (%)": [round(float(p) * 100, 2) for p in probabilities],
                }).sort_values("Probability (%)", ascending=False)
                st.bar_chart(prob_df, x="Writer", y="Probability (%)")
                st.dataframe(prob_df, hide_index=True, use_container_width=True)

                if confidence < 60:
                    st.warning(
                        "The two class probabilities are relatively close. Treat this result "
                        "as uncertain rather than a confident identification."
                    )
                elif confidence < 80:
                    st.info("The model favors this writer, but the prediction is not highly decisive.")
                else:
                    st.success("The model strongly favors this writer among the two trained classes.")

            st.divider()
            st.markdown("#### What happened during this prediction?")
            stages = [
                ("1 · Preprocessing", "Converted to RGB, resized to 64 × 64, converted to a tensor and normalized."),
                ("2 · Feature extraction", "Three convolutional layers learned visual patterns such as edges, curves and stroke combinations."),
                ("3 · Classification", "The feature tensor was flattened and passed through the fully connected layers."),
                ("4 · Probability", "Softmax converted the two output logits into probabilities that sum to 100%."),
            ]
            for heading, description in stages:
                with st.expander(heading, expanded=False):
                    st.write(description)

        except Exception as exc:
            st.error(f"Could not process this image: {exc}")


# =====================================================================
# TAB 2 — INSIDE THE CNN
# =====================================================================
with tab_cnn:
    st.markdown("### See the actual CNN process")
    st.caption(
        "The dimensions below are calculated from your supplied architecture "
        "for a 64 × 64 RGB input."
    )

    architecture = pd.DataFrame([
        ["Input", "RGB image", "3 × 64 × 64"],
        ["Conv 1", "3 → 32 filters, 3×3, padding 1", "32 × 64 × 64"],
        ["ReLU 1", "Non-linear activation", "32 × 64 × 64"],
        ["MaxPool 1", "2×2, stride 2", "32 × 32 × 32"],
        ["Conv 2", "32 → 64 filters, 3×3, padding 1", "64 × 32 × 32"],
        ["ReLU 2", "Non-linear activation", "64 × 32 × 32"],
        ["MaxPool 2", "2×2, stride 2", "64 × 16 × 16"],
        ["Conv 3", "64 → 128 filters, 3×3, padding 1", "128 × 16 × 16"],
        ["ReLU 3", "Non-linear activation", "128 × 16 × 16"],
        ["MaxPool 3", "2×2, stride 2", "128 × 8 × 8"],
        ["Flatten", "128 × 8 × 8", "8,192 features"],
        ["Linear 1", "8,192 → 256", "256"],
        ["ReLU + Dropout", "Dropout p = 0.5 during training", "256"],
        ["Output layer", "256 → 2", "2 logits"],
        ["Softmax", "Probability conversion", "2 probabilities"],
    ], columns=["Stage", "Operation", "Output shape"])

    st.dataframe(architecture, hide_index=True, use_container_width=True)

    st.markdown("#### Feature maps from your uploaded sample")
    if uploaded_file is None:
        st.info("Upload an image in the Live Identification tab first. Then return here to inspect its feature maps.")
    else:
        try:
            fmap_input = image_to_tensor(Image.open(uploaded_file).convert("RGB"))
            captured_maps = get_feature_maps(net, fmap_input)
            st.write(
                "Each small image below is one channel from the output of an actual "
                "convolutional layer in your trained network. These are learned activations, "
                "not hand-drawn illustrations."
            )
            show_feature_maps(captured_maps)
        except Exception as exc:
            st.error(f"Could not extract feature maps: {exc}")

    st.markdown("#### Parameter count")
    parameter_count = sum(p.numel() for p in net.parameters())
    st.metric("Trainable model parameters", f"{parameter_count:,}")
    st.caption(
        "The fully connected layer contains most of the parameters because it maps "
        "the 8,192 flattened features to 256 hidden units."
    )


# =====================================================================
# TAB 3 — VALIDATION EVIDENCE
# =====================================================================
with tab_evidence:
    st.markdown("### Does the model identify held-out handwriting correctly?")
    st.caption(
        "This section evaluates images in data/val, which are separate from the "
        "training images if your dataset was split correctly."
    )

    try:
        y_true, y_pred, y_prob = evaluate_validation(net, val_data, model_signature)

        if len(y_true) == 0:
            st.warning("The validation dataset is empty.")
        else:
            accuracy = float((y_true == y_pred).mean())
            correct_count = int((y_true == y_pred).sum())
            total_count = len(y_true)

            m1, m2, m3 = st.columns(3)
            m1.metric("Validation accuracy", f"{accuracy * 100:.2f}%")
            m2.metric("Correct predictions", f"{correct_count} / {total_count}")
            m3.metric("Validation images", total_count)

            st.divider()
            st.markdown("#### Confusion matrix")
            matrix = np.zeros((2, 2), dtype=int)
            for actual, predicted in zip(y_true, y_pred):
                matrix[int(actual), int(predicted)] += 1

            matrix_df = pd.DataFrame(
                matrix,
                index=[f"Actual: {c}" for c in classes],
                columns=[f"Predicted: {c}" for c in classes],
            )
            st.dataframe(matrix_df, use_container_width=True)

            st.caption(
                "Rows represent the actual writer; columns represent the predicted writer. "
                "Diagonal values are correct predictions; off-diagonal values are mistakes."
            )

            st.markdown("#### Per-writer performance")
            rows = []
            for class_index, class_name in enumerate(classes):
                mask = y_true == class_index
                support = int(mask.sum())
                class_correct = int(((y_pred == class_index) & mask).sum())
                recall = class_correct / support if support else 0.0

                predicted_mask = y_pred == class_index
                predicted_count = int(predicted_mask.sum())
                true_positives = int(((y_true == class_index) & predicted_mask).sum())
                precision = true_positives / predicted_count if predicted_count else 0.0
                f1 = (
                    2 * precision * recall / (precision + recall)
                    if (precision + recall) else 0.0
                )

                rows.append({
                    "Writer": class_name,
                    "Precision": round(precision, 3),
                    "Recall": round(recall, 3),
                    "F1-score": round(f1, 3),
                    "Validation samples": support,
                })

            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

            st.divider()
            st.markdown("#### Real validation examples")
            st.write(
                "These are actual images from data/val. The true label comes from the "
                "ImageFolder directory name; the predicted label comes from your trained CNN."
            )

            examples_per_writer = st.slider(
                "Examples to show per writer",
                min_value=1,
                max_value=6,
                value=3,
            )

            # Build a mapping from dataset position to inference result.
            shown_count = 0
            for class_index, class_name in enumerate(classes):
                st.markdown(f"**{class_name} — held-out examples**")
                indices = [
                    i for i, (_, label) in enumerate(val_data.samples)
                    if label == class_index
                ][:examples_per_writer]

                if not indices:
                    st.warning(f"No validation images found for {class_name}.")
                    continue

                cols = st.columns(min(3, len(indices)))
                for j, dataset_index in enumerate(indices):
                    tensor_image, true_label = val_data[dataset_index]
                    predicted_label = int(y_pred[dataset_index])
                    confidence_of_prediction = float(y_prob[dataset_index][predicted_label] * 100)
                    is_correct = predicted_label == int(true_label)

                    with cols[j % len(cols)]:
                        display = denormalize(tensor_image).permute(1, 2, 0).numpy()
                        st.image(display, use_container_width=True)
                        st.caption(f"Actual: {classes[int(true_label)]}")
                        st.write(f"Predicted: **{classes[predicted_label]}**")
                        st.caption(f"Prediction probability: {confidence_of_prediction:.1f}%")
                        if is_correct:
                            st.success("Correct")
                        else:
                            st.error("Incorrect")
                    shown_count += 1

            st.divider()
            st.markdown("#### Prediction errors")
            error_indices = np.where(y_true != y_pred)[0]
            if len(error_indices) == 0:
                st.success("No incorrect predictions were found in this validation run.")
            else:
                error_rows = []
                for idx in error_indices[:30]:
                    error_rows.append({
                        "Image": Path(val_data.samples[int(idx)][0]).name,
                        "Actual writer": classes[int(y_true[idx])],
                        "Predicted writer": classes[int(y_pred[idx])],
                        "Predicted probability (%)": round(float(y_prob[idx][y_pred[idx]]) * 100, 2),
                    })
                st.dataframe(pd.DataFrame(error_rows), hide_index=True, use_container_width=True)

    except Exception as exc:
        st.error(f"Validation evaluation failed: {exc}")
        st.caption("Check that data/val has the same two class folders as data/train.")


# =====================================================================
# TAB 4 — THEORY
# =====================================================================
with tab_theory:
    st.markdown("### How does a CNN recognize handwriting?")
    st.write(
        "A Convolutional Neural Network (CNN) is a deep-learning model designed to "
        "learn spatial patterns from images. In this project, it learns visual patterns "
        "that help distinguish the handwriting samples of two enrolled writers."
    )

    with st.expander("1. Image preprocessing", expanded=True):
        st.latex(r"X \in \mathbb{R}^{3\times64\times64}")
        st.write(
            "Every image is converted to RGB and resized to 64 × 64 pixels. "
            "ToTensor converts pixel values to the [0, 1] range. Normalize(mean=0.5, "
            "std=0.5) then maps them approximately to [-1, 1]. The same validation "
            "transform is used for uploaded images."
        )
        st.latex(r"x_{normalized}=\frac{x-0.5}{0.5}")

    with st.expander("2. Convolution — learning visual patterns", expanded=True):
        st.write(
            "A convolution filter is a small matrix of learnable weights. It slides "
            "over the input feature map and computes weighted sums. Early filters may "
            "respond to local edges and stroke directions; deeper layers can combine "
            "these into more complex patterns."
        )
        st.latex(
            r"Y(i,j)=\sum_{u=0}^{K-1}\sum_{v=0}^{K-1}"
            r"X(i+u,j+v)\,W(u,v)+b"
        )
        st.write(
            "Your network uses 3 × 3 filters with padding=1. This keeps height and "
            "width unchanged inside each convolution."
        )

    with st.expander("3. ReLU — adding non-linearity"):
        st.latex(r"f(x)=\max(0,x)")
        st.write(
            "ReLU replaces negative activations with zero. This allows the network "
            "to learn non-linear combinations of image features."
        )

    with st.expander("4. Max pooling — reducing spatial size"):
        st.latex(r"Y(i,j)=\max_{(u,v)\in\mathcal{W}}X(i+u,j+v)")
        st.write(
            "Each 2 × 2 max-pooling operation keeps the largest activation in its "
            "window. In your model, the spatial sizes shrink from 64 to 32, then 16, "
            "then 8 pixels."
        )

    with st.expander("5. Flatten and fully connected layers"):
        st.latex(r"128\times8\times8=8192")
        st.write(
            "The final feature maps are flattened into 8,192 values. The first dense "
            "layer maps these to 256 learned combinations, followed by ReLU and "
            "Dropout(p=0.5) during training."
        )

    with st.expander("6. Output logits and Softmax"):
        st.latex(r"P(y=i\mid x)=\frac{e^{z_i}}{\sum_j e^{z_j}}")
        st.write(
            "The final linear layer produces two logits, one per writer. Softmax "
            "converts them into probabilities that sum to 1. The class with the "
            "larger probability is the predicted writer."
        )

    with st.expander("7. Training — how the network learns"):
        st.write(
            "During training, the network predicts a writer for each labeled image. "
            "CrossEntropyLoss measures the difference between its logits and the true "
            "class. Backpropagation calculates gradients, and Adam updates the weights "
            "to reduce the loss."
        )
        st.latex(
            r"\mathcal{L}=-\sum_{i=1}^{C}y_i\log(\hat{p}_i)"
        )
        st.write(
            "Your training script uses Adam with learning rate 0.001 for 10 epochs. "
            "The checkpoint is saved when validation accuracy improves."
        )

    st.divider()
    st.markdown("#### Your network at a glance")
    st.code(
        """Input: 3 × 64 × 64
  ↓
Conv2d(3, 32, kernel=3, padding=1) → ReLU → MaxPool2d(2)
  ↓
Conv2d(32, 64, kernel=3, padding=1) → ReLU → MaxPool2d(2)
  ↓
Conv2d(64, 128, kernel=3, padding=1) → ReLU → MaxPool2d(2)
  ↓
Flatten: 128 × 8 × 8 = 8,192
  ↓
Linear(8,192 → 256) → ReLU → Dropout(0.5)
  ↓
Linear(256 → 2)
  ↓
Softmax → Writer 1 probability / Writer 2 probability""",
        language="text",
    )

    st.info(
        "Interpretation note: Softmax confidence is the model's relative probability "
        "between these two trained classes. It is not a calibrated guarantee of identity "
        "and does not prove that an unknown writer must be one of these two people."
    )

# ---------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------
st.divider()
st.caption(
    "WriterScope AI · PyTorch CNN · Two-class handwriting classification · "
    "Validation evidence is computed from data/val."
)
