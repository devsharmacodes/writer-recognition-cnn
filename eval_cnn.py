
from PIL import Image
import torch

from train_cnn import (
    model,
    val_tfms,
    device
)


def predict(image_path):

    # Load trained checkpoint
    checkpoint = torch.load(
        "best_cnn.pth",
        map_location=device,
        weights_only=True
    )

    # Load model weights
    model.load_state_dict(checkpoint["model"])

    # Set model to evaluation mode
    model.eval()

    # Open image
    img = Image.open(image_path).convert("RGB")

    # Apply transformations
    x = val_tfms(img).unsqueeze(0).to(device)

    # Prediction
    with torch.no_grad():

        outputs = model(x)

        probs = torch.softmax(outputs, dim=1)[0]

    # Get highest probability
    best = probs.argmax().item()

    # Get predicted class and confidence
    predicted_class = checkpoint["classes"][best]

    confidence = probs[best].item()

    return predicted_class, confidence


# Test prediction
if __name__ == "__main__":

    label, confidence = predict("./1.jpeg")

    print(f"Prediction: {label}")

    print(f"Confidence: {confidence:.2%}")
    