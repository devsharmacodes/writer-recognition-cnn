import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters
IMG_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 10
LR = 0.001

# Dataset transformations
train_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])

val_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])

# Load datasets
train_data = datasets.ImageFolder(
    "data/train", transform=train_tfms
)

val_data = datasets.ImageFolder(
    "data/val", transform=val_tfms
)

train_loader = DataLoader(
    train_data, batch_size=BATCH_SIZE, shuffle=True
)

val_loader = DataLoader(
    val_data, batch_size=BATCH_SIZE, shuffle=False
)

print("Classes Found:", train_data.classes)

# CNN architecture
class Simple_CNN(nn.Module):

    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x


# Initialize model
model = Simple_CNN(
    num_classes=len(train_data.classes)
).to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(), lr=LR
)


# Training and validation function
def run_epoch(loader, train=True):

    model.train() if train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(train):

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            if train:

                optimizer.zero_grad()

                loss.backward()

                optimizer.step()

            # Calculate metrics for every batch
            total_loss += loss.item() * images.size(0)

            correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()

            total += labels.size(0)

    return total_loss / total, correct / total


# Main training block
if __name__ == "__main__":

    best_acc = 0.0

    for epoch in range(EPOCHS):

        train_loss, train_acc = run_epoch(
            train_loader, train=True
        )

        val_loss, val_acc = run_epoch(
            val_loader, train=False
        )

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        print(
            f"Training Loss: {train_loss:.3f}, "
            f"Accuracy: {train_acc:.2%}"
        )

        print(
            f"Validation Loss: {val_loss:.3f}, "
            f"Accuracy: {val_acc:.2%}"
        )

        # Save best model
        if val_acc > best_acc:

            best_acc = val_acc

            torch.save(
                {
                    "model": model.state_dict(),
                    "classes": train_data.classes
                },
                "best_cnn.pth"
            )

            print("Best model saved!")

    print(f"\nBest Validation Accuracy: {best_acc:.2%}")
