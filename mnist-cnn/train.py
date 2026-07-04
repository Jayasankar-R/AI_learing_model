import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader

from model import CNN

# -------------------------------------------------------
# Load Training Dataset (60,000 images)
# -------------------------------------------------------
train_dataset = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor()
)

# Load Testing Dataset (10,000 unseen images)
test_dataset = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor()
)

# -------------------------------------------------------
# DataLoaders
# -------------------------------------------------------
# Gives training images in batches of 64
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

# Gives test images in batches of 64
test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

# -------------------------------------------------------
# Create CNN Model
# -------------------------------------------------------
model = CNN()

# -------------------------------------------------------
# Loss Function
# Measures how wrong the prediction is
# -------------------------------------------------------
loss_function = nn.CrossEntropyLoss()

# -------------------------------------------------------
# Optimizer
# Updates the weights using gradients
# -------------------------------------------------------
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 5

# =======================================================
# TRAINING
# =======================================================
print("Training Started...\n")

for epoch in range(epochs):

    model.train()      # Put model into training mode

    running_loss = 0

    for images, labels in train_loader:

        # Clear old gradients
        optimizer.zero_grad()

        # Forward Pass
        outputs = model(images)

        # Calculate Loss
        loss = loss_function(outputs, labels)

        # Calculate Gradients
        loss.backward()

        # Update Weights
        optimizer.step()

        running_loss += loss.item()

    print(
        f"Epoch [{epoch+1}/{epochs}] "
        f"Loss: {running_loss/len(train_loader):.4f}"
    )

# =======================================================
# TESTING
# =======================================================

print("\nTesting Started...\n")

# Put model into evaluation mode
model.eval()

correct = 0
total = 0

# Disable gradient calculation
with torch.no_grad():

    for images, labels in test_loader:

        # Predict
        outputs = model(images)

        # Get predicted class
        _, predicted = torch.max(outputs, 1)

        # Total number of images
        total += labels.size(0)

        # Count correct predictions
        correct += (predicted == labels).sum().item()

# Accuracy
accuracy = 100 * correct / total

print(f"\nTest Accuracy : {accuracy:.2f}%")

# =======================================================
# SAVE MODEL
# =======================================================

torch.save(model.state_dict(), "mnist_cnn.pth")

print("\nModel Saved Successfully!")