import torch
from PIL import Image, ImageOps
from torchvision import transforms
import matplotlib.pyplot as plt
from model import CNN

# Load the trained model
model = CNN()
model.load_state_dict(torch.load("mnist_cnn.pth"))
model.eval()

# Read the image
image = Image.open("my_digit.png")

print("Original Size:", image.size)

# Convert to grayscale
image = image.convert("L")

# Invert colors (MNIST has white digits on black background)
image = ImageOps.invert(image)

# Resize to 28x28
image = image.resize((28, 28))

# Optional: See what the model sees

image.show()
# plt.imshow(image, cmap="gray")
# plt.title("28x28 Image")
# plt.show()

# Convert image to tensor
transform = transforms.ToTensor()
image = transform(image)

# Add batch dimension
image = image.unsqueeze(0)

# Predict
# with torch.no_grad():

#     output = model(image)

#     _, predicted = torch.max(output, 1)

# print("Predicted Digit:", predicted.item())
# test
# with torch.no_grad():
#     output = model(image)

#     probabilities = torch.softmax(output, dim=1)

#     print(probabilities)

#     _, predicted = torch.max(probabilities, 1)

# print("Predicted:", predicted.item())
with torch.no_grad():

    output = model(image)

    probabilities = torch.softmax(output, dim=1)

    print("Probabilities:")

    for i, p in enumerate(probabilities[0]):
        print(f"{i}: {p.item():.4f}")

    predicted = torch.argmax(probabilities, dim=1)

print("Predicted:", predicted.item())