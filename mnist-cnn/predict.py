import torch

from model import CNN
from torchvision import datasets
from torchvision.transforms import ToTensor
model = CNN()
model.load_state_dict(torch.load("mnist_cnn.pth"))
model.eval()
test_dataset = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor()
)
image, label = test_dataset[0]
image = image.unsqueeze(0)
with torch.no_grad():

    output = model(image)
    _, predicted = torch.max(output, 1)
print("Actual Label    :", label)
print("Predicted Label :", predicted.item())