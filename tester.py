import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
from trainer import ConvolutionalNeuralNetwork, batch_size

# Download test data from open datasets.
test_data = datasets.CIFAR10(
    root="data",
    train=False,
    download=True,
    transform=ToTensor(),
)

test_dataloader = DataLoader(test_data, batch_size=batch_size)

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

model = ConvolutionalNeuralNetwork().to(device)
model.load_state_dict(torch.load("model.pth", weights_only=True))

classes = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

model.eval()

test_bound = 10
correct = 0
cur_iteration = 0

with torch.no_grad():
    for data in test_dataloader:
        x, y = data
        out = model(x)
        _, pred = torch.max(out, 1)
        for actual, predicted in zip(y, pred):
            print(f'Predicted: "{classes[predicted]}", Actual: "{classes[actual]}"')
            if predicted == actual:
                correct += 1
            cur_iteration += 1
            if(cur_iteration >= test_bound):
                break
        if(cur_iteration >= test_bound):
                break

print(f'Correctness: {correct/test_bound*100:.2f}%')