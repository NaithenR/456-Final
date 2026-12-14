import torch
import torch.nn as nn
from torchvision import models

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2),  
        )

    def forward(self, x):
        return self.classifier(self.features(x))

def build_resnet18(num_classes=2):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT) 
    model.fc = nn.Linear(model.fc.in_features, 2)  
    return model

if __name__ == "__main__":
    cnn = SimpleCNN()
    print("CNN output:", cnn(torch.randn(4, 3, 32, 32)).shape)
    print("CNN params:", sum(p.numel() for p in cnn.parameters()))

    resnet = build_resnet18()
    print("ResNet output:", resnet(torch.randn(4, 3, 224, 224)).shape)
    print("ResNet params:", sum(p.numel() for p in resnet.parameters()))