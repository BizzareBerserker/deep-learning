# import ResNet50 model from pytorch
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models

# load the model
model = models.resnet50(pretrained=True)

def max_pooling(x: np.ndarray, stride: int) -> np.ndarray:
    """Max pooling operation."""
    
    # x of shape (n, h, w); output of shape n, h/stride, w/stride)
    output = np.zeros((x.shape[0], x.shape[1] // stride, x.shape[2] // stride))
    
    for i in range(0, x.shape[1], stride):
        for j in range(0, x.shape[2], stride):
            output[:, i // stride, j // stride] = np.max(x[:, i:i+stride, j:j+stride], axis=(1, 2))
    
    return output


def avg_pooling(x: np.ndarray, stride: int) -> np.ndarray:
    """Average pooling operation."""
    
    output = np.zeros((x.shape[0], x.shape[1] // stride, x.shape[2] // stride))
    
    for i in range(0, x.shape[1], stride):
        for j in range(0, x.shape[2], stride):
            output[:, i // stride, j // stride] = np.mean(x[:, i:i+stride, j:j+stride], axis=(1, 2))
    
    return output


class ResNet(nn.Module):
    
    class Block(nn.Module):
        
        def __init__(self, inplanes: int, planes: int):
            super().__init__()
            self.conv1 = nn.Conv2d(in_channels=inplanes, out_channels=planes, kernel_size=3, stride=1, padding=0)
            self.bn1 = nn.BatchNorm2d(num_features=planes)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(in_channels=planes, out_channels=planes, kernel_size=3, stride=1, padding=0)
            self.bn2 = nn.BatchNorm2d(num_features=planes)
            self.expansion = 4
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels=inplanes, out_channels=planes, kernel_size=1, stride=1),
                nn.BatchNorm2d(num_features=planes)
            ) if inplanes != planes * self.expansion else nn.Identity()
            
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            identity = x
            
            out = self.conv1(x)
            out = self.bn1(out)
            out = self.relu(out)
            
            out = self.conv2(out)
            out = self.bn2(out)
            
            identity = self.downsample(identity)
            
            out += identity
            out = self.relu(out)
            
            return out
            
    
    def __init__(self, num_classes: int = 1000):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(num_features=64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self.make_layer(planes=64, blocks=2, stride=1)
        self.layer2 = self.make_layer(planes=128, blocks=2, stride=2)
        self.layer3 = self.make_layer(planes=256, blocks=2, stride=2)
        self.layer4 = self.make_layer(planes=512, blocks=2, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d(output_size=(1, 1))
        self.fc = nn.Linear(in_features=2048, out_features=num_classes)
        
    def make_layer(self, planes: int, blocks: int, stride: int) -> nn.Module:
        layers = []
        layers.append(self.Block(inplanes=64, planes=planes))
        for _ in range(1, blocks):
            layers.append(self.Block(inplanes=planes * self.Block.expansion, planes=planes))
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x


if __name__ == "__main__":
    x = np.round(np.random.rand(2, 4, 4) * 10)
    print("Input:")
    print(x)
    
    max_pooled = max_pooling(x, stride=2)
    print("Max pooled:")
    print(max_pooled)
    
    avg_pooled = avg_pooling(x, stride=2)
    print("Average pooled:")
    print(avg_pooled)

