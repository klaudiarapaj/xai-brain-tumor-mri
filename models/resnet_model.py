import torch.nn as nn
from torchvision import models

def get_resnet_model(pretrained=True, freeze_backbone=False):
    # Load the ResNet18 model with or without pretrained weights
    if pretrained:
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
    else:
        model = models.resnet18(weights=None)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 4)

    for param in model.fc.parameters():
        param.requires_grad = True

    return model