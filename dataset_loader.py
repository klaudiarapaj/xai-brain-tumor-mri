from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from data_preprocessing import train_transform, test_transform


def get_dataloaders(batch_size=32):

    # Load datasets using ImageFolder
    train_dataset = ImageFolder("data_split/train", transform=train_transform)
    val_dataset = ImageFolder("data_split/val", transform=test_transform)
    test_dataset = ImageFolder("data_split/test", transform=test_transform)

    # Create DataLoaders for each dataset
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, train_dataset.classes