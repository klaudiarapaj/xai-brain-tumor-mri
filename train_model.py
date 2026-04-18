import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from dataset_loader import get_dataloaders
from models.baseline_cnn import BaselineCNN
from models.resnet_model import get_resnet_model

# DEVICE
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# LOAD DATA
train_loader, val_loader, test_loader, class_names = get_dataloaders(batch_size=32)

# SELECT MODEL
model_type = "resnet_scratch"   # options: baseline, resnet_pretrained, resnet_scratch

if model_type == "baseline":
    model = BaselineCNN()
    learning_rate = 0.001

elif model_type == "resnet_pretrained":
    model = get_resnet_model(pretrained=True, freeze_backbone=False)
    learning_rate = 0.0001

elif model_type == "resnet_scratch":
    model = get_resnet_model(pretrained=False, freeze_backbone=False)
    learning_rate = 0.0001

else:
    raise ValueError("Invalid model_type selected.")

model = model.to(device)

# LOSS + OPTIMIZER
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)

# TRAINING SETTINGS

epochs = 5
best_val_loss = float("inf")
patience = 3
counter = 0
checkpoint_path = f"{model_type}_best.pth"
history_path = f"{model_type}_history.pth"

# TRACK METRICS
history = {
    "train_loss": [],
    "val_loss": [],
    "train_acc": [],
    "val_acc": []
}

# TRAIN LOOP
for epoch in range(epochs):

    # TRAINING
    model.train()
    running_loss = 0
    correct_train = 0
    total_train = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()

        if batch_idx % 20 == 0:
            print(f"Epoch {epoch+1}, Batch {batch_idx}/{len(train_loader)}")

    train_loss = running_loss / len(train_loader)
    train_acc = correct_train / total_train

    # VALIDATION
    model.eval()
    running_val_loss = 0
    correct_val = 0
    total_val = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total_val += labels.size(0)
            correct_val += (predicted == labels).sum().item()

    val_loss = running_val_loss / len(val_loader)
    val_acc = correct_val / total_val

    # SAVE METRICS
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    print(f"\nEpoch {epoch+1}/{epochs}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_acc:.4f}")
    print(f"Val Loss: {val_loss:.4f}")  
    print(f"Val Accuracy: {val_acc:.4f}")

    # SAVE BEST MODEL BASED ON VALIDATION LOSS
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        counter = 0
        torch.save(model.state_dict(), checkpoint_path)
        print("Best model saved!")
    else:
        counter += 1

    # EARLY STOPPING
    if counter >= patience:
        print("Early stopping triggered")
        break

# SAVE TRAINING HISTORY
torch.save(history, history_path)

# PLOT LOSS CURVE
plt.figure(figsize=(8, 5))
plt.plot(history["train_loss"], label="Train Loss")
plt.plot(history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss Curve")
plt.legend()
plt.show()

# PLOT ACCURACY CURVE
plt.figure(figsize=(8, 5))
plt.plot(history["train_acc"], label="Train Accuracy")
plt.plot(history["val_acc"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy Curve")
plt.legend()
plt.show()