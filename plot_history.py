import torch
import matplotlib.pyplot as plt

# Change the model_type variable to plot the history of different models (baseline, resnet_pretrained, resnet_scratch)
model_type = "resnet_pretrained"  

history = torch.load(f"{model_type}_history.pth")

# Loss Plot
plt.figure(figsize=(8, 5))
plt.plot(history["train_loss"], label="Train Loss")
plt.plot(history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title(f"{model_type} - Loss Curve")
plt.legend()
plt.grid()
plt.savefig(f"{model_type}_loss.png")  # saves image
plt.show()

# Accuracy Plot
plt.figure(figsize=(8, 5))
plt.plot(history["train_acc"], label="Train Accuracy")
plt.plot(history["val_acc"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title(f"{model_type} - Accuracy Curve")
plt.legend()
plt.grid()
plt.savefig(f"{model_type}_accuracy.png")  # saves image
plt.show()