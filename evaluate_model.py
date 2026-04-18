import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from dataset_loader import get_dataloaders
from models.baseline_cnn import BaselineCNN
from models.resnet_model import get_resnet_model

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load data
train_loader, val_loader, test_loader, class_names = get_dataloaders(batch_size=32)

# Select model type to evaluate
model_type = "resnet_pretrained"   # options: baseline, resnet_pretrained, resnet_scratch

if model_type == "baseline":
    model = BaselineCNN()
    checkpoint_path = "baseline_best.pth"

elif model_type == "resnet_pretrained":
    model = get_resnet_model(pretrained=True, freeze_backbone=False)
    checkpoint_path = "resnet_pretrained_best.pth"

elif model_type == "resnet_scratch":
    model = get_resnet_model(pretrained=False, freeze_backbone=False)
    checkpoint_path = "resnet_scratch_best.pth"

else:
    raise ValueError("Invalid model_type selected.")

# Load the best model checkpoint
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model = model.to(device)
model.eval()

# Evaluate on test set
y_true = []
y_pred = []
y_probs = []
misclassified = []

sample_index = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        probs = F.softmax(outputs, dim=1)
        _, predicted = torch.max(outputs, 1)

        labels_np = labels.cpu().numpy()
        predicted_np = predicted.cpu().numpy()
        probs_np = probs.cpu().numpy()

        y_true.extend(labels_np)
        y_pred.extend(predicted_np)
        y_probs.extend(probs_np)

        
        for i in range(len(labels_np)):
            if labels_np[i] != predicted_np[i]:
                img_path, _ = test_loader.dataset.samples[sample_index]
                misclassified.append({
                    "path": img_path,
                    "true": class_names[labels_np[i]],
                    "pred": class_names[predicted_np[i]]
                })
            sample_index += 1

# Print evaluation results
print("\nTest Accuracy:")
print(f"{accuracy_score(y_true, y_pred):.4f}")

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nSome misclassified samples:\n")
for sample in misclassified[:5]:
    print(f"Image: {sample['path']}")
    print(f"True: {sample['true']} | Predicted: {sample['pred']}")
    print("-" * 50)