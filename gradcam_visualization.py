import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision import transforms

from models.resnet_model import get_resnet_model

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Class names
class_names = ["glioma", "meningioma", "notumor", "pituitary"]

# Image preprocessing for Grad-CAM (same as training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Load the best model
model = get_resnet_model(pretrained=True, freeze_backbone=False)
model.load_state_dict(torch.load("resnet_pretrained_best.pth", map_location=device))
model = model.to(device)
model.eval()

# Hooks to store features and gradients
features = []
gradients = []

def forward_hook(module, input, output):
    features.append(output)

def backward_hook(module, grad_input, grad_output):
    gradients.append(grad_output[0])

# Last convolutional layer in ResNet18
target_layer = model.layer4[1].conv2

# Register hooks
target_layer.register_forward_hook(forward_hook)
target_layer.register_full_backward_hook(backward_hook)

# Choose a test image to visualize
image_path = "data_split/test/glioma/Te-gl_158.jpg"   # change this to one test image
#image_path = "data_split/test/meningioma/Tr-me_1263.jpg"

# Load and preprocess the image
image = Image.open(image_path).convert("RGB")
input_tensor = transform(image).unsqueeze(0).to(device)

# Forward pass
output = model(input_tensor)
pred_class = output.argmax(dim=1).item()

# Backward pass to get gradients
model.zero_grad()
score = output[0, pred_class]
score.backward()

# Get the feature maps and gradients
feature_map = features[0].detach().cpu().squeeze(0)      
gradient = gradients[0].detach().cpu().squeeze(0)        

# Global average pooling of gradients to get weights
weights = gradient.mean(dim=(1, 2))                     

# Create the Grad-CAM heatmap
cam = torch.zeros(feature_map.shape[1:], dtype=torch.float32)

for i, w in enumerate(weights):
    cam += w * feature_map[i]

cam = F.relu(cam)
cam -= cam.min()
cam /= cam.max() + 1e-8
cam = cam.numpy()

# Resize CAM to original image size
cam_img = Image.fromarray(np.uint8(cam * 255)).resize((224, 224), Image.BILINEAR)
cam = np.array(cam_img) / 255.0

# Prepare original image for display
original = image.resize((224, 224))
original_np = np.array(original) / 255.0

# Display original image and Grad-CAM heatmap
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(original_np)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(original_np)
plt.imshow(cam, cmap="jet", alpha=0.4)
plt.title(f"Grad-CAM\nPredicted: {class_names[pred_class]}")
plt.axis("off")

plt.tight_layout()
plt.savefig("gradcam_example.png", dpi=300, bbox_inches="tight")
plt.show()