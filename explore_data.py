import os
import matplotlib.pyplot as plt
from PIL import Image
from data_preprocessing import train_transform 

train_path = "data_split/train"

classes = os.listdir(train_path)


# Class distribution analysis
counts = []

for c in classes:
    counts.append(len(os.listdir(os.path.join(train_path, c))))

plt.bar(classes, counts)
plt.title("Class Distribution in Training Dataset")
plt.xlabel("Class")
plt.ylabel("Number of Images")
plt.show()


# Sample image visualization
plt.figure(figsize=(10,6))

for i, c in enumerate(classes):
    img_path = os.path.join(train_path, c, os.listdir(os.path.join(train_path,c))[0])
    img = Image.open(img_path)

    plt.subplot(1,4,i+1)
    plt.imshow(img)
    plt.title(c)
    plt.axis("off")

plt.show()


# Analyze image sizes in the training dataset
sizes = []

for c in classes:
    class_path = os.path.join(train_path, c)

    for img_name in os.listdir(class_path)[:50]:  
        img_path = os.path.join(class_path, img_name)
        img = Image.open(img_path)
        sizes.append(img.size)

print("Example image sizes:", sizes[:10])


# Data distribution analysis for all splits
def count_images(folder):

    classes = os.listdir(folder)
    counts = {}

    for c in classes:
        counts[c] = len(os.listdir(os.path.join(folder,c)))

    return counts


print("Train distribution:", count_images("data_split/train"))
print("Validation distribution:", count_images("data_split/val"))
print("Test distribution:", count_images("data_split/test"))


# Data augmentation visualization
sample_class = classes[0]
sample_image_path = os.path.join(train_path, sample_class,
                                 os.listdir(os.path.join(train_path, sample_class))[0])

original_image = Image.open(sample_image_path)

# Apply augmentation transform
augmented_image = train_transform(original_image)

# Convert tensor to image for visualization
plt.figure(figsize=(6,3))

# Original
plt.subplot(1,2,1)
plt.imshow(original_image)
plt.title("Original Image")
plt.axis("off")

# Augmented
plt.subplot(1,2,2)
plt.imshow(augmented_image.permute(1,2,0))
plt.title("Augmented Image")
plt.axis("off")

plt.show()