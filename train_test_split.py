import os
import shutil
from sklearn.model_selection import train_test_split

# original dataset folders
training_dir = "data/Training"
testing_dir = "data/Testing"

# new dataset folders
output_dir = "data_split"
train_dir = os.path.join(output_dir, "train")
val_dir = os.path.join(output_dir, "val")
test_dir = os.path.join(output_dir, "test")

# create folders
for folder in [train_dir, val_dir, test_dir]:
    os.makedirs(folder, exist_ok=True)

classes = os.listdir(training_dir)

for cls in classes:

    # create class folders
    os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
    os.makedirs(os.path.join(val_dir, cls), exist_ok=True)
    os.makedirs(os.path.join(test_dir, cls), exist_ok=True)

    # collect all images from Training + Testing
    train_images = [os.path.join(training_dir, cls, img) for img in os.listdir(os.path.join(training_dir, cls))]
    test_images = [os.path.join(testing_dir, cls, img) for img in os.listdir(os.path.join(testing_dir, cls))]

    all_images = train_images + test_images

    # split: 70% train, 30% temp
    train_imgs, temp_imgs = train_test_split(all_images, test_size=0.30, random_state=42)

    # split temp into 15% val, 15% test
    val_imgs, test_imgs = train_test_split(temp_imgs, test_size=0.50, random_state=42)

    # copy files
    for img in train_imgs:
        shutil.copy(img, os.path.join(train_dir, cls))

    for img in val_imgs:
        shutil.copy(img, os.path.join(val_dir, cls))

    for img in test_imgs:
        shutil.copy(img, os.path.join(test_dir, cls))

print("Dataset split completed: 70% train, 15% val, 15% test.")