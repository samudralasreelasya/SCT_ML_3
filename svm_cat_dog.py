# ==========================================
# SCT_ML_3
# Cat vs Dog Classification using SVM + HOG
# ==========================================

# Import Libraries
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from skimage.feature import hog

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# ==========================================
# DATASET PATHS
# ==========================================

CAT_FOLDER = "datasets/train/Cats"
DOG_FOLDER = "datasets/train/Dogs"

# ==========================================
# SETTINGS
# ==========================================

IMG_SIZE = 64
LIMIT = 1000

# ==========================================
# LISTS TO STORE DATA
# ==========================================

features = []
labels = []
original_images = []

# ==========================================
# IMAGE LOADING FUNCTION
# ==========================================

def load_images(folder, label):

    count = 0

    for file in os.listdir(folder):

        # Limit number of images
        if count >= LIMIT:
            break

        file_path = os.path.join(folder, file)

        # Read image
        image = cv2.imread(file_path)

        # Skip invalid images
        if image is None:
            continue

        try:

            # Resize image
            resized = cv2.resize(
                image,
                (IMG_SIZE, IMG_SIZE)
            )

            # Save original image for display
            rgb_image = cv2.cvtColor(
                resized,
                cv2.COLOR_BGR2RGB
            )

            original_images.append(rgb_image)

            # Convert to grayscale
            gray = cv2.cvtColor(
                resized,
                cv2.COLOR_BGR2GRAY
            )

            # Extract HOG Features
            hog_features = hog(
                gray,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm='L2-Hys'
            )

            # Store features and labels
            features.append(hog_features)
            labels.append(label)

            count += 1

        except Exception as e:

            print("Error processing:", file_path)
            print(e)

# ==========================================
# LOAD DATASET
# ==========================================

print("Loading Cat Images...")
load_images(CAT_FOLDER, 0)

print("Loading Dog Images...")
load_images(DOG_FOLDER, 1)

print("\nDataset Loaded Successfully!")

# ==========================================
# CONVERT TO NUMPY ARRAYS
# ==========================================

X = np.array(features)
y = np.array(labels)
original_images = np.array(original_images)

print("\nFeature Shape:", X.shape)
print("Labels Shape:", y.shape)

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test, img_train, img_test = train_test_split(
    X,
    y,
    original_images,
    test_size=0.2,
    random_state=42
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# ==========================================
# CREATE SVM MODEL
# ==========================================

print("\nTraining SVM Model...")

model = SVC(
    kernel='linear'
)

# ==========================================
# TRAIN MODEL
# ==========================================

model.fit(X_train, y_train)

print("Model Training Completed!")

# ==========================================
# MAKE PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# MODEL ACCURACY
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print("MODEL ACCURACY")
print("==============================")

print(f"Accuracy: {accuracy * 100:.2f}%")

# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\n==============================")
print("CLASSIFICATION REPORT")
print("==============================")

print(classification_report(
    y_test,
    y_pred,
    target_names=["Cat", "Dog"]
))

# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred)

print("\n==============================")
print("CONFUSION MATRIX")
print("==============================")

print(cm)

# ==========================================
# VISUALIZE CONFUSION MATRIX
# ==========================================

plt.figure(figsize=(6, 5))

plt.imshow(cm, cmap='Blues')

plt.title("Confusion Matrix")

plt.colorbar()

plt.xticks([0, 1], ["Cat", "Dog"])
plt.yticks([0, 1], ["Cat", "Dog"])

plt.xlabel("Predicted")
plt.ylabel("Actual")

# Add values inside confusion matrix
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):

        plt.text(
            j,
            i,
            cm[i, j],
            ha='center',
            va='center',
            color='black',
            fontsize=14
        )

plt.show()

# ==========================================
# SAMPLE IMAGE PREDICTIONS
# ==========================================

print("\nShowing Sample Predictions...")

plt.figure(figsize=(12, 8))

for i in range(6):

    prediction = model.predict([X_test[i]])[0]

    predicted_label = "Dog" if prediction == 1 else "Cat"
    actual_label = "Dog" if y_test[i] == 1 else "Cat"

    plt.subplot(2, 3, i + 1)

    # Show actual image
    plt.imshow(img_test[i])

    # Title
    plt.title(
        f"Predicted: {predicted_label}\nActual: {actual_label}"
    )

    plt.axis("off")

plt.tight_layout()

plt.show()

# ==========================================
# SAVE MODEL
# ==========================================

import pickle

with open("svm_cat_dog_model.pkl", "wb") as file:

    pickle.dump(model, file)

print("\nModel saved as svm_cat_dog_model.pkl")

# ==========================================
# END
# ==========================================

print("\nTask 3 Completed Successfully!")