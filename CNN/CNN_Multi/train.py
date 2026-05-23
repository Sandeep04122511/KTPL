from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPool2D, Dense, Flatten, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import numpy as np
from PIL import Image
import os

data = []
labels = []
classes = 4
cur_path = os.getcwd()

classs = {
    0: "Elephant",
    1: "Fox",
    2: "Tiger",
    3: "Zebra"
}

print("Obtaining Images & Labels..............")

for i in range(classes):
    path = os.path.join(cur_path, 'my_dir', str(i))

    if not os.path.exists(path):
        print(f"Folder not found: {path}")
        continue

    images = os.listdir(path)

    for a in images:
        try:
            image_path = os.path.join(path, a)
            image = Image.open(image_path).convert('RGB')
            image = image.resize((30, 30))
            image = np.array(image)

            data.append(image)
            labels.append(i)

            print(f"{a} Loaded")
        except Exception as e:
            print(f"Error loading image {a}: {e}")

print("Dataset Loaded")

data = np.array(data, dtype='float32')
labels = np.array(labels)

data = data / 255.0

print("Data shape:", data.shape)
print("Labels shape:", labels.shape)

X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

print("X_train shape:", X_train.shape)
print("X_test shape :", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape :", y_test.shape)

y_train = to_categorical(y_train, classes)
y_test = to_categorical(y_test, classes)


print("Training under process...")

model = Sequential([
    Input(shape=(30, 30, 3)),

    Conv2D(filters=32, kernel_size=(5, 5), activation='relu'),
    Conv2D(filters=32, kernel_size=(5, 5), activation='relu'),
    MaxPool2D(pool_size=(2, 2)),
    Dropout(rate=0.25),

    Conv2D(filters=64, kernel_size=(3, 3), activation='relu'),
    Conv2D(filters=64, kernel_size=(3, 3), activation='relu'),
    MaxPool2D(pool_size=(2, 2)),
    Dropout(rate=0.25),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(rate=0.5),
    Dense(classes, activation='softmax')
])

print("Initialized model")

model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.summary()

history = model.fit(
    X_train,
    y_train,
    batch_size=32,
    epochs=100, 
    validation_data=(X_test, y_test)
)

loss, acc = model.evaluate(X_test, y_test, verbose=0)

print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {acc:.4f}")

model.save("my_model.h5")
print("Model saved as my_model.h5")
print("Training Completed Successfully")