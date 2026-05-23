from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing import image
import numpy as np
import os

model = Sequential()

model.add(Conv2D(32, (3, 3), input_shape=(64, 64, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Flatten())
model.add(Dense(units=128, activation='relu'))
model.add(Dense(units=1, activation='sigmoid'))

model.load_weights("model.weights.h5")

print("Model loaded successfully!")

test_path = "my_dir/Test"

def classify(img_path):
   
    img = image.load_img(img_path, target_size=(64, 64))
    
    img_array = image.img_to_array(img)
    
    img_array = img_array / 255.0
    
    img_array = np.expand_dims(img_array, axis=0)
    
    result = model.predict(img_array, verbose=0)
    prob = result[0][0]
    if prob < 0.5:
        prediction = "Mango"
    else:
        prediction = "Pineapple"
    
    print("Image:", img_path)
    print("Prediction value:", prob)
    print("Predicted class:", prediction)
    print("-" * 40)

for root, dirs, files in os.walk(test_path):
    for file in files:
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            file_path = os.path.join(root, file)
            classify(file_path)