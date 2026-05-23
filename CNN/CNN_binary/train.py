from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator

model = Sequential()

model.add(Conv2D(32, (3, 3), input_shape=(64, 64, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Flatten())
model.add(Dense(units=128, activation='relu'))
model.add(Dense(units=1, activation='sigmoid'))

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])


datagen = ImageDataGenerator(
    rescale=1./255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2   
)


training_set = datagen.flow_from_directory(
    'my_dir',
    target_size=(64, 64),
    batch_size=8,
    class_mode='binary',
    subset='training'
)


val_set = datagen.flow_from_directory(
    'my_dir',
    target_size=(64, 64),
    batch_size=8,
    class_mode='binary',
    subset='validation'
)


model.fit(
    training_set,
    steps_per_epoch=len(training_set),
    epochs=100,
    validation_data=val_set,
    validation_steps=len(val_set)
)

model_json = model.to_json()
with open("model.json", "w") as json_file:
    json_file.write(model_json)

model.save_weights("model.weights.h5")

print("Saved model to disk")