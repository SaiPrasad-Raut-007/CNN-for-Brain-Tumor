from keras.layers import Rescaling
from keras.utils import image_dataset_from_directory
from keras.models import Sequential
from keras.optimizers import Adam
from keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Flatten,
    MaxPool2D,
    Dropout
)
from keras.callbacks import ModelCheckpoint

training_batch = image_dataset_from_directory(
    "./Processed_Training",
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(224, 224),
    batch_size=10,
    class_names=["glioma", "meningioma", "notumor", "pituitary"],
    label_mode="categorical"
)

validation_batch = image_dataset_from_directory(
    "./Processed_Training",
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(224, 224),
    batch_size=10,
    class_names=["glioma", "meningioma", "notumor", "pituitary"],
    label_mode="categorical"
)

normalization_layer = Rescaling(1./255)

model = Sequential(
    [
        normalization_layer,
        Conv2D(16, (3,3), activation="relu", padding="same", input_shape=(224, 224, 3)), BatchNormalization(), MaxPool2D(pool_size=(2, 2), strides=2),
        Conv2D(32, (3,3), activation="relu", padding="same"), BatchNormalization(), MaxPool2D(pool_size=(2, 2), strides=2),
        Conv2D(64, (3,3), activation="relu", padding="same"), BatchNormalization(), MaxPool2D(pool_size=(2, 2), strides=2),
        Conv2D(128, (3,3), activation="relu", padding="same"), BatchNormalization(), MaxPool2D(pool_size=(2, 2), strides=2),
        Flatten(),
        Dense(64, activation="relu"),
        Dropout(0.4),
        Dense(4, activation="softmax")
    ]
)

model.compile(
    optimizer=Adam(0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

checkpoint = ModelCheckpoint(
    filepath="model.h5",
    monitor="val_accuracy",
    mode="max",
    save_best_only=True,
)

model.fit(
    x=training_batch,
    validation_data=validation_batch,
    epochs=30,
    callbacks=[checkpoint]
)

model.save("model.h5")
