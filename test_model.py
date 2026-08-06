import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from keras.models import load_model
from keras.utils import image_dataset_from_directory

model = load_model("model.h5")

test_batch = image_dataset_from_directory(
    "./Processed_Test",
    image_size=(224, 224),
    batch_size=10,
    label_mode="categorical",
    shuffle=False
)

# Predict across the dataset
predictions = model.predict(test_batch)

y_pred = np.argmax(predictions, axis=-1)

# Extract true labels from the dataset batch
y_true = np.concatenate([y for x, y in test_batch], axis=0)
y_true = np.argmax(y_true, axis=-1)

# confusion matrix
cm = confusion_matrix(y_true, y_pred)
print("confusion matrix:\n", cm)

# accuracy
acc = accuracy_score(y_true=y_true, y_pred=y_pred)
print("accuracy:", acc)

# precision
prec = precision_score(y_true=y_true, y_pred=y_pred, average=None, zero_division=0)
print("precision:", prec)

# f1_score
f1 = f1_score(y_true=y_true, y_pred=y_pred, average=None, zero_division=0)
print("f1_score:", f1)

# recall
re = recall_score(y_true=y_true, y_pred=y_pred, average=None, zero_division=0)
print("recall_score:", re)
