"""Train the CNN and save the model, metrics and plots."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from tensorflow import keras
from tensorflow.keras import layers

from utils import SEED, load_splits

keras.utils.set_random_seed(SEED)
(x_train, y_train), (x_val, y_val), (x_test, y_test) = load_splits()

model = keras.Sequential([
    keras.Input((28, 28, 1)),
    # Augmentation is active only during training
    layers.RandomRotation(0.03, fill_mode="constant"),
    layers.RandomTranslation(0.08, 0.08, fill_mode="constant"),
    layers.RandomZoom(0.08, fill_mode="constant"),
    layers.Conv2D(32, 3, padding="same", use_bias=False),
    layers.BatchNormalization(),
    layers.ReLU(),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, padding="same", use_bias=False),
    layers.BatchNormalization(),
    layers.ReLU(),
    layers.MaxPooling2D(),
    layers.Conv2D(128, 3, padding="same", activation="relu"),
    layers.Flatten(),
    layers.Dropout(0.4),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax"),
])
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

history = model.fit(
    x_train, y_train, validation_data=(x_val, y_val), epochs=30, batch_size=64, verbose=2,
    callbacks=[
        keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
    ],
)

loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
predictions = model.predict(x_test, verbose=0).argmax(axis=1)
model.save("digit_cnn.keras")

with open("metrics.json", "w") as f:
    json.dump({
        "test_accuracy": float(accuracy), "test_loss": float(loss),
        "epochs": len(history.history["loss"]), "params": model.count_params(),
        "train": len(x_train), "val": len(x_val), "test": len(x_test),
        "report": classification_report(y_test, predictions, output_dict=True),
    }, f, indent=2)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, key in zip(axes, ["accuracy", "loss"]):
    ax.plot(history.history[key], label="train")
    ax.plot(history.history["val_" + key], label="validation")
    ax.set(title=key.title(), xlabel="epoch")
    ax.legend()
fig.tight_layout()
fig.savefig("training_curves.png", dpi=150)

ConfusionMatrixDisplay.from_predictions(y_test, predictions, cmap="Blues", colorbar=False)
plt.title("Confusion matrix (test set)")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print(f"Test accuracy: {accuracy:.4f}")
