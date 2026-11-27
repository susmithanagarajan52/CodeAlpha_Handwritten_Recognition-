"""
CodeAlpha Task 3: Handwritten Character Recognition
CNN model trained on the MNIST handwritten digit dataset.
Run: python main.py
"""
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.metrics import classification_report

# 1. Load the MNIST dataset (downloads automatically the first time)
print("Loading MNIST dataset...")
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2. Prepare images: normalize pixel values and add the channel dimension
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

# 3. Build a simple Convolutional Neural Network (CNN)
model = Sequential([
    Conv2D(32, kernel_size=(3, 3), activation="relu",
           input_shape=(28, 28, 1)),
    MaxPooling2D(pool_size=(2, 2)),
    Conv2D(64, kernel_size=(3, 3), activation="relu"),
    MaxPooling2D(pool_size=(2, 2)),
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.3),
    Dense(10, activation="softmax")
])

# 4. Compile and train the model
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

print("Training the model...")
model.fit(x_train, y_train, epochs=5, batch_size=128,
          validation_split=0.1)

# 5. Evaluate the model using test data
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest accuracy: {test_accuracy * 100:.2f}%")

# 6. Show precision, recall and F1-score
predictions = np.argmax(model.predict(x_test, verbose=0), axis=1)
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# 7. Save the trained model
model.save("handwritten_digit_model.keras")
print("\nModel saved as handwritten_digit_model.keras")

# 8. Display a sample prediction
index = 0
plt.imshow(x_test[index].squeeze(), cmap="gray")
plt.title(f"Actual digit: {y_test[index]} | Predicted: {predictions[index]}")
plt.axis("off")
plt.show()
