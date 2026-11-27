# CodeAlpha - Handwritten Character Recognition

## Task
Recognize handwritten digits from 0 to 9 using a Convolutional Neural Network (CNN).

## Dataset
MNIST dataset. It contains 28 x 28 grayscale images of handwritten digits.

The TensorFlow Keras library downloads the dataset automatically the first time the program runs.

## Algorithm
1. Load the MNIST dataset.
2. Normalize image pixels from 0-255 to 0-1.
3. Build a CNN with convolution, pooling and dense layers.
4. Train the model.
5. Evaluate accuracy and print precision, recall and F1-score.
6. Save the trained model.

## Requirements
- Python 3.10 or 3.11 recommended
- TensorFlow
- NumPy
- Matplotlib
- Scikit-learn

## How to run
```bash
python -m pip install -r requirements.txt
python main.py
```

The first run needs an internet connection to download MNIST. Training time depends on your computer.

## Output
The program prints test accuracy and a classification report. It also displays one test image with its actual and predicted digit. The trained model is saved as `handwritten_digit_model.keras`.

## Project structure
- `main.py` - complete training and evaluation code
- `requirements.txt` - required Python libraries
