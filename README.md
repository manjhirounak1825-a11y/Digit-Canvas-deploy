# Handwritten Digit Recognition

A Streamlit application that recognizes handwritten digits from 0 to 9. Users draw a digit on the canvas, and a convolutional neural network (CNN) predicts the digit and displays its confidence.

## Features

- Interactive mouse and touchscreen drawing canvas
- 28 x 28 image preprocessing and centering
- MNIST-trained TensorFlow/Keras CNN
- Real-time digit and confidence results
- Clear-drawing control

## Requirements

- Python 3.10 or newer
- The packages in `requerment.txt`

Required application packages include:

- Streamlit
- streamlit-drawable-canvas
- TensorFlow
- NumPy
- Pillow

## Setup

From the project directory, create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requerment.txt
python -m pip install streamlit streamlit-drawable-canvas
```

## Run the Application

```powershell
streamlit run app.py
```

Open the local URL shown by Streamlit, typically `http://localhost:8501`.

## Using the App

1. Draw a digit from 0 to 9 on the canvas.
2. Select **Predict digit**.
3. View the predicted digit and confidence score.
4. Use **Clear drawing** to start again.

## Model Behavior

The app loads `mnist_digit_cnn.keras` when it exists. If the model is not found, the app attempts to train a CNN with a local MNIST data file and saves the trained model as `mnist_digit_cnn.keras`.
