# Indian Sign Language Detection using CNN

This project implements an Indian Sign Language (ISL) gesture detection system using Convolutional Neural Networks (CNN) with TensorFlow/Keras and OpenCV. The system can classify images into different sign categories, such as `helmet`, `masked the face`, and `no signal`.

---

## Features

* Detect and classify hand gestures/images from ISL datasets.
* Preprocessing includes resizing, Gaussian blur, adaptive thresholding, and median filtering to improve accuracy.
* Uses a CNN model with 3 convolutional layers for feature extraction.
* Saves the trained model for real-time testing.
* Provides visual feedback during preprocessing and testing.
* Supports batch training and validation.

---

## Folder Structure

```
project/
│
├─ data/                  # Dataset folder
│   ├─ helmet/
│   ├─ masked the face/
│   └─ no signal/
│
├─ x.pickle               # Preprocessed images for training
├─ y.pickle               # Labels for training
├─ model_name.model       # Trained CNN model
├─ train.py               # Script to process data and train model
├─ test.py                # Script to test model on a single image
└─ README.md              # Project documentation
```

---

## Dependencies

* Python 3.x
* OpenCV (`cv2`)
* TensorFlow/Keras
* NumPy
* SciPy
* Matplotlib (for visualization)
* Pickle

Install dependencies via pip:

```bash
pip install opencv-python tensorflow keras numpy scipy matplotlib
```

---

### Dataset 
https://www.kaggle.com/datasets/prathumarikeri/indian-sign-language-isl

## Data Preprocessing

The preprocessing pipeline performs the following steps:

1. **Grayscale conversion**: Converts input image to grayscale.
2. **Cropping (optional)**: Crop the image to focus on the region of interest.
3. **Resizing**: Resizes images to a fixed size (default `200x200` pixels).
4. **Median filtering**: Reduces noise.
5. **Gaussian blur**: Smoothens the image.
6. **Adaptive Thresholding**: Highlights important features.
7. **Otsu Thresholding**: Further refines the binary image.

```python
img_test = preprocessing(img_gray, IMG_SIZE)
```

---

## Training the Model

The CNN architecture used:

* **Input layer**: `(IMG_SIZE, IMG_SIZE, 1)`
* **Conv2D** → 32 filters → ReLU → MaxPooling
* **Conv2D** → 64 filters → ReLU → MaxPooling
* **Conv2D** → 128 filters → ReLU → MaxPooling
* **Flatten**
* **Dense** → 256 → ReLU → Dropout 0.2
* **Output Dense** → Number of classes → Softmax

Training is performed using `sparse_categorical_crossentropy` loss and the Adam optimizer:

```python
history = model.fit(x, y, batch_size=5, epochs=2, validation_split=0.1)
```

After training, the model is saved:

```python
model.save('model_name.model')
```

---

## Testing the Model

The test script performs the following:

1. Loads the trained model.
2. Reads an image, converts to grayscale, and preprocesses it.
3. Predicts the class using the trained CNN.
4. Displays the original and processed images.
5. Prints prediction and inference time.

```python
prediction = model.predict([img_test.reshape(-1, IMG_SIZE, IMG_SIZE, 1)])
text = ALPHABET[int(np.argmax(prediction[0]))]
print('Predicted class:', text)
```

---

## Example Usage

```bash
python train.py   # Preprocess data and train model
python test.py    # Test a single image
```

During testing, the following windows will open:

* **whole input frame**: Original grayscale image
* **qwerty**: Preprocessed image ready for prediction

---

## Notes

* Ensure all dataset images are in `data/<category>` folders.
* Adjust `IMG_SIZE` to control resolution and performance.
* Increase epochs for better accuracy on larger datasets.
* The current learning rate is very small (`1e-7`) to prevent overshooting. You can tune it for faster convergence.

---
