# 🤖 AI Handwritten Digit Recognition

A web-based Machine Learning application that recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN) trained on the MNIST dataset. The application allows users to draw a digit on a canvas or upload an image and instantly receive the predicted digit along with the confidence score.

---

## 📌 Project Overview

This project was developed as part of a **Machine Learning Internship**. It demonstrates how Deep Learning can be integrated with a web application using **TensorFlow**, **Flask**, **HTML**, **CSS**, and **JavaScript**.

The trained CNN model classifies handwritten digits with high accuracy and provides an interactive web interface for real-time predictions.

---

# ✨ Features

- Draw handwritten digits directly on the canvas.
- Upload handwritten digit images.
- Real-time digit prediction.
- Confidence score display.
- Top 3 predicted digits with probabilities.
- Processing time display.
- Model performance metrics.
- Training Accuracy Graph.
- Training Loss Graph.
- Confusion Matrix visualization.
- Sample Predictions visualization.
- Responsive and user-friendly interface.

---

# 🧠 Machine Learning Model

**Model Type**

Convolutional Neural Network (CNN)

**Dataset**

MNIST Handwritten Digits Dataset

**Framework**

TensorFlow / Keras

**Optimizer**

Adam

**Loss Function**

Sparse Categorical Crossentropy

**Programming Language**

Python

---

# 📊 Dataset Information

The MNIST dataset contains grayscale images of handwritten digits.

- Total Images: 70,000
- Training Images: 60,000
- Testing Images: 10,000
- Image Size: 28 × 28 pixels
- Number of Classes: 10 (Digits 0–9)

---

# 🌐 Web Application Features

The web interface allows users to:

- Draw a digit using the mouse.
- Upload an image for prediction.
- View the predicted digit.
- View prediction confidence.
- View processing time.
- See the top three predictions.
- Explore model performance graphs.

---

# 🛠 Technologies Used

### Backend

- Python
- Flask
- TensorFlow
- Keras
- NumPy
- Pillow

### Frontend

- HTML5
- CSS3
- JavaScript

### Data Visualization

- Matplotlib
- Scikit-learn

---

# 📂 Project Structure

```
MNIST_Web_App/

│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── model/
│   └── mnist_model.keras
│
├── templates/
│   └── index.html
│
├── static/
│   ├── style.css
│   ├── script.js
│   ├── accuracy_graph.png
│   ├── loss_graph.png
│   ├── confusion_matrix.png
│   ├── sample_predictions.png
│   └── model_metrics.json
```

---

# ⚙ Installation

## 1. Clone the Repository

```bash
git clone https://github.com/yourusername/MNIST-Handwritten-Digit-Recognition.git
```

---

## 2. Open the Project Folder

```bash
cd MNIST-Handwritten-Digit-Recognition
```

---

## 3. Install Required Packages

```bash
pip install -r requirements.txt
```

---

## 4. Train the Model

```bash
python train_model.py
```

This will:

- Train the CNN model.
- Save the trained model.
- Generate training graphs.
- Generate the confusion matrix.
- Generate sample predictions.
- Save model metrics.

---

## 5. Run the Flask Application

```bash
python app.py
```

---

## 6. Open Your Browser

```
http://127.0.0.1:5000
```

---

# 🚀 How to Use

1. Open the web application.
2. Draw any digit between **0 and 9**.
3. Click **Predict**.
4. View:
   - Predicted Digit
   - Confidence Score
   - Processing Time
   - Top 3 Predictions

You can also upload a handwritten digit image instead of drawing.

---

# 📈 Model Performance

The application displays:

- Test Accuracy
- Test Loss
- Training Accuracy Graph
- Training Loss Graph
- Confusion Matrix
- Sample Predictions

---

# 💡 Future Improvements

- Support for letters (A–Z).
- Real-time webcam digit recognition.
- Mobile device optimization.
- Additional datasets.
- Improved UI animations.
- Dark mode.
- Model comparison.
- Export prediction results.

---

# 🎯 Learning Outcomes

This project demonstrates:

- Image preprocessing
- Deep Learning using CNN
- Model training and evaluation
- TensorFlow and Keras
- Flask web development
- REST API integration
- JavaScript Fetch API
- Interactive HTML5 Canvas
- Data visualization
- End-to-end Machine Learning deployment

---

# 📜 License

This project is developed for educational and internship purposes.

---

# 👨‍💻 Author

**Machine Learning Internship Project**

Developed using:

- Python
- TensorFlow
- Flask
- HTML
- CSS
- JavaScript
- MNIST Dataset

---

# 🙏 Acknowledgements

- TensorFlow
- Keras
- Flask
- MNIST Dataset
- Scikit-learn
- NumPy
- Matplotlib

---

⭐ If you found this project useful, consider giving it a star on GitHub.