from pyngrok import ngrok
from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load your trained model
MODEL_PATH = 'animal_classifier_model.h5'
model = load_model(MODEL_PATH)

# Define the classes your model predicts
classes = ["Bear", "Bird", "Cat", "Cow", "Deer", "Dog", "Dolphin", "Elephant", "Giraffe", "Horse", "Kangaroo", "Lion", "Panda", "Tiger", "Zebra"]  # Replace with your actual classes

def model_predict(img_path):
    """Preprocess image and predict class"""
    img = image.load_img(img_path, target_size=(224, 224))  # adjust to your model input
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = x / 255.0
    preds = model.predict(x)
    return classes[np.argmax(preds)]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def upload_and_predict():
    if 'file' not in request.files:
        return redirect(request.url)
    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # Predict using the model
    pred_class = model_predict(filepath)

    return render_template('result.html', prediction=pred_class, filename=filename)

if __name__ == '__main__':
    # Expose Flask app to the internet
public_url = ngrok.connect(5000)
print("Your app is live at:", public_url)

    app.run(debug=True)
