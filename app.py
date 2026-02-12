# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import tensorflow as tf
# from PIL import Image
# import numpy as np
# import io

# app = Flask(__name__)
# CORS(app)  # Allow frontend

# # Load the trained model
# model = tf.keras.models.load_model("dyslexia_classifier_final.h5")

# def preprocess_image(image_bytes):
#     # Convert the image to RGB (3 channels)
#     img = Image.open(io.BytesIO(image_bytes)).convert('RGB').resize((128,128))  # Convert to RGB
#     img = np.array(img) / 255.0  # Normalize pixel values to [0, 1]
    
#     # Flatten the image to make it compatible with Dense layer (if required)
#     img = img.flatten()  # Flatten the image to 1D (124*124*3 = 46128)
    
#     # Reshape it to match the model input shape for Dense layer (batch_size, input_dim)
#     img = img.reshape(1, 128,128,3)  # Flatten the image (1D array of shape 12288)

#     return img

# @app.route('/predict', methods=['POST'])
# def predict():
#     # Check if the image file is part of the request
#     if 'image' not in request.files:
#         return jsonify({'error': 'No image uploaded'}), 400

#     # Read the image from the request
#     image = request.files['image'].read()

#     # Preprocess the image
#     img_array = preprocess_image(image)

#     # Make a prediction
#     prediction = model.predict(img_array)[0][0]

#     # Determine the result based on the prediction
#     result = 'Dyslexic' if prediction > 0.5  else 'Non-Dyslexic'

#     # Return the prediction as a JSON response
#     return jsonify({'prediction': result})

# if __name__ == '__main__':
#     app.run(debug=True)

#Updated on : 
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import tensorflow as tf
from PIL import Image
import numpy as np
import io
import os
from pathlib import Path

app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app)

# Configuration matching your script
CONFIG = {
    "model_path": "dyslexia_model_final.h5",
    "image_size": (224, 224),
    "class_names": ["dyslexic", "non_dyslexic"],  # Matches your CLASS_NAMES
    "use_grayscale": False,  # RGB images
    "threshold": 0.48945  # Temporary workaround
}

# Load the trained model
try:
    model = tf.keras.models.load_model(CONFIG["model_path"])
except Exception as e:
    print(f"\n❌ Error loading model: {str(e)}")
    print(f"Ensure '{CONFIG['model_path']}' exists.")
    exit()

def preprocess_image(image_bytes):
    """
    Preprocess image for CNN model:
    1. Convert to RGB
    2. Resize to 224x224
    3. Normalize to [0, 1]
    4. Add batch dimension
    """
    try:
        img = Image.open(io.BytesIO(image_bytes))
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img = img.resize(CONFIG["image_size"], Image.Resampling.LANCZOS)
        img_array = np.array(img) / 255.0  # Normalize
        img_array = np.expand_dims(img_array, axis=0)  # Shape: (1, 224, 224, 3)
        return img_array
    except Exception as e:
        raise ValueError(f"Image processing error: {str(e)}")

@app.route('/')
def serve_index():
    """Serve the frontend index page"""
    return send_from_directory('static', 'index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Handle prediction requests:
    1. Receive image file
    2. Preprocess for CNN model
    3. Make prediction with threshold workaround
    4. Return results
    """
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    try:
        # Get and process image
        image_bytes = request.files['image'].read()
        img_array = preprocess_image(image_bytes)
        
        # Make prediction
        probability = model.predict(img_array, verbose=0)[0][0]
        
        # Apply threshold workaround
        class_index = 1 if probability > CONFIG["threshold"] else 0
        predicted_class = CONFIG["class_names"][class_index]
        confidence = float(probability) if class_index == 1 else 1 - float(probability)
        
        # Characteristics
        characteristics = {
            "dyslexic": [
                "Letter reversals (b/d, p/q)",
                "Inconsistent spacing",
                "Variable letter sizes",
                "Phonetic spelling"
            ],
            "non_dyslexic": [
                "Consistent letter formation",
                "Regular spacing",
                "Uniform sizing",
                "Standard spelling"
            ]
        }
        
        return jsonify({
            'prediction': predicted_class,
            'confidence': round(confidence, 4),
            'probability': round(float(probability), 4),
            'model_type': 'CNN',
            'characteristics': characteristics[predicted_class],
            'warning': 'Using temporary threshold workaround due to model limitations'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/model-info', methods=['GET'])
def model_info():
    """Return information about the loaded model"""
    return jsonify({
        'model_type': 'CNN',
        'input_shape': CONFIG["image_size"],
        'grayscale': CONFIG["use_grayscale"],
        'classes': CONFIG["class_names"],
        'threshold': CONFIG["threshold"]
    })

if __name__ == '__main__':
    # Create static directory if it doesn't exist
    Path("static").mkdir(exist_ok=True)
    
    # Start the server
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)