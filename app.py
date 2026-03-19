# app.py

from flask import Flask, request, jsonify
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model
import json

app = Flask(__name__)

# Load model and tokenizer
model = load_model('image_caption_model.h5')
with open('tokenizer.json', 'r') as f:
    tokenizer_data = f.read()
from tensorflow.keras.preprocessing.text import tokenizer_from_json
tokenizer = tokenizer_from_json(tokenizer_data)

# Load CNN for feature extraction (same as used in train)
from tensorflow.keras.applications import MobileNetV2
cnn_model = MobileNetV2(include_top=False, weights='imagenet', input_shape=(224,224,3))
cnn_model.trainable = False

# Helper to preprocess image and extract features
def extract_features_for_caption(filename):
    img = load_img(filename, target_size=(224,224))
    img = img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    feat = cnn_model.predict(img, verbose=0)
    return feat.reshape((-1,))

# Function to generate caption for one image
def generate_caption(image_path, max_length):
    in_text = 'startseq'
    # Generate word by word
    for i in range(max_length):
        # Convert text to sequence
        seq = tokenizer.texts_to_sequences([in_text])[0]
        seq = pad_sequences([seq], maxlen=max_length, padding='post')
        # Get CNN features
        photo_feat = extract_features_for_caption(image_path)
        # Predict next word
        yhat = model.predict([np.array([photo_feat]), np.array(seq)], verbose=0)
        yhat = np.argmax(yhat)
        word = tokenizer.index_word.get(yhat, None)
        if word is None:
            break
        in_text += ' ' + word
        if word == 'endseq':
            break
    # Remove start/end tokens
    final = in_text.split()
    final = final[1:-1] if len(final) > 2 else []
    return ' '.join(final)

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    image_file = request.files['image']
    image_path = 'temp.jpg'
    image_file.save(image_path)
    # Generate caption
    caption = generate_caption(image_path, max_length=MAX_LENGTH)
    return jsonify({'caption': caption})

if __name__ == '__main__':
    # Define MAX_LENGTH (should match training)
    MAX_LENGTH = 50
    app.run(host='0.0.0.0', port=5000, debug=False)
