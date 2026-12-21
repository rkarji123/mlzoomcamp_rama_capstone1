import io
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify

model = tf.keras.models.load_model('best_tuned_cnn.keras', compile=False)

app = Flask('cat_dog_prediction')


def preprocess_image(image_bytes):
    # Resize to (96, 96) and scale pixels to [0, 1] to match training
    img = tf.keras.utils.load_img(io.BytesIO(image_bytes), target_size=(96, 96))
    img_array = tf.keras.utils.img_to_array(img) / 255.0
    return np.expand_dims(img_array, axis=0)


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No image file provided under key "file"'}), 400

    image_bytes = request.files['file'].read()
    x_input = preprocess_image(image_bytes)

    prob = float(model.predict(x_input, training=False)[0][0])
    label = 'dog' if prob >= 0.5 else 'cat'

    result = {
        'prediction': label,
        'dog_probability': round(prob, 4),
        'cat_probability': round(1.0 - prob, 4)
    }

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=9696)
