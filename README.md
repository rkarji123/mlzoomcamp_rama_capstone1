# mlzoomcamp_rama_capstone1
Capstone project for ML zoomcamp course

Dogs vs. Cats Image Classification — ML Zoomcamp Capstone 1


Problem Description

This project is an end-to-end binary image classification service built to distinguish between images of dogs and cats. Developed as a capstone project for the DataTalksClub Machine Learning Zoomcamp, it covers iterative Convolutional Neural Network (CNN) experimentation, hyperparameter tuning with Keras Tuner, model serialization, and containerized deployment as a Flask + Gunicorn web service.

Dataset

The dataset consists of 10,000 labeled RGB images across two classes (cats: 0, dogs: 1):

• Training Set (dataset/training_set/): 8,000 images

• Validation/Test Set (dataset/test_set/): 2,000 images

• Single Prediction Samples (dataset/single_prediction/): Standalone images (cat_or_dog_1.jpg, cat_or_dog_2.jpg) used for inference verification

• Source: https://github.com/rkarji123/mlzoomcamp_rama_capstone1/tree/main/dataset
(Note: The dataset/ directory is excluded from the Docker image via .dockerignore to keep the production container lightweight.)

Preprocessing & Data Augmentation

• Training Pipeline: Images are resized to (96, 96) pixels, rescaled to [0,1], and augmented on the fly using random shear (0.2), zoom (0.2), and horizontal flips to prevent overfitting.

• Validation & Inference Pipeline: Images are resized to (96, 96) and rescaled by 1/255.0 without augmentation.

Repository Structure

• dogs_and_cats_project.ipynb — Jupyter notebook documenting iterative CNN experiments, validation metrics, and Keras Tuner hyperparameter search.

• cnn_train.py — Standalone training script implementing the best CNN architecture with ModelCheckpoint and ReduceLROnPlateau callbacks.

• best_tuned_cnn.keras — Final saved Keras model artifact (91.90% validation accuracy) used for serving predictions.

• cnn_predict.py — Flask web service exposing the /predict endpoint on port 9696.

• test_cnn_predict.py — Client script that sends dataset/single_prediction/cat_or_dog_1.jpg to the running API and prints the JSON response.

• requirements.txt — Python dependencies for training and serving.

• Dockerfile & .dockerignore — Container setup built on python:3.11-slim running Gunicorn on port 9696.

Model Architecture & Experimentation

All models were trained on CPU for 25 epochs with a batch size of 32 using Binary Cross-Entropy loss and the Adam optimizer:

Iteration	                       Input Size	    Architecture & Regularization Highlights	                                             Best Val Accuracy

1. Baseline CNN                  64×64×3	      2 Conv2D blocks (32 filters each) + MaxPool + Dense(128)	                             80.65%
   
2. Deeper CNN + BatchNorm        96×96×3	      3 Conv2D blocks (32 → 64 → 128) + BatchNorm + MaxPool + Dense(128) + Dropout(0.5)	     87.30%
   
3. 4-Block CNN + LR Scheduler    96×96×3	      4 Conv2D blocks (32 → 64 → 128 → 256) + BatchNorm + MaxPool + Dense(128) + Dropout(0.5),
                                                Adam (lr=0.0005), ReduceLROnPlateau	                                                   91.00%
   
4. Hyperband Tuned CNN (Final)   96×96×3	      Keras Tuner search across learning rate, dense units, and dropout rate (30 trials)	   91.90%

Model Architecture & ExperimentationExport to Sheets

Winning Hyperparameters (best_tuned_cnn.keras)

• Convolutional Backbone: 4 blocks of Conv2D(32/64/128/256, kernel_size=3, activation='relu') → BatchNormalization → MaxPool2D(2, 2)

• Classifier Head: Flatten → Dense(128, activation='relu') → Dropout(0.4) → Dense(1, activation='sigmoid')

• Optimizer: Adam with learning_rate=0.0005

Running Locally


1. Clone the Repository & Install Dependencies

git clone https://github.com/rkarji123/mlzoomcamp_rama_capstone1.git

cd mlzoomcamp_rama_capstone1

pip install -r requirements.txt


2. Start the Prediction Service

python cnn_predict.py

The Flask server will start on http://0.0.0.0:9696.

3. Test the Endpoint

In a separate terminal, run the test client:

python test_cnn_predict.py


Running with Docker

1. Build the Image

docker build -t cat-dog-prediction .

2. Run the Container

docker run -it --rm -p 9696:9696 cat-dog-prediction

The container serves the app via Gunicorn (--workers=1 --timeout=120) on port 9696.

3. Send a Test Request

Run the test script against the container:

python test_cnn_predict.py

Or query the endpoint directly using curl:


curl -X POST http://localhost:9696/predict -F "file=@dataset/single_prediction/cat_or_dog_1.jpg"


Example API Response

json
{
  "cat_probability": 0.0,
  "dog_probability": 1.0,
  "prediction": "dog"
}
