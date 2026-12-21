FROM python:3.11-slim

WORKDIR /app

# Install Python dependencies first (caches layer if code changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only the prediction service and trained model
COPY cnn_predict.py best_tuned_cnn.keras ./

EXPOSE 9696

# Use 1 worker & --preload so the CNN loads into RAM once
ENTRYPOINT ["gunicorn", "--bind=0.0.0.0:9696", "--workers=1", "--threads=4", "--preload", "cnn_predict:app"]
