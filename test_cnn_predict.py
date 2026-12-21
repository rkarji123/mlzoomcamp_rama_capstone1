import requests

url = 'http://localhost:9696/predict'
with open('dataset/single_prediction/cat_or_dog_1.jpg', 'rb') as f:
    response = requests.post(url, files={'file': f})

print(response.json())