import requests
#Api testing with reel variables
data = {
    "Duration" : 30,
    "Pulse"    : 120,
    "Maxpulse" : 150
}

response = requests.post("http://127.0.0.1:5000/predict", json=data)
print(response.json())