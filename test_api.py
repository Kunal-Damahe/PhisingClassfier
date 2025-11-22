import requests

# URL of the running Flask/FastAPI model prediction endpoint
url = "http://127.0.0.1:8000/predict"

# Sample input data for prediction
# Keys should match the feature names expected by your model
data = {
    "NumDots": 3,
    "NumDash": 1,
    "AtSymbol": 0,
    "UrlLength": 82,
    "NumSensitiveWords": 1,
    "NumIP": 0,
    "NumPct": 1,
    "NumNumericChars": 12,
    "NumQueryComponents": 3,
    "NumFragments": 0,
    "NumSubDomains": 2,
    "IsHTTPS": 1
}

# Send a POST request to the API with JSON input
response = requests.post(url, json=data)

# Print the response from the API (predicted result)
print(response.json())
