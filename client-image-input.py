import requests

import base64
from io import BytesIO
from PIL import Image
with open("/teamspace/studios/nom-ocr-project/datasets/nomnaocr/test/images/page76a_jpg.rf.0eee956ea0a735ea06927b2f286ac517.jpg", "rb") as img_file:
    img_bytes = img_file.read()
    img_str = base64.b64encode(img_bytes).decode("utf-8")

print ("Sending request...", len(img_bytes), "bytes")
response = requests.post("http://127.0.0.1:8000/predict", json={"image": img_str})
print(f"Status: {response.status_code}\nResponse:\n {response.text}")
