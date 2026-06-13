import json
import io
import os
import torch
import torch.nn as nn
from flask import Flask, request, jsonify, render_template
from torchvision import transforms
from PIL import Image

app = Flask(__name__)

CLASS_NAMES = json.load(open("class_names.json"))

CLASS_INFO = {
    "Apple___Apple_scab": "Apple scab",
    "Apple___Black_rot": "Black rot",
    "Apple___Cedar_apple_rust": "Cedar apple rust",
    "Apple___healthy": "Healthy leaf"
}


class CNN_Model2(nn.Module):
    """3-layer CNN with BatchNorm and Global Average Pooling, used for
    classifying apple leaf images into 4 categories."""

    def __init__(self, num_classes=4):
        super(CNN_Model2, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


# Load model once at startup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN_Model2(num_classes=len(CLASS_NAMES))
model.load_state_dict(torch.load("cnn_model2_best.pth", map_location=device))
model.to(device)
model.eval()

# Same preprocessing used during training
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]
    try:
        img = Image.open(io.BytesIO(file.read())).convert("RGB")
    except Exception:
        return jsonify({"error": "Could not read image"}), 400

    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]

    results = []
    for i, cls in enumerate(CLASS_NAMES):
        results.append({
            "class": cls,
            "label": CLASS_INFO.get(cls, cls),
            "probability": round(float(probs[i]) * 100, 2)
        })

    results.sort(key=lambda r: r["probability"], reverse=True)

    return jsonify({"predictions": results, "top": results[0]})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=False)
