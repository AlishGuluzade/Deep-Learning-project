# Apple Leaf Disease Detection - Backend

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

Then open: http://localhost:7860

## Deploy to Google Cloud Run

Requirements: Google Cloud SDK (`gcloud`) installed and `gcloud auth login` done.

```bash
# Set your project (replace with your project ID)
gcloud config set project YOUR_PROJECT_ID

# Deploy directly from this folder (backend/) - Cloud Build automatically builds the image
gcloud run deploy apple-leaf-classifier \
  --source . \
  --region europe-west1 \
  --allow-unauthenticated \
  --memory 1Gi \
  --timeout 120
```

The first time you run this, it may prompt you to enable the Cloud Build and Artifact Registry APIs - type "y" to confirm.

When deployment finishes, you'll get a public URL (e.g. `https://apple-leaf-classifier-xxxxx-ew.a.run.app`).

### Notes
- `--memory 1Gi` is enough for PyTorch; increase to `2Gi` if needed
- You can change the region (e.g. `us-central1`)
- Free tier: 2 million requests/month, 360,000 GB-seconds of memory - usually enough for a small app like this
- When idle, the container automatically scales to zero (no cost), but the first request after idling may be slower (cold start)

## About the model

- CNN_Model2 architecture (3 conv layers + BatchNorm + Global Average Pooling)
- Test results: Precision 96.8%, Recall 96.1%, Accuracy 97.1%
- Classes: Apple scab, Black rot, Cedar apple rust, Healthy leaf

## Known limitation

The model was trained on the PlantVillage dataset, where all images have a
plain, light-colored (white/gray) background. Photos taken outdoors with a
dark or cluttered background may produce inaccurate predictions, since the
model has not seen such backgrounds during training. The UI includes a notice
about this. To improve robustness, retrain using `train_augmented.py`, which
adds stronger data augmentation (flips, rotation, color jitter, random
erasing) to reduce the model's reliance on background patterns.
