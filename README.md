# HandSign_translator_model
A Python computer vision project combining MediaPipe landmark detection with a PyTorch model to classify hand signs and trigger real-time visual effects.

## How It Works
- `lets_capture.py` — Captures hand landmarks from my webcam to build the dataset.
- `csvvv.py` — Cleans up and saves the landmark data into a CSV.
- `modelll.py` — Trains the PyTorch model to recognize the hand signs.
- `predict.py` — Tests the trained model live on the webcam.
- `hand_sign_shadow_clone.py` — The main script that runs the camera, detects the sign, and triggers the effect.

## Dataset
Since `landmark_data.csv` is around 60 MB (too big for a normal GitHub upload), I put it in the **Releases** tab of this repo. If you want to retrain the model yourself, just download it from there and drop it into the main folder.

## Running It
Make sure you have Python installed, then grab the main libraries:
```bash
pip install torch mediapipe opencv-python
