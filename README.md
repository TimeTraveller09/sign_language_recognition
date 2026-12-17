# Sign Language Recognition

A real-time hand gesture recognition application that uses MediaPipe to extract hand landmarks and a feedforward neural network to classify static gestures from a webcam feed.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge&logo=google&logoColor=white)

## Overview

This project recognizes four static hand gestures—**Stand**, **Sit**, **Help**, and **Stop**—using a landmark-based computer vision pipeline.

Instead of training directly on images, the system:

1. Captures a hand region from the webcam.
2. Uses MediaPipe Hands to detect 21 hand landmarks.
3. Converts each landmark's X, Y, and Z coordinates into a 63-value feature vector.
4. Uses an Artificial Neural Network (ANN) to classify the feature vector.
5. Stabilizes predictions across consecutive webcam frames before displaying the result.

## Supported Gestures

| Gesture | Key | Gesture | Key |
|---|---:|---|---:|
| Stand | `1` | Sit | `2` |
| Help | `3` | Stop | `4` |

## Features

- Real-time webcam-based gesture recognition
- MediaPipe 21-point hand landmark detection
- 63-feature landmark representation
- TensorFlow/Keras feedforward ANN
- Region of interest (ROI) for consistent capture
- Mirrored camera feed
- Live class probability visualization
- 10-frame prediction smoothing
- Confidence threshold of 80%
- Separate ROI preview with hand landmark rendering

## System Architecture

```text
Webcam
  |
  v
Mirror Frame + Crop Region of Interest
  |
  v
MediaPipe Hands: 21 Landmarks
  |
  v
63 Landmark Features (21 x, y, z values)
  |
  v
Dense Neural Network
  |
  v
Gesture Prediction + Confidence
```

## Model Details

The model is a dense feedforward network designed for a single still-image sample. It does not use LSTM or temporal sequences.

| Layer | Configuration |
|---|---|
| Input | 63 features |
| Dense 1 | 128 neurons, ReLU |
| Dropout | 0.3 |
| Dense 2 | 64 neurons, ReLU |
| Dropout | 0.3 |
| Dense 3 | 32 neurons, ReLU |
| Output | 4 neurons, Softmax |

**Training configuration:**

- Optimizer: Adam
- Loss: Categorical crossentropy
- Metric: Categorical accuracy
- Epochs: Up to 200
- Batch size: 32
- Early stopping: 15 epochs without validation-loss improvement
- Best weights: Restored automatically

## Dataset and Results

The reported dataset contains 122 labeled samples:

| Gesture | Samples |
|---|---:|
| Stand | 32 |
| Sit | 30 |
| Help | 32 |
| Stop | 28 |
| **Total** | **122** |

The data was split into **97 training** and **25 test** samples using an 80:20 stratified split.

| Gesture | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Stand | 0.83 | 0.71 | 0.77 |
| Sit | 0.71 | 0.83 | 0.77 |
| Help | 0.67 | 0.33 | 0.44 |
| Stop | 0.56 | 0.83 | 0.67 |

**Test accuracy: 68%**

> These results are preliminary. The small test set makes metrics sensitive to individual predictions, so they should not be interpreted as production-level performance.

## Project Structure

```text
sign_language_recognition/
├── app.py               # Live gesture recognition
├── collectdata.py       # Capture labeled gesture images
├── data.py              # Extract and save MediaPipe keypoints
├── function.py          # Shared MediaPipe and drawing functions
├── trainmodel.py        # Train and evaluate the ANN
├── model.h5             # Trained Keras model
├── model.json           # Model architecture
├── Logs/                # TensorBoard training logs
├── .gitignore
└── README.md
```

The image and extracted-data folders are generated locally:

```text
Image/STAND/
Image/SIT/
Image/HELP/
Image/STOP/
MP_Data/stand/
MP_Data/sit/
MP_Data/help/
MP_Data/stop/
```

## Requirements

- Python 3
- A webcam
- OpenCV
- MediaPipe
- NumPy
- TensorFlow/Keras
- Scikit-learn

Package versions may require compatibility testing, especially between MediaPipe and TensorFlow.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/TimeTraveller09/sign_language_recognition.git
cd sign_language_recognition
```

### 2. Create a virtual environment

**Linux/macOS:**

```bash
python -m venv venv
source venv/bin/activate
```

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install opencv-python mediapipe numpy tensorflow scikit-learn tensorboard
```

## Usage

### Collect gesture images

```bash
python collectdata.py
```

Place your hand in the displayed ROI and use:

- `1` — Stand
- `2` — Sit
- `3` — Help
- `4` — Stop
- `Q` — Quit

Images are saved under `Image/<GESTURE>/`.

### Extract landmark data

```bash
python data.py
```

This script processes saved images, skips frames where no hand is detected, and saves 63-value NumPy arrays under `MP_Data/<gesture>/`.

Set `SHOW_PREVIEW = False` in `data.py` to run extraction without the preview window.

### Train the model

```bash
python trainmodel.py
```

Training saves:

- `model.h5` — trained model weights and architecture context
- `model.json` — serialized model architecture
- `Logs/` — TensorBoard training data

To inspect training in TensorBoard:

```bash
tensorboard --logdir Logs
```

### Run live recognition

```bash
python app.py
```

Allow camera access, place your hand in the white ROI, and press `Q` to exit.

A prediction becomes the active label only when:

- 10 recent predictions agree, and
- the selected gesture confidence exceeds 80%.

## Implementation Notes

- The collection and prediction scripts use the same mirrored frame and ROI coordinates.
- The clean frame is cropped before the ROI outline is drawn, preventing the outline from appearing in collected images.
- Frames where MediaPipe detects no hand are excluded during landmark extraction.
- Live prediction resets after the hand leaves the ROI.
- The class probability bars display the latest detected-hand prediction, while the output label requires 10-frame agreement.

## Challenges and Improvements

### Challenges Addressed

- **ROI contamination:** Cropped the image before drawing the display-only ROI outline.
- **Prediction flickering:** Added smoothing across 10 consecutive frames.
- **Invalid training samples:** Skipped images where no hand was detected.
- **Mirroring mismatch:** Used the same mirrored frame and crop in collection and prediction.
- **Frame/sequence mismatch:** Used a dense ANN because each sample represents one still image.

### Known Limitations

- The dataset is small and limited in visual diversity.
- Recognition depends on one hand inside a fixed ROI.
- Landmark values vary with hand position and camera distance.
- The system recognizes static poses, not moving gestures or sign-language sentences.
- Performance may change under different lighting, backgrounds, and camera hardware.

### Future Improvements

- Collect more samples across people, lighting conditions, angles, and distances.
- Normalize landmarks relative to the wrist and hand size.
- Improve support for varying hand position and camera distance.
- Add more gestures and multi-hand support.
- Explore sequence models if moving gestures are added.
- Add automated setup and dependency version management.
- Improve the interface and provide clearer prediction feedback.

## Author

**Ekta Verma**  
B.Tech — Artificial Intelligence and Data Science  
Bikaner Technical University (2023–2027)
