# sign_language_recognition
Hand Gesture Recognition using MediaPipe and ANN
A real-time hand gesture recognition system built with Python, OpenCV,
MediaPipe, TensorFlow and Keras. The application detects hand
landmarks from a webcam feed and uses an Artificial Neural Network (ANN)
to classify four static hand gestures: Stand, Sit, Help and Stop.
Live Application Screenshots
The screenshots below show the webcam interface, detected hand
landmarks, predicted gesture and class-probability bars.
Low-confidence prediction

Stand prediction

Stop prediction

Overview
This project uses a landmark-based computer vision approach rather than
training directly on raw image pixels.
1. OpenCV captures images from the webcam.
2. MediaPipe Hands detects 21 landmarks on the hand.
3. The X, Y and Z coordinates of the landmarks are extracted, producing
   63 features per image.
4. The extracted features are used to train a feedforward ANN.
5. The trained model predicts the gesture from the live webcam feed.
The live application displays the predicted gesture and the probability
of each gesture class.
Supported Gestures
- Stand
- Sit
- Help
- Stop
Technologies Used
  Technology           Purpose
  Python               Core programming language
OpenCV               Webcam access, image processing and live display
MediaPipe Hands      Hand detection and landmark extraction
NumPy                Numerical operations and data handling
TensorFlow / Keras   ANN development and model training
Scikit-learn         Dataset splitting and model evaluation
How It Works
1. Image collection
Gesture images are captured using a webcam and saved in separate folders
for each class. The collection interface displays a region of interest
(ROI); the user places their hand inside it and presses a class-specific
key:

  Key   Gesture
  1   Stand
2   Sit
3   Help
4   Stop

The webcam view is mirrored. Images are cropped from a clean frame so
that the displayed ROI outline is not included in the saved samples.
2. Hand landmark extraction
MediaPipe Hands detects 21 hand landmarks. Each landmark contributes X,
Y and Z coordinates, resulting in 63 numerical features for each image.
Images where no hand is detected are skipped.
3. Dataset preparation
The extracted landmark features are stored as NumPy arrays and assigned
numerical class labels.

The project report describes a dataset of 122 samples:

  Gesture       Samples
  Stand              32
Sit                30
Help               32
Stop               28
Total     122

The dataset was split into 97 training samples and 25 test samples using
an 80:20 split.
4. ANN model
A feedforward Artificial Neural Network built with TensorFlow and Keras
classifies the 63 landmark features.

  Layer     Configuration
  Input     63 features
Dense 1   128 neurons, ReLU
Dropout   0.3
Dense 2   64 neurons, ReLU
Dropout   0.3
Dense 3   32 neurons, ReLU
Output    4 neurons, Softmax

Training configuration
- Optimizer: Adam
- Loss: Categorical crossentropy
- Metric: Categorical accuracy
- Maximum epochs: 200
- Batch size: 32
- Early stopping: 15 epochs without improvement in validation loss;
  best weights are retained
An ANN is used because each training sample represents one still image,
not a sequence of frames.
5. Live prediction
The live application loads the saved model and predicts gestures from
the webcam feed. It uses the same mirroring and cropped region as the
collection process.

To reduce flickering, a gesture is accepted only when the last 10 frames
agree and the confidence is above 0.8. The application also displays
class probability bars and a separate view of the cropped hand with its
detected landmarks.
Results
The model achieved 68% test accuracy on 25 unseen samples.

  Gesture     Precision   Recall   F1-score
  Stand            0.83     0.71       0.77
Sit              0.71     0.83       0.77
Help             0.67     0.33       0.44
Stop             0.56     0.83       0.67

These are preliminary results from a small dataset. With only 25 test
samples, a single incorrect prediction can noticeably change the
reported metrics. The results should not be interpreted as
production-level performance.
Project Files
The following names reflect the files currently present in the project
repository:
sign_language_recognition/
├── app.py
├── collectdata.py
├── data.py
├── function.py
├── trainmodel.py
├── model.json
├── model.h5
├── requirements.txt
├── README.md
├── .gitignore
└── screenshots/
    ├── live-prediction-low-confidence.png
    ├── live-prediction-stand.png
    └── live-prediction-stop.png
The report describes the image dataset and extracted landmark data as
separate folders. Keep large datasets and generated files out of Git
unless they are intentionally being shared.
Setup and Usage
Prerequisites
- Python
- A working webcam
- Git (to clone the repository)
1. Clone the repository
git clone https://github.com/TimeTraveller09/sign_language_recognition.git
cd sign_language_recognition
2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate
3. Install dependencies
If the repository includes requirements.txt:
pip install -r requirements.txt
The project uses OpenCV, MediaPipe, NumPy, TensorFlow/Keras and
Scikit-learn. Compatible package versions may be required, particularly
for MediaPipe and TensorFlow.
4. Run the application
python app.py
The application uses the webcam. Allow camera access and place your hand
inside the displayed region of interest.
Note: The exact command-line arguments and the order for running
data collection, feature extraction and training depend on the
implementation in the Python scripts. Check each script before running
the training pipeline from scratch.

Challenges and Solutions
  Challenge                           Solution
  The ROI outline appeared in saved   Save the crop from a clean frame
images                              and draw the ROI only on the
display frame

  Still images did not provide a time Use a feedforward ANN with one
sequence for an LSTM                image as one sample

  Images without a detected hand      Skip those images during landmark
created empty samples               extraction

  Live predictions flickered between  Require agreement across 10
gestures                            consecutive frames and confidence
above 0.8

  Training and live images differed   Use the same mirroring and crop in
due to mirroring                    both processes
Package compatibility issues        Install compatible versions of
MediaPipe, TensorFlow, TensorBoard
and related dependencies
Limitations
- The dataset contains only 122 images, so the model's evaluation is
  preliminary.
- The model uses one hand and 63 landmark features.
- Landmark values depend on hand position and distance from the
  camera.
- The system uses a fixed region of interest.
- It recognizes static gestures, not moving gestures.
Future Improvements
- Collect more varied samples across people, lighting conditions,
  angles and distances.
- Normalize landmarks relative to the wrist and hand size.
- Validate two-hand landmark extraction.
- Add more gestures.
- Explore sequence-based models such as LSTMs if moving gestures are
  introduced.
- Develop a more user-friendly interface.
Author
Ekta Verma
B.Tech --- Artificial Intelligence and Data Science
Bikaner Technical University (2023--2027)
