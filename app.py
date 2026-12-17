import cv2
import numpy as np
from collections import deque
from keras.models import load_model
from function import mediapipe_detection, extract_keypoints, draw_styled_landmarks, mp_hands

# Must match the order used in training
ACTIONS = ['stand', 'sit', 'help', 'stop']

# Same ROI as the collection script
X1, Y1, X2, Y2 = 0, 40, 300, 400

THRESHOLD = 0.8      # minimum confidence to accept a prediction
SMOOTHING = 10       # number of recent frames that must agree

# Load the trained model
model = load_model("model.h5", compile=False)

colors = [(245, 117, 16)] * len(ACTIONS)


def prob_viz(res, actions, input_frame, colors):
    """Draw a probability bar for each action on the right side of the frame."""
    output_frame = input_frame.copy()
    for num, prob in enumerate(res):
        y = 60 + num * 40
        cv2.rectangle(output_frame, (320, y), (320 + int(prob * 150), y + 30), colors[num], -1)
        cv2.putText(output_frame, f"{actions[num]} {prob * 100:.0f}%", (325, y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return output_frame


recent = deque(maxlen=SMOOTHING)   # last few predicted class ids
current_label = ""
current_conf = 0.0

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open camera")

with mp_hands.Hands(
        model_complexity=0,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as hands:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror the frame, exactly like in the collection script
        frame = cv2.flip(frame, 1)

        # Crop the ROI from the clean frame, then draw on a copy
        cropframe = frame[Y1:Y2, X1:X2]
        display = frame.copy()
        cv2.rectangle(display, (X1, Y1), (X2, Y2), (255, 255, 255), 2)

        # Run hand detection on the ROI
        image, results = mediapipe_detection(cropframe, hands)

        res = None
        if results.multi_hand_landmarks:
            
            draw_styled_landmarks(image, results)

            # One frame = one sample, shape (1, num_features)
            keypoints = extract_keypoints(results)
            # res = model.predict(np.expand_dims(keypoints, axis=0), verbose=0)[0]
            res = model(np.expand_dims(keypoints, axis=0), training=False).numpy()[0]

            best = int(np.argmax(res))
            recent.append(best)

            # Accept only if the last N frames agree and confidence is high enough
            if (len(recent) == SMOOTHING
                    and len(set(recent)) == 1
                    and res[best] > THRESHOLD):
                current_label = ACTIONS[best]
                current_conf = res[best] * 100
        else:
            # No hand in the box: reset so old predictions don't carry over
            recent.clear()
            current_label = ""
            current_conf = 0.0

        # Probability bars (only when a hand is detected)
        if res is not None:
            display = prob_viz(res, ACTIONS, display, colors)

        # Output banner
        cv2.rectangle(display, (0, 0), (display.shape[1], 40), (245, 117, 16), -1)
        if current_label:
            text = f"Output: {current_label.upper()} ({current_conf:.0f}%)"
        elif results.multi_hand_landmarks:
            text = "Output: ..."
        else:
            text = "Show your hand in the box"
        cv2.putText(display, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow('OpenCV Feed', display)
        cv2.imshow('ROI', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()