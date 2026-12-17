import os
import cv2
import numpy as np
from function import *  # mediapipe_detection, draw_styled_landmarks, extract_keypoints, mp_hands, DATA_PATH

# Must match the collection script
ACTIONS = ['stand', 'sit', 'help', 'stop']
IMAGE_DIR = 'Image'

SHOW_PREVIEW = True  # set False to run faster without the preview window

quit_requested = False
summary = {}

with mp_hands.Hands(
        model_complexity=0,
        min_detection_confidence=0.3,  # lower confidence for more hand captures
        min_tracking_confidence=0.3) as hands:

    for action in ACTIONS:
        # Collection script saves into upper-case folders: Image/STAND, Image/SIT, ...
        image_folder = os.path.join(IMAGE_DIR, action.upper())
        out_folder = os.path.join(DATA_PATH, action)
        os.makedirs(out_folder, exist_ok=True)

        if not os.path.isdir(image_folder):
            print(f"Warning: folder not found: {image_folder}")
            continue

        # Use whatever images actually exist (0.png, 1.png, ...), sorted numerically
        files = sorted(
            [f for f in os.listdir(image_folder) if f.lower().endswith('.png')],
            key=lambda f: int(os.path.splitext(f)[0])
        )

        saved, skipped = 0, 0

        for filename in files:
            frame = cv2.imread(os.path.join(image_folder, filename))
            if frame is None:
                print(f"Warning: could not read {action}/{filename}")
                skipped += 1
                continue

            # Run hand detection on the image
            image, results = mediapipe_detection(frame, hands)

            # Skip images where no hand was found (they would save an empty/zero sample)
            if not results.multi_hand_landmarks:
                print(f"No hand detected: {action}/{filename} (skipped)")
                skipped += 1
                continue

            # One image = one sample. The .npy keeps the image's number so they stay aligned.
            keypoints = extract_keypoints(results)
            np.save(os.path.join(out_folder, os.path.splitext(filename)[0]), keypoints)
            saved += 1

            if SHOW_PREVIEW:
                draw_styled_landmarks(image, results)
                cv2.putText(image, f"{action.upper()} {filename}", (15, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                cv2.imshow('OpenCV Feed', image)
                if cv2.waitKey(1) & 0xFF == ord('q'):  # press 'q' to stop everything
                    quit_requested = True
                    break

        summary[action] = (saved, skipped)
        if quit_requested:
            break

cv2.destroyAllWindows()

print("\nDone. Saved / skipped per action:")
for action, (saved, skipped) in summary.items():
    print(f"  {action.upper():6s} saved={saved}  skipped={skipped}")