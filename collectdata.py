
import os
import cv2

ACTIONS = ['stand', 'sit', 'help', 'stop']

directory = 'Image'

KEY_MAP = {
    ord('1'): 'stand',
    ord('2'): 'sit',
    ord('3'): 'help',
    ord('4'): 'stop'
}

# ROI coordinates
X1, Y1, X2, Y2 = 0, 40, 300, 400

# Create folders and count images
count = {}

for action in ACTIONS:
    folder = os.path.join(directory, action.upper())
    os.makedirs(folder, exist_ok=True)
    count[action] = len([
        f for f in os.listdir(folder)
        if f.lower().endswith('.png')
    ])

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open camera")

message = "Press 1-4 to collect images"
message_timer = 0

print("1 = STAND")
print("2 = SIT")
print("3 = HELP")
print("4 = STOP")
print("Q = QUIT")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # Crop hand region
    roi = frame[Y1:Y2, X1:X2]

    display = frame.copy()

    # Draw ROI
    cv2.rectangle(
        display,
        (X1, Y1),
        (X2, Y2),
        (255, 255, 255),
        2
    )

    # Show counts
    for i, action in enumerate(ACTIONS):
        cv2.putText(
            display,
            f"{action.upper()}: {count[action]}",
            (320, 60 + i * 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Show save confirmation
    if message_timer > 0:
        cv2.putText(
            display,
            message,
            (20, 430),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )
        message_timer -= 1

    cv2.imshow("Hand Gesture Collection", display)

    key = cv2.waitKey(10) & 0xFF

    if key == ord('q'):
        break

    if key in KEY_MAP:

        action = KEY_MAP[key]

        folder = os.path.join(
            directory,
            action.upper()
        )

        filename = f"{count[action]}.png"
        path = os.path.join(folder, filename)

        success = cv2.imwrite(path, roi)

        if success:
            count[action] += 1
            message = f"Saved: {action.upper()}"
            print(f"Saved: {path}")
        else:
            message = "Image saving failed!"

        message_timer = 30

cap.release()
cv2.destroyAllWindows()

