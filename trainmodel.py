import os
import numpy as np
from function import DATA_PATH  # folder where data_extraction.py saved the keypoints
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Dense, Dropout, Input
from keras.callbacks import TensorBoard, EarlyStopping

# Must match the collection and extraction scripts
ACTIONS = ['stand', 'sit', 'help', 'stop']

# Map actions to numeric labels
label_map = {label: num for num, label in enumerate(ACTIONS)}

# Load data: one .npy file = one image = one sample
samples, labels = [], []
for action in ACTIONS:
    folder = os.path.join(DATA_PATH, action)
    if not os.path.isdir(folder):
        print(f"Warning: folder not found: {folder}")
        continue

    files = [f for f in os.listdir(folder) if f.endswith('.npy')]
    for f in files:
        keypoints = np.load(os.path.join(folder, f), allow_pickle=True)
        samples.append(keypoints.flatten())
        labels.append(label_map[action])
    print(f"{action.upper():6s}: {len(files)} samples")

if not samples:
    raise RuntimeError("No keypoint files found. Run data_extraction.py first.")

X = np.array(samples, dtype='float32')            # shape: (num_samples, num_features)
y = to_categorical(labels, num_classes=len(ACTIONS))
num_features = X.shape[1]                         # read from the data, not hard-coded
print(f"\nX shape: {X.shape}, y shape: {y.shape}")

# Stratified split keeps the class balance in train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=np.argmax(y, axis=1), random_state=42, shuffle=True
)

# Model: plain dense network (no LSTM, because each sample is a single frame)
model = Sequential([
    Input(shape=(num_features,)),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(len(ACTIONS), activation='softmax')
])

model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

tb_callback = TensorBoard(log_dir='Logs')
early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

model.fit(
    X_train, y_train,
    epochs=200,
    batch_size=32,
    callbacks=[tb_callback, early_stop],
    validation_data=(X_test, y_test)
)
model.summary()


# Evaluate per class
pred = np.argmax(model.predict(X_test), axis=1)
true = np.argmax(y_test, axis=1)
print(classification_report(true, pred, target_names=ACTIONS, zero_division=0))

# Save
with open("model.json", "w") as json_file:
    json_file.write(model.to_json())
model.save('model.h5')
print("Model saved successfully.")