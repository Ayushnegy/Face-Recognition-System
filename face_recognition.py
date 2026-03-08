import os
import cv2
import numpy as np
import json
import argparse

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
    BatchNormalization,
)
from tensorflow.keras.optimizers import Adam

IMG_SIZE = 48


def load_data(data_dir):
    """Walks a directory tree where each subdirectory is a label and
    returns (images, one-hot labels, label_map)."""

    images = []
    labels = []
    label_map = {}
    current_label = 0

    # sort to keep labels consistent between runs
    for emotion in sorted(os.listdir(data_dir)):
        emotion_path = os.path.join(data_dir, emotion)
        if not os.path.isdir(emotion_path):
            continue
        label_map[str(current_label)] = emotion
        for fname in os.listdir(emotion_path):
            file_path = os.path.join(emotion_path, fname)
            img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                # could be a hidden file or unreadable
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(current_label)
        current_label += 1

    images = np.array(images, dtype="float32") / 255.0
    images = np.expand_dims(images, -1)  # add channel dimension
    labels = np.array(labels)
    labels = to_categorical(labels, num_classes=current_label)

    return images, labels, label_map



def build_model(num_classes: int):
    """Return a small CNN suitable for grayscale image classification."""

    model = Sequential(
        [
            Conv2D(32, (3, 3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 1)),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.25),

            Conv2D(64, (3, 3), activation="relu"),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.25),

            Conv2D(128, (3, 3), activation="relu"),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.25),

            Flatten(),
            Dense(128, activation="relu"),
            Dropout(0.5),
            Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model



def train(args):
    X_train, y_train, label_map = load_data(args.train_dir)
    X_val, y_val, _ = load_data(args.val_dir)

    model = build_model(y_train.shape[1])
    model.summary()

    model.fit(
        X_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(X_val, y_val),
    )

    model.save(args.model_path)
    with open(args.labels_path, "w") as f:
        json.dump(label_map, f)

    print("Training finished. Model saved to", args.model_path)



def predict(args):
    model = load_model(args.model_path)
    with open(args.labels_path, "r") as f:
        label_map = json.load(f)

    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, 0)
    img = np.expand_dims(img, -1)

    pred = model.predict(img)
    idx = int(np.argmax(pred))
    emotion = label_map[str(idx)]
    print("Predicted emotion:", emotion)


def camera(args):
    """Open webcam and show real-time emotion predictions."""
    model = load_model(args.model_path)
    with open(args.labels_path, "r") as f:
        label_map = json.load(f)

    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            roi = gray[y : y + h, x : x + w]
            roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
            roi = roi.astype("float32") / 255.0
            roi = np.expand_dims(roi, 0)
            roi = np.expand_dims(roi, -1)
            pred = model.predict(roi)
            idx = int(np.argmax(pred))
            emotion = label_map[str(idx)]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(
                frame,
                emotion,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 0, 0),
                2,
            )
        cv2.imshow("emotion", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Emotion classification utility")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument(
        "--train-dir", default="train", help="directory containing training examples"
    )
    train_parser.add_argument(
        "--val-dir", default="test", help="directory containing validation/test examples"
    )
    train_parser.add_argument("--epochs", type=int, default=30)
    train_parser.add_argument("--batch-size", type=int, default=64)
    train_parser.add_argument(
        "--model-path", default="emotion_model.h5", help="where to save the trained Keras model"
    )
    train_parser.add_argument(
        "--labels-path", default="label_map.json", help="where to write the label mapping"
    )

    pred_parser = subparsers.add_parser("predict")
    pred_parser.add_argument("--image", required=True, help="path to a single image to classify")
    pred_parser.add_argument(
        "--model-path", default="emotion_model.h5", help="path to trained model"
    )
    pred_parser.add_argument(
        "--labels-path", default="label_map.json", help="path to label mapping json"
    )

    cam_parser = subparsers.add_parser("camera", help="run live webcam emotion detection")
    cam_parser.add_argument(
        "--model-path", default="emotion_model.h5", help="path to trained model"
    )
    cam_parser.add_argument(
        "--labels-path", default="label_map.json", help="path to label mapping json"
    )

    args = parser.parse_args()
    if args.command == "train":
        train(args)
    elif args.command == "predict":
        predict(args)
    elif args.command == "camera":
        camera(args)
