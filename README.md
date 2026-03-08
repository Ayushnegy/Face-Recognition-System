# 😊 Emotion Recognition System

A **Python-based facial expression recognition** system built on a dataset of
seven emotions (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`,
`surprise`). The project demonstrates how to load image data, train a
convolutional neural network (CNN), then perform both batch and real-time
inference using OpenCV and TensorFlow/Keras.

> 💡 *This README is intentionally thorough: every detail, command, and tip is
> covered, along with diagrams and example output.*

---

## 📁 Dataset & Directory Structure

The dataset you attached follows this layout:

```
face recog sys/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── test/
    ├── angry/
    ├── ...
```

* Each subfolder contains grayscale face images in JPG format.
* Images are unevenly distributed; the loader resizes them to **48×48 pixels**
  and normalizes pixel values to `[0,1]`.

> 🎯 **Goal**: classify an input face into one of the seven emotions.

---

## 🛠️ Setup & Installation

### 1. Clone / unpack workspace

Make sure the workspace folder contains `train/` and `test/` as shown above.

### 2. Create a virtual environment (recommended)

```powershell
cd "c:\Users\PC\Downloads\face recog sys"
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

`requirements.txt` contains:

```text
tensorflow>=2.0
opencv-python
numpy
```

> ✅ **Tip:** If you have a GPU, install the GPU-enabled `tensorflow` package
> and ensure CUDA/cuDNN are configured.

---

## 📦 Project Structure

```
face recog sys/
├── face_recognition.py   # main script (see "Code Overview")
├── requirements.txt
├── README.md             # this file
├── train/                # training images (input data)
└── test/                 # validation/test images
```

The script uses relative paths by default but all locations are configurable
via command‑line arguments.

---

## 🧠 Model Architecture

A compact CNN with three convolutional blocks followed by a dense head:

```mermaid
flowchart TB
    A[Input 48x48x1] --> B[Conv2D 32x3]
    B --> C[BatchNorm]\n    C --> D[MaxPool 2x2]\n    D --> E[Dropout 0.25]
    E --> F[Conv2D 64x3]
    F --> G[BatchNorm]\n    G --> H[MaxPool]
    H --> I[Dropout 0.25]
    I --> J[Conv2D 128x3]
    J --> K[BatchNorm]\n    K --> L[MaxPool]\n    L --> M[Dropout 0.25]
    M --> N[Flatten] --> O[Dense 128 relu] --> P[Dropout 0.5] --> Q[Dense 7 softmax]
```

* **Optimizer:** Adam (lr=0.001)
* **Loss:** Categorical crossentropy
* **Metrics:** Accuracy

> 💡 The architecture is small to keep training feasible on a CPU, but you can
> scale it up for better accuracy.

---

## 🧩 Code Overview

File: `face_recognition.py`

### Key functions

* `load_data(data_dir)` – iterates through subdirectories, loads, resizes,
  normalizes, and one-hot encodes labels. Returns `(images, labels, label_map)`.
* `build_model(num_classes)` – constructs and compiles the CNN.
* `train(args)` – loads train/val sets, fits the model, saves weights and
  `label_map.json`.
* `predict(args)` – loads a single image and prints the predicted emotion.
* `camera(args)` – opens webcam via OpenCV, detects faces with a Haar
  cascade, predicts emotion on each face, and overlays the label live.

### Command‑line interface

```
usage: face_recognition.py [-h] {train,predict,camera} ...
```

* `train` – required: `--train-dir`, `--val-dir`; optional: epochs, batch size,
  model/label paths
* `predict` – `--image` path plus model/label paths
* `camera` – live mode using webcam (press **q** to exit)

`:see_no_evil:` The script writes a `label_map.json` allowing numeric indices to
be mapped back to folder names.

---

## 📈 Training the Model

```powershell
python face_recognition.py train \
    --train-dir train \
    --val-dir test \
    --epochs 30 \
    --batch-size 64 \
    --model-path emotion_model.h5 \
    --labels-path label_map.json
```

* **Epochs** – recommended 30+; monitor training/validation loss.
* **Batch size** – start with 64; lower if you experience OOM errors.

### ✅ Expected output

```
Epoch 1/30
...  – loss: 1.95 – accuracy: 0.30 – val_loss: 1.75 – val_accuracy: 0.35
...
Training finished. Model saved to emotion_model.h5
```

### ⏱ Tips

1. Use `ModelCheckpoint` to save best weights.
2. Add `ImageDataGenerator` for augmentation (rotation, shift, flip).
3. Enable TensorBoard: `callbacks=[TensorBoard(log_dir="logs")]`.

---

## 🧪 Evaluation & Validation

After training, run inference on the `test/` set or perform k‑fold cross-validation.
A simple evaluation script could load each image, call `predict()`, and compute
accuracy, confusion matrix, etc.

> 📊 **Sample confusion matrix placeholder:**
>
> ![confusion matrix](docs/confusion_matrix.png)
>
> Replace with your own chart generated via matplotlib/seaborn.

---

## 🎯 Inference

### Single image

```powershell
python face_recognition.py predict --image path\to\sample.jpg
```

_Output:_
```
Predicted emotion: happy
```

### Live webcam

```powershell
python face_recognition.py camera
```

Press **q** to quit. Faces will be boxed and labeled. Example frame:

```
+------------------------+
| [😄 happy]  [😠 angry] |
+------------------------+
```

> 🔍 The Haar cascade may mis-detect; for better results consider using a
> modern face detector (e.g. Dlib or OpenCV’s DNN module).

---

## 📝 Label Mapping

`label_map.json` looks like:

```json
{
  "0": "angry",
  "1": "disgust",
  "2": "fear",
  "3": "happy",
  "4": "neutral",
  "5": "sad",
  "6": "surprise"
}
```

This file is automatically produced during training and used during inference.

---

## 🧰 Troubleshooting & FAQ

* **"ImportError: cv2 not found"** – run `pip install opencv-python` or check
  that your virtualenv is activated.
* **Low accuracy** – try augmenting data, increasing model capacity, or
  balancing classes.
* **Webcam not opening** – ensure your camera index (`0` by default) is
  correct; test with a simple OpenCV snippet.
* **CUDA errors** – confirm that your TensorFlow build matches your CUDA version.

---

## ✨ Extensions & Future Work

* Export to TensorFlow Lite / ONNX for mobile/edge deployment.
* Replace Haar cascade with a deep face detector for robustness.
* Add a GUI using Tkinter or PyQt with sliders and model options.
* Create a REST API using Flask/FastAPI to serve the model.
* Incorporate face alignment before prediction.

---

## 📜 License

MIT License – feel free to fork and modify.

---

## 🧑‍💻 Contributing

1. Fork the repo.
2. Create a new branch (`feature/xyz`).
3. Submit a pull request with detailed description.

Your contributions are welcome!

---

*Generated by GitHub Copilot (Raptor mini) on March 9, 2026.*
