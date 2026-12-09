"""Generate the 3-code-cell reduced notebook. Usage: python make_reduced_nb.py <student_id>"""
import sys, os, nbformat as nbf

SID = sys.argv[1] if len(sys.argv) > 1 else "s1234567"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "submission")
os.makedirs(OUT_DIR, exist_ok=True)

honesty = ("**Academic Honesty Statement**\n\n> I declare that this submission is my own work. I have acknowledged all "
           "sources of code, pretrained models, and other materials, and disclosed any use of AI tools in accordance "
           "with the course requirements.")

cell1 = r'''# Cell 1 - Define and Train (fresh kernel; requires student_dataset.npz in this directory)
import os, random
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
import keras
from keras import layers
from sklearn.model_selection import train_test_split

print(f"TensorFlow {tf.__version__} | Keras {keras.__version__}")
SEED = 42
CLASSES = np.array(list("abcdefghk"))  # fixed index -> letter mapping, shared with Cell 2
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED); np.random.seed(SEED); keras.utils.set_random_seed(SEED)

data = np.load("student_dataset.npz")
X_all = data["images"].astype("float32")
y_all = np.searchsorted(CLASSES, data["labels"])

# Same split as the report: 80% train / 10% validation / 10% held-out test (stratified, seed 42)
idx = np.arange(len(X_all))
tr_idx, tmp_idx = train_test_split(idx, test_size=0.2, stratify=y_all, random_state=SEED)
va_idx, te_idx = train_test_split(tmp_idx, test_size=0.5, stratify=y_all[tmp_idx], random_state=SEED)
X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
X_va, y_va = X_all[va_idx], y_all[va_idx]

# Normalisation statistics from the training split only (stored inside the model -> no leakage)
MU, SD = float(X_tr.mean()), float(X_tr.std())

WIDTH, DROPOUT, EPOCHS, BATCH, LR, WD = 24, 0.3, 30, 128, 1e-3, 1e-4


def conv_bn(x, filters):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.Activation("relu")(x)


def build_model():
    inp = keras.Input((32, 32), name="image")
    x = layers.Reshape((32, 32, 1))(inp)
    x = layers.Normalization(mean=MU, variance=SD ** 2)(x)
    # Spectrum-aware augmentation (active only during training)
    x = layers.RandomRotation(0.04, fill_mode="constant", fill_value=0.0)(x)
    x = layers.GaussianNoise(0.05)(x)
    for f in (WIDTH, 2 * WIDTH, 4 * WIDTH):
        x = conv_bn(x, f)
        x = conv_bn(x, f)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(DROPOUT)(x)
    out = layers.Dense(len(CLASSES), activation="softmax")(x)
    return keras.Model(inp, out, name="spectrum_cnn")


model = build_model()
steps = EPOCHS * int(np.ceil(len(X_tr) / BATCH))
model.compile(optimizer=keras.optimizers.AdamW(keras.optimizers.schedules.CosineDecay(LR, steps), weight_decay=WD),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
history = model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=EPOCHS, batch_size=BATCH, verbose=2)
print(f"Trainable parameters: {sum(int(np.prod(w.shape)) for w in model.trainable_weights):,}")


def predict_fn(X32x32: np.ndarray) -> np.ndarray:
    X32x32 = np.asarray(X32x32, dtype="float32").reshape(-1, 32, 32)
    probs = model.predict(X32x32, batch_size=512, verbose=0)  # inference mode: no weight/statistic updates
    return CLASSES[np.argmax(probs, axis=1)]
'''

cell2 = r'''# Cell 2 - Load the Saved Model (fresh kernel; does not need Cell 1 or student_dataset.npz)
import os, glob, json, zipfile
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
import keras
from keras import layers

print(f"TensorFlow {tf.__version__} | Keras {keras.__version__}")   # model file loads with Keras 3.6 or newer
CLASSES = np.array(list("abcdefghk"))  # same index -> letter mapping as Cell 1
MODEL_PATH = sorted(glob.glob("*_project1_model.keras"))[0]   # <student_id>_project1_model.keras in this directory


def build_model(mean, variance, width=24, dropout=0.3):
    """Same layers, in the same order, as Cell 1. Used only if this Keras version cannot read the saved configuration."""
    def conv_bn(x, filters):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        return layers.Activation("relu")(x)
    inp = keras.Input((32, 32), name="image")
    x = layers.Reshape((32, 32, 1))(inp)
    x = layers.Normalization(mean=mean, variance=variance)(x)
    x = layers.RandomRotation(0.04, fill_mode="constant", fill_value=0.0)(x)   # inactive at prediction time
    x = layers.GaussianNoise(0.05)(x)                                          # inactive at prediction time
    for f in (width, 2 * width, 4 * width):
        x = conv_bn(x, f)
        x = conv_bn(x, f)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    return keras.Model(inp, layers.Dense(len(CLASSES), activation="softmax")(x), name="spectrum_cnn")


try:
    model = keras.models.load_model(MODEL_PATH, compile=False)   # inference only: no optimizer needed
except Exception as err:
    print(f"load_model failed ({type(err).__name__}); rebuilding the architecture and loading the weights only")
    with zipfile.ZipFile(MODEL_PATH) as z:                        # the normalisation statistics stored in the file
        cfg = json.loads(z.read("config.json"))["config"]["layers"]
    norm = next(l["config"] for l in cfg if l["class_name"] == "Normalization")
    model = build_model(norm["mean"], norm["variance"])
    model.load_weights(MODEL_PATH)
print("loaded", MODEL_PATH)


def predict_fn(X32x32: np.ndarray) -> np.ndarray:
    X32x32 = np.asarray(X32x32, dtype="float32").reshape(-1, 32, 32)
    probs = model.predict(X32x32, batch_size=512, verbose=0)  # preprocessing is inside the model
    return CLASSES[np.argmax(probs, axis=1)]
'''

cell3 = r'''# Cell 3 - Predict and Evaluate (works unchanged after Cell 1 or Cell 2)
import numpy as np

eval_data = np.load("instructor_dataset.npz")
y_pred = predict_fn(eval_data["images"])
y_true = eval_data["labels"].astype(str)
accuracy = float(np.mean(y_pred == y_true))
print(f"Samples: {len(y_true)}  |  Accuracy: {accuracy:.4f}")
'''

nb = nbf.v4.new_notebook()
nb.cells = [
    nbf.v4.new_markdown_cell(f"# COSC3007 Deep Learning - Project 1 (Reduced Notebook)\n\nStudent ID: {SID}\n\n" + honesty),
    nbf.v4.new_markdown_cell("## Cell 1 - Define and Train"), nbf.v4.new_code_cell(cell1),
    nbf.v4.new_markdown_cell("## Cell 2 - Load the Saved Model"), nbf.v4.new_code_cell(cell2),
    nbf.v4.new_markdown_cell("## Cell 3 - Predict and Evaluate"), nbf.v4.new_code_cell(cell3),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
path = os.path.join(OUT_DIR, f"{SID}_project1_reduced_notebook.ipynb")
nbf.write(nb, path)
print("wrote", path)
