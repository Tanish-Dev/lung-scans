import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

# ----------------------------
# Config
# ----------------------------
MODEL_PATH = "nih_chest_xray_densenet.keras"   # update if needed
TEST_DIR = "data/test"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# ----------------------------
# Load model
# ----------------------------
model = load_model(MODEL_PATH)

# ----------------------------
# Load test data
# ----------------------------
test_gen = ImageDataGenerator(rescale=1.0 / 255.0)

test_data = test_gen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

print("Class indices:", test_data.class_indices)

# Ground truth
y_true = test_data.classes          # 0 = abnormal, 1 = normal
class_names = ["abnormal", "normal"]

# ----------------------------
# Model prediction
# ----------------------------
# Model outputs probability of NORMAL (class index 1)
y_prob_normal = model.predict(test_data).ravel()

# Convert to probability of ABNORMAL
y_prob_abnormal = 1.0 - y_prob_normal

# ----------------------------
# ROC-AUC
# ----------------------------
auc = roc_auc_score(y_true == 0, y_prob_abnormal)
print(f"\nROC-AUC (abnormal): {auc:.4f}")

# ----------------------------
# Threshold evaluation
# ----------------------------
def evaluate_threshold(threshold):
    # Predict abnormal = 1 if prob_abnormal >= threshold
    y_pred_abnormal = (y_prob_abnormal >= threshold).astype(int)

    # Convert to original class indices: abnormal=0, normal=1
    y_pred = np.where(y_pred_abnormal == 1, 0, 1)

    print(f"\nThreshold = {threshold}")
    print(classification_report(y_true, y_pred, target_names=class_names))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))


for th in [0.3, 0.35, 0.4, 0.5]:
    evaluate_threshold(th)

# ----------------------------
# ROC Curve
# ----------------------------
fpr, tpr, _ = roc_curve(y_true == 0, y_prob_abnormal)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC Curve – NIH Chest X-ray Abnormality Screening")
plt.legend()
plt.tight_layout()
plt.show()