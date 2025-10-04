import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import joblib
import os
import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm

TRAIN_DATA_DIR = os.path.join('tmp', 'rps-train', 'rps')
TEST_DATA_DIR = os.path.join('tmp', 'rps-test', 'rps-test-set')

MODEL_DIR = 'models'
MODEL_FILE = os.path.join(MODEL_DIR, 'rps_svm_model_v3.pkl')
ENCODER_FILE = os.path.join(MODEL_DIR, 'label_encoder_v3.pkl')

def process_and_normalize_landmarks(landmarks_input):
    """
    Hàm chuẩn hóa landmarks, BẤT BIẾN với vị trí, kích thước và góc xoay.
    """
    base_x, base_y = landmarks_input[0].x, landmarks_input[0].y
    coords = np.array([[lm.x - base_x, lm.y - base_y] for lm in landmarks_input])
    reference_vector = coords[9]
    angle = np.arctan2(reference_vector[1], reference_vector[0])
    rotation_angle = np.pi / 2 - angle
    rotation_matrix = np.array([
        [np.cos(rotation_angle), -np.sin(rotation_angle)],
        [np.sin(rotation_angle), np.cos(rotation_angle)]
    ])
    rotated_coords = np.dot(coords, rotation_matrix.T) 
    max_dist = np.max(np.linalg.norm(rotated_coords, axis=1))
    if max_dist > 1e-6:
        normalized_coords = rotated_coords / max_dist
    else:
        normalized_coords = rotated_coords
    return normalized_coords.flatten()

def create_landmarks_from_dir(data_dir, hands_processor):
    landmark_data = []
    for label in os.listdir(data_dir):
        label_dir = os.path.join(data_dir, label)
        if not os.path.isdir(label_dir): continue

        print(f"Đang xử lý thư mục: {label_dir}")
        for img_name in tqdm(os.listdir(label_dir), desc=f'  -> {label}'):
            img_path = os.path.join(label_dir, img_name)
            img = cv2.imread(img_path)
            if img is None: continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands_processor.process(img_rgb)

            if results.multi_hand_landmarks:
                landmarks = results.multi_hand_landmarks[0].landmark
                normalized_landmarks = process_and_normalize_landmarks(landmarks)
                landmark_data.append([label] + normalized_landmarks.tolist())

    header = ['label'] + [f'coord_{i}' for i in range(42)]
    return pd.DataFrame(landmark_data, columns=header)

print("Bắt đầu Giai đoạn 2 (v3): Chuẩn hóa bất biến với góc xoay...")

mp_hands = mp.solutions.hands
hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

print("\n--- Bước 1: Xử lý dữ liệu TRAINING ---")
train_df = create_landmarks_from_dir(TRAIN_DATA_DIR, hands)
print(f"  -> Hoàn tất! {len(train_df)} mẫu training.")

print("\n--- Bước 2: Xử lý dữ liệu TESTING ---")
test_df = create_landmarks_from_dir(TEST_DATA_DIR, hands)
print(f"  -> Hoàn tất! {len(test_df)} mẫu testing.")

hands.close()

X_train = train_df.drop('label', axis=1).values
y_train_labels = train_df['label']
X_test = test_df.drop('label', axis=1).values
y_test_labels = test_df['label']

le = LabelEncoder()
y_train = le.fit_transform(y_train_labels)
y_test = le.transform(y_test_labels)

print("\nÁnh xạ nhãn (Label Mapping):")
for index, label in enumerate(le.classes_):
    print(f"  {label} -> {index}")

print("\n--- Bước 3: Huấn luyện mô hình SVM ---")
model = SVC(kernel='rbf', probability=True, C=10) 
model.fit(X_train, y_train)
print("  -> Huấn luyện hoàn tất.")

print("\n--- Bước 4: Đánh giá mô hình trên bộ test riêng biệt ---")
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"  -> Độ chính xác (Accuracy) trên bộ test: {accuracy * 100:.2f}%")
print("\nBáo cáo phân loại chi tiết:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

os.makedirs(MODEL_DIR, exist_ok=True)
joblib.dump(model, MODEL_FILE)
joblib.dump(le, ENCODER_FILE)

print(f"\nHoàn thành Giai đoạn 2 (v3)! Model đã lưu tại {MODEL_FILE}")