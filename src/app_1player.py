import cv2
import mediapipe as mp
import numpy as np
import joblib
import os

def process_and_normalize_landmarks(landmarks_input):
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


CAM_URL = "http://192.168.4.12:8080/video"
MODEL_FILE = os.path.join('models', 'rps_svm_model_v3.pkl') 
ENCODER_FILE = os.path.join('models', 'label_encoder_v3.pkl') 
CONFIDENCE_THRESHOLD = 0.8

print("Đang tải mô hình (v3) và bộ mã hóa nhãn...")
model = joblib.load(MODEL_FILE)
label_encoder = joblib.load(ENCODER_FILE)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

print(f"Đang kết nối đến camera tại: {CAM_URL}")
cap = cv2.VideoCapture(CAM_URL)

while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        
        normalized_landmarks = process_and_normalize_landmarks(hand_landmarks.landmark)
        
        input_data = normalized_landmarks.reshape(1, -1)
        
        prediction_index = model.predict(input_data)
        probabilities = model.predict_proba(input_data)
        confidence = probabilities.max()

        if confidence >= CONFIDENCE_THRESHOLD:
            predicted_label = label_encoder.inverse_transform(prediction_index)[0]
            display_text = f"{predicted_label.upper()} ({confidence*100:.1f}%)"
            
            h, w, _ = frame.shape
            x_coords = [lm.x * w for lm in hand_landmarks.landmark]
            y_coords = [lm.y * h for lm in hand_landmarks.landmark]
            cv2.putText(frame, display_text, (int(min(x_coords)), int(min(y_coords)) - 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Rock-Paper-Scissors AI v2 (Rotation Invariant)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()