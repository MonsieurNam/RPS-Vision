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

def determine_winner(move1, move2):
    if move1 == move2:
        return "Draw!"
    
    rules = {
        "rock": "scissors",
        "scissors": "paper",
        "paper": "rock"
    }
    
    if rules.get(move1) == move2:
        return "Player 1 Wins!"
    else:
        return "Player 2 Wins!"

CAM_URL = "http://192.168.4.12:8080/video"
MODEL_FILE = os.path.join('models', 'rps_svm_model_v3.pkl')
ENCODER_FILE = os.path.join('models', 'label_encoder_v3.pkl')
CONFIDENCE_THRESHOLD = 0.85
PROCESSING_WIDTH = 1280
PROCESSING_HEIGHT = 720

print("Loading model and label encoder...")
model = joblib.load(MODEL_FILE)
label_encoder = joblib.load(ENCODER_FILE)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2, 
    min_detection_confidence=0.7, 
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils

print(f"Connecting to camera at: {CAM_URL}")
cap = cv2.VideoCapture(CAM_URL)
if not cap.isOpened():
    print("Error: Unable to connect to the camera.")
    exit()
    
print("Connection successful. Place both hands in the frame to start.")
print("Press 'q' to quit.")

while True:
    ret, frame_original = cap.read()
    if not ret: break

    frame = cv2.resize(frame_original, (PROCESSING_WIDTH, PROCESSING_HEIGHT))
    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    detected_hands = []
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            normalized_landmarks = process_and_normalize_landmarks(hand_landmarks.landmark)
            input_data = normalized_landmarks.reshape(1, -1)
            
            prediction_index = model.predict(input_data)
            probabilities = model.predict_proba(input_data)
            confidence = probabilities.max()
            
            if confidence >= CONFIDENCE_THRESHOLD:
                predicted_label = label_encoder.inverse_transform(prediction_index)[0]
                
                center_x = np.mean([lm.x for lm in hand_landmarks.landmark])
                
                detected_hands.append({
                    'move': predicted_label,
                    'center_x': center_x,
                    'landmarks': hand_landmarks
                })

    winner_text = ""
    if len(detected_hands) == 2:
        detected_hands.sort(key=lambda h: h['center_x'])
        
        p1 = detected_hands[0]
        p2 = detected_hands[1]
        
        p1_move = p1['move']
        p2_move = p2['move']
        
        winner_text = determine_winner(p1_move, p2_move)
        
        h, w, _ = frame.shape
        p1_coords = [(int(lm.x * w), int(lm.y * h)) for lm in p1['landmarks'].landmark]
        p1_text_pos = (min(c[0] for c in p1_coords), min(c[1] for c in p1_coords) - 20)
        cv2.putText(frame, f"P1: {p1_move.upper()}", p1_text_pos, cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
        
        p2_coords = [(int(lm.x * w), int(lm.y * h)) for lm in p2['landmarks'].landmark]
        p2_text_pos = (min(c[0] for c in p2_coords), min(c[1] for c in p2_coords) - 20)
        cv2.putText(frame, f"P2: {p2_move.upper()}", p2_text_pos, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
    
    if winner_text:
        text_size = cv2.getTextSize(winner_text, cv2.FONT_HERSHEY_TRIPLEX, 1.5, 2)[0]
        text_x = (frame.shape[1] - text_size[0]) // 2
        cv2.putText(frame, winner_text, (text_x, 50), cv2.FONT_HERSHEY_TRIPLEX, 1.5, (0, 255, 0), 2)
        
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
    cv2.imshow("Rock-Paper-Scissors AI (2-Player)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()