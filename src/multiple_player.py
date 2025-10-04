import cv2
import mediapipe as mp
import numpy as np
import joblib
import os
import time
from collections import Counter

def process_and_normalize_landmarks(landmarks_input):
    base_x, base_y = landmarks_input[0].x, landmarks_input[0].y
    coords = np.array([[lm.x - base_x, lm.y - base_y] for lm in landmarks_input])
    reference_vector = coords[9]
    angle = np.arctan2(reference_vector[1], reference_vector[0])
    rotation_angle = np.pi / 2 - angle
    rotation_matrix = np.array([[np.cos(rotation_angle), -np.sin(rotation_angle)], [np.sin(rotation_angle), np.cos(rotation_angle)]])
    rotated_coords = np.dot(coords, rotation_matrix.T)
    max_dist = np.max(np.linalg.norm(rotated_coords, axis=1))
    if max_dist > 1e-6:
        normalized_coords = rotated_coords / max_dist
    else:
        normalized_coords = rotated_coords
    return normalized_coords.flatten()

def calculate_multiplayer_winner(moves):
    if not moves or len(moves) < 2:
        return "Waiting for players...", None, None

    counts = Counter(moves)
    unique_moves = list(counts.keys())

    if len(unique_moves) == 1 or len(unique_moves) == 3:
        return "Draw, play again!", None, None

    if len(unique_moves) == 2:
        move1, move2 = unique_moves[0], unique_moves[1]
        if counts[move1] < counts[move2]:
            minority_move, majority_move = move1, move2
        else:
            minority_move, majority_move = move2, move1

        rules = {"rock": "scissors", "scissors": "paper", "paper": "rock"}
        if rules.get(minority_move) == majority_move:
            return f"{minority_move.upper()} wins!", minority_move, None
        else:
            return f"{minority_move.upper()} loses!", None, minority_move

    return "Logic error", None, None

CAM_URL = "http://192.168.4.12:8080/video"
MODEL_FILE = os.path.join('models', 'rps_svm_model_v3.pkl')
ENCODER_FILE = os.path.join('models', 'label_encoder_v3.pkl')

GAME_STATE = "WAITING"
state_timer = 0
players = {}
next_player_id = 1
PLAYER_COLORS = [(255, 0, 0), (0, 0, 255), (0, 255, 255), (255, 0, 255), (255, 255, 0)]

model = joblib.load(MODEL_FILE)
label_encoder = joblib.load(ENCODER_FILE)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=5, min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(CAM_URL)
if not cap.isOpened():
    exit()

final_moves = []
result_text, winner_move, loser_move = "", None, None

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    current_time = time.time()
    if GAME_STATE == "WAITING" and len(players) >= 2 and current_time - state_timer > 3:
        GAME_STATE = "READY"
        state_timer = current_time
    elif GAME_STATE == "READY" and current_time - state_timer > 2:
        GAME_STATE = "CAPTURE"
        state_timer = current_time
    elif GAME_STATE == "CAPTURE" and current_time - state_timer > 1.5:
        GAME_STATE = "RESULTS"
        final_moves = [p['move'] for p in players.values() if p['move'] is not None]
        result_text, winner_move, loser_move = calculate_multiplayer_winner(final_moves)
        state_timer = current_time
    elif GAME_STATE == "RESULTS" and current_time - state_timer > 5:
        GAME_STATE = "WAITING"
        state_timer = current_time
        winner_move, loser_move = None, None

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    
    current_hands = {}
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            center_x = int(np.mean([lm.x for lm in hand_landmarks.landmark]) * w)
            center_y = int(np.mean([lm.y for lm in hand_landmarks.landmark]) * h)
            
            normalized_landmarks = process_and_normalize_landmarks(hand_landmarks.landmark)
            input_data = normalized_landmarks.reshape(1, -1)
            pred_index = model.predict(input_data)[0]
            move = label_encoder.inverse_transform([pred_index])[0]

            current_hands[(center_x, center_y)] = {'move': move, 'landmarks': hand_landmarks}

    matched_player_ids = set()
    if GAME_STATE in ["WAITING", "READY", "CAPTURE"]:
        for hand_pos, hand_data in current_hands.items():
            best_match_id = None
            min_dist = float('inf')
            
            for pid, pdata in players.items():
                dist = np.linalg.norm(np.array(hand_pos) - np.array(pdata['pos']))
                if dist < min_dist and dist < 150:
                    min_dist = dist
                    best_match_id = pid
            
            if best_match_id is not None and best_match_id not in matched_player_ids:
                players[best_match_id]['pos'] = hand_pos
                if GAME_STATE == "CAPTURE":
                    players[best_match_id]['move'] = hand_data['move']
                matched_player_ids.add(best_match_id)
            else:
                players[next_player_id] = {
                    'pos': hand_pos, 'move': None, 
                    'color': PLAYER_COLORS[next_player_id % len(PLAYER_COLORS)]
                }
                matched_player_ids.add(next_player_id)
                next_player_id += 1

    lost_players = [pid for pid in players if pid not in matched_player_ids]
    for pid in lost_players:
        del players[pid]

    for pid, pdata in players.items():
        pos = pdata['pos']
        color = pdata['color']
        move_text = pdata['move'] if pdata['move'] else "..."
        
        cv2.putText(frame, f"P{pid}", (pos[0]-20, pos[1]-50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        if GAME_STATE == "RESULTS":
            if pdata['move'] == winner_move:
                cv2.circle(frame, pos, 60, (0, 255, 0), 4)
            if pdata['move'] == loser_move:
                cv2.line(frame, (pos[0]-30, pos[1]-30), (pos[0]+30, pos[1]+30), (0, 0, 255), 4)
        
        mp_drawing.draw_landmarks(frame, current_hands.get(pos)['landmarks'], mp_hands.HAND_CONNECTIONS)

    status_text = ""
    if GAME_STATE == "WAITING":
        status_text = f"Waiting for at least 2 players... ({len(players)} detected)"
    elif GAME_STATE == "READY":
        status_text = f"Ready in {int(2-(current_time-state_timer))}"
    elif GAME_STATE == "CAPTURE":
        status_text = "MAKE YOUR MOVE!"
    elif GAME_STATE == "RESULTS":
        status_text = result_text

    cv2.putText(frame, status_text, (20, 50), cv2.FONT_HERSHEY_TRIPLEX, 1.5, (0, 255, 255), 2)
    
    cv2.imshow("Multiplayer Rock-Paper-Scissors", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()