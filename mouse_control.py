import cv2
import mediapipe as mp
import pyautogui
import math
import time

SCREEN_W, SCREEN_H = pyautogui.size()
PIXEL_TO_CM_RATIO = 0.02
PINCH_THRESHOLD_CM = 1.0
EMA_ALPHA = 0.25
CLICK_COOLDOWN = 0.05
AOI_MARGIN = 0.08
MOVE_INTERVAL = 0.02

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

smooth_x, smooth_y = SCREEN_W / 2, SCREEN_H / 2
last_move_time = 0
last_click_time = 0
clicked = False
first_hand_detected = False
pyautogui.FAILSAFE = False

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0].landmark
        wrist = hand_landmarks[0]
        thumb_tip = hand_landmarks[4]
        index_tip = hand_landmarks[8]

        wx, wy = int(wrist.x * w), int(wrist.y * h)
        tx, ty = int(thumb_tip.x * w), int(thumb_tip.y * h)
        ix, iy = int(index_tip.x * w), int(index_tip.y * h)

        if not first_hand_detected:
            smooth_x = SCREEN_W * wrist.x
            smooth_y = SCREEN_H * wrist.y
            first_hand_detected = True

        denom = (1.0 - 2.0 * AOI_MARGIN)
        cam_x_rel = (wrist.x - AOI_MARGIN) / denom
        cam_y_rel = (wrist.y - AOI_MARGIN) / denom
        cam_x_rel = max(0.0, min(1.0, cam_x_rel))
        cam_y_rel = max(0.0, min(1.0, cam_y_rel))

        target_x = SCREEN_W * cam_x_rel
        target_y = SCREEN_H * cam_y_rel

        smooth_x = EMA_ALPHA * smooth_x + (1 - EMA_ALPHA) * target_x
        smooth_y = EMA_ALPHA * smooth_y + (1 - EMA_ALPHA) * target_y

        current_time = time.time()
        if current_time - last_move_time > MOVE_INTERVAL:
            pyautogui.moveTo(smooth_x, smooth_y, duration=0)
            last_move_time = current_time

        pixel_distance = math.hypot(ix - tx, iy - ty)
        distance_cm = pixel_distance * PIXEL_TO_CM_RATIO

        if distance_cm < PINCH_THRESHOLD_CM:
            if not clicked and (current_time - last_click_time > CLICK_COOLDOWN):
                pyautogui.click()
                last_click_time = current_time
                clicked = True
        else:
            clicked = False

    cv2.imshow("Hand Mouse Control", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
