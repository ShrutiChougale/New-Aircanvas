import cv2
import numpy as np
import mediapipe as mp
from collections import deque

# ================= INITIAL SETUP =================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

canvas_width = 640
canvas_height = 480
BUTTON_HEIGHT = 65

paintWindow = np.ones((canvas_height, canvas_width, 3), dtype=np.uint8) * 255

bpoints = [deque(maxlen=1024)]
gpoints = [deque(maxlen=1024)]
rpoints = [deque(maxlen=1024)]
ypoints = [deque(maxlen=1024)]

blue_index = green_index = red_index = yellow_index = 0

colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)]
colorIndex = 0

drawing = False  # 🔑 IMPORTANT FLAG

# ================= DRAW BUTTONS =================
def draw_buttons(img):
    cv2.rectangle(img, (0, 0), (100, BUTTON_HEIGHT), (0, 0, 0), 2)
    cv2.putText(img, "CLEAR", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    cv2.rectangle(img, (110, 0), (210, BUTTON_HEIGHT), (255, 0, 0), 2)
    cv2.putText(img, "BLUE", (130, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.rectangle(img, (220, 0), (320, BUTTON_HEIGHT), (0, 255, 0), 2)
    cv2.putText(img, "GREEN", (235, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.rectangle(img, (330, 0), (430, BUTTON_HEIGHT), (0, 0, 255), 2)
    cv2.putText(img, "RED", (360, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.rectangle(img, (440, 0), (640, BUTTON_HEIGHT), (0, 255, 255), 2)
    cv2.putText(img, "YELLOW", (470, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)


# ================= CAMERA =================
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    draw_buttons(frame)

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        lm = hand.landmark

        x = int(lm[8].x * canvas_width)
        y = int(lm[8].y * canvas_height)

        index_up = lm[8].y < lm[6].y
        middle_up = lm[12].y < lm[10].y

        # ================= COLOR SELECTION =================
        if index_up and middle_up:
            drawing = False  # ⛔ stop drawing
            if y <= BUTTON_HEIGHT:
                if 0 < x < 100:
                    paintWindow[:] = 255
                    bpoints = [deque(maxlen=1024)]
                    gpoints = [deque(maxlen=1024)]
                    rpoints = [deque(maxlen=1024)]
                    ypoints = [deque(maxlen=1024)]
                    blue_index = green_index = red_index = yellow_index = 0

                elif 110 < x < 210:
                    colorIndex = 0
                elif 220 < x < 320:
                    colorIndex = 1
                elif 330 < x < 430:
                    colorIndex = 2
                elif 440 < x < 640:
                    colorIndex = 3

            cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)

        # ================= DRAWING =================
        elif index_up and not middle_up:
            if not drawing:
                # 🆕 start NEW stroke
                bpoints.append(deque(maxlen=1024))
                gpoints.append(deque(maxlen=1024))
                rpoints.append(deque(maxlen=1024))
                ypoints.append(deque(maxlen=1024))
                blue_index += 1
                green_index += 1
                red_index += 1
                yellow_index += 1
                drawing = True

            if y > BUTTON_HEIGHT:
                draw_y = y - BUTTON_HEIGHT
                if colorIndex == 0:
                    bpoints[blue_index].appendleft((x, draw_y))
                elif colorIndex == 1:
                    gpoints[green_index].appendleft((x, draw_y))
                elif colorIndex == 2:
                    rpoints[red_index].appendleft((x, draw_y))
                elif colorIndex == 3:
                    ypoints[yellow_index].appendleft((x, draw_y))

        else:
            drawing = False  # ✋ finger lifted → stop stroke

        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    # ================= DRAW ON CANVAS =================
    for i in range(len(bpoints)):
        for j in range(1, len(bpoints[i])):
            cv2.line(paintWindow, bpoints[i][j-1], bpoints[i][j], colors[0], 4)

    for i in range(len(gpoints)):
        for j in range(1, len(gpoints[i])):
            cv2.line(paintWindow, gpoints[i][j-1], gpoints[i][j], colors[1], 4)

    for i in range(len(rpoints)):
        for j in range(1, len(rpoints[i])):
            cv2.line(paintWindow, rpoints[i][j-1], rpoints[i][j], colors[2], 4)

    for i in range(len(ypoints)):
        for j in range(1, len(ypoints[i])):
            cv2.line(paintWindow, ypoints[i][j-1], ypoints[i][j], colors[3], 4)

    cv2.imshow("Output", frame)
    cv2.imshow("Paint", paintWindow)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

