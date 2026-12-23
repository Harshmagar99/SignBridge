from time import perf_counter
import cv2
import mediapipe as mp
import numpy as np


def frames(index):
    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    try:
        if not camera.isOpened():
            camera.release()
            camera = cv2.VideoCapture(index)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        hands = mp.solutions.hands
        with hands.Hands(max_num_hands=1, model_complexity=0,
                         min_detection_confidence=.65) as tracker:
            while True:
                start = perf_counter()
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Camera unavailable. Close other camera apps or change camera number.")
                image = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
                result = tracker.process(image)
                points = None
                if result.multi_hand_landmarks:
                    hand = result.multi_hand_landmarks[0]
                    points = np.array([[p.x, p.y, p.z] for p in hand.landmark])
                    mp.solutions.drawing_utils.draw_landmarks(
                        image, hand, hands.HAND_CONNECTIONS,
                        mp.solutions.drawing_utils.DrawingSpec((60, 255, 190), 2, 3),
                        mp.solutions.drawing_utils.DrawingSpec((255, 255, 255), 2, 2))
                yield image, points, start
    finally:
        camera.release()
