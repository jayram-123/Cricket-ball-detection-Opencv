import cv2
import numpy as np

tracker = cv2.TrackerCSRT_create()
tracking = False
bbox = None

def detect_ball(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # white cricket ball range
    lower = np.array([0, 0, 180])
    upper = np.array([180, 80, 255])
    mask = cv2.inRange(hsv, lower, upper)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)

        if 30 < area < 500:
            x, y, w, h = cv2.boundingRect(c)
            return True, (x, y, w, h)

    return False, None


def track_ball(frame):
    global tracker, tracking, bbox

    detected, bbox_new = detect_ball(frame)

    if detected:
        tracker = cv2.TrackerCSRT_create()
        tracker.init(frame, bbox_new)
        tracking = True
        bbox = bbox_new

    elif tracking:
        success, bbox = tracker.update(frame)
        if not success:
            tracking = False
            return None

    return bbox
