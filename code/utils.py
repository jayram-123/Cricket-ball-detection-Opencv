import cv2

def draw_ball(frame, bbox):
    x, y, w, h = bbox
    cx = int(x + w / 2)
    cy = int(y + h / 2)
    r  = int(max(w, h) / 2)

    cv2.circle(frame, (cx, cy), r, (0, 255, 0), 2)


def draw_frame_number(frame, frame_id):
    cv2.putText(
        frame,
        f"Frame: {frame_id}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )
