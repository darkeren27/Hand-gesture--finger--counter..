"""
Hand Gesture Finger Counter — OpenCV Only
==========================================
NO mediapipe needed. Works on Mac, Windows, Linux.
Requirements: pip install opencv-python
Run: python hand_gesture_counter.py
Press 'q' to quit.
"""

import cv2
import numpy as np
import math


# ── Colour theme ─────────────────────────────────────────────────────────────
GREEN  = (0, 255, 120)
YELLOW = (0, 220, 255)
WHITE  = (255, 255, 255)
BLACK  = (0,   0,   0)
CYAN   = (255, 220, 0)
RED    = (60,  60, 255)

NUMBER_WORDS = {
    0: "ZERO", 1: "ONE", 2: "TWO",
    3: "THREE", 4: "FOUR", 5: "FIVE"
}


# ─────────────────────────────────────────────────────────────────────────────
#  SKIN DETECTION
# ─────────────────────────────────────────────────────────────────────────────
def get_skin_mask(frame):
    """
    Detect skin using two colour spaces (YCrCb + HSV) combined.
    Works for most skin tones under normal indoor lighting.
    """
    # YCrCb range for skin
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    lower_y = np.array([0,  133, 77],  dtype=np.uint8)
    upper_y = np.array([255, 173, 127], dtype=np.uint8)
    mask_y  = cv2.inRange(ycrcb, lower_y, upper_y)

    # HSV range for skin
    hsv    = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_h = np.array([0,  20, 70],  dtype=np.uint8)
    upper_h = np.array([20, 255, 255], dtype=np.uint8)
    mask_h  = cv2.inRange(hsv, lower_h, upper_h)

    # Combine both masks
    mask = cv2.bitwise_and(mask_y, mask_h)

    # Clean up noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=2)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask   = cv2.GaussianBlur(mask, (5, 5), 0)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    return mask


# ─────────────────────────────────────────────────────────────────────────────
#  FINGER COUNTING  (convexity defects method)
# ─────────────────────────────────────────────────────────────────────────────
def count_fingers(contour):
    """
    Count raised fingers using convex hull + convexity defects.
    Returns finger count (0-5).
    """
    if contour is None or len(contour) < 5:
        return 0

    # Convex hull (for drawing) and hull indices (for defects)
    hull_pts = cv2.convexHull(contour)
    hull_idx = cv2.convexHull(contour, returnPoints=False)

    if hull_idx is None or len(hull_idx) < 3:
        return 0

    try:
        defects = cv2.convexityDefects(contour, hull_idx)
    except cv2.error:
        return 0

    if defects is None:
        return 0

    # Bounding rect for scale-aware thresholding
    _, _, w, h   = cv2.boundingRect(contour)
    ref_dist     = max(w, h)          # use hand size as reference

    finger_count = 0

    for i in range(defects.shape[0]):
        s, e, f, d = defects[i, 0]

        start  = tuple(contour[s][0])
        end    = tuple(contour[e][0])
        far    = tuple(contour[f][0])
        depth  = d / 256.0            # convert to pixels

        # Only count deep-enough defects (filters out small noise)
        if depth < ref_dist * 0.15:
            continue

        # Angle at the defect point using cosine rule
        a = math.dist(start, end)
        b = math.dist(far,   start)
        c = math.dist(far,   end)

        if b * c == 0:
            continue

        angle = math.acos((b**2 + c**2 - a**2) / (2 * b * c + 1e-6))
        angle_deg = math.degrees(angle)

        # Finger gaps have angles < 90°
        if angle_deg < 90:
            finger_count += 1

    # defects between N fingers = N-1, so add 1; clamp to [0,5]
    if finger_count > 0:
        finger_count += 1

    return min(finger_count, 5)


# ─────────────────────────────────────────────────────────────────────────────
#  DRAWING HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def draw_ui(frame, finger_count):
    h, w = frame.shape[:2]

    # ── Top header bar ───────────────────────────────────────────────────────
    cv2.rectangle(frame, (0, 0), (w, 45), (15, 15, 15), -1)
    cv2.putText(frame,
                "Hand Gesture Finger Counter  |  Press Q to quit",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (160, 160, 160), 1)

    # ── Big number box (top-right) ───────────────────────────────────────────
    bx, by = w - 230, 55
    word   = NUMBER_WORDS.get(finger_count, "")

    cv2.rectangle(frame, (bx - 10, by),     (bx + 210, by + 130), BLACK,  -1)
    cv2.rectangle(frame, (bx - 10, by),     (bx + 210, by + 130), GREEN,   3)

    # Giant number
    cv2.putText(frame, str(finger_count),
                (bx + 60, by + 100),
                cv2.FONT_HERSHEY_DUPLEX, 3.5, GREEN, 6)

    # Word label
    cv2.putText(frame, word,
                (bx + 15, by + 125),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 2)

    # ── Finger dots indicator (bottom) ──────────────────────────────────────
    dot_y  = h - 30
    dot_cx = w // 2 - 100
    for i in range(5):
        colour = GREEN if i < finger_count else (60, 60, 60)
        cv2.circle(frame, (dot_cx + i * 50, dot_y), 16, colour, -1)
        cv2.putText(frame, str(i + 1),
                    (dot_cx + i * 50 - 8, dot_y + 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, BLACK, 2)


def draw_hand_overlay(frame, contour, hull_pts):
    """Draw contour and convex hull on the frame."""
    cv2.drawContours(frame, [contour],   -1, (0, 180, 255), 2)
    cv2.drawContours(frame, [hull_pts],  -1, GREEN,          2)


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("❌  Cannot open webcam.")
        return

    print("✅  Camera ready!  Show your hand to the camera.")
    print("    Good lighting helps a lot.")
    print("    Press Q to quit.\n")

    # Smoothing: keep last N counts to reduce flicker
    SMOOTH_N     = 6
    count_buffer = [0] * SMOOTH_N
    buf_idx      = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)   # mirror view

        # ── Skin mask ────────────────────────────────────────────────────────
        mask  = get_skin_mask(frame)

        # ── Find largest contour (= hand) ────────────────────────────────────
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        finger_count = 0
        hand_found   = False

        if contours:
            largest = max(contours, key=cv2.contourArea)
            area    = cv2.contourArea(largest)

            # Only process if contour is big enough to be a hand
            if area > 8000:
                hand_found  = True
                hull_pts    = cv2.convexHull(largest)
                finger_count = count_fingers(largest)

                draw_hand_overlay(frame, largest, hull_pts)

                # Label at wrist area
                x, y, w2, h2 = cv2.boundingRect(largest)
                cv2.rectangle(frame, (x, y), (x + w2, y + h2),
                              (80, 80, 80), 1)

        # ── Smooth the count ─────────────────────────────────────────────────
        count_buffer[buf_idx] = finger_count
        buf_idx = (buf_idx + 1) % SMOOTH_N
        smooth_count = max(set(count_buffer), key=count_buffer.count)

        # ── Draw UI ───────────────────────────────────────────────────────────
        draw_ui(frame, smooth_count)

        if not hand_found:
            h_f = frame.shape[0]
            cv2.putText(frame,
                        "No hand detected — move closer / improve lighting",
                        (20, h_f // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, YELLOW, 2)

        # ── Show mask in corner (debug) ───────────────────────────────────────
        small_mask = cv2.resize(mask, (200, 120))
        small_mask_bgr = cv2.cvtColor(small_mask, cv2.COLOR_GRAY2BGR)
        frame[50:170, 0:200] = small_mask_bgr
        cv2.putText(frame, "Skin mask", (5, 185),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        cv2.imshow("Hand Gesture Finger Counter", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("👋  Bye!")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
