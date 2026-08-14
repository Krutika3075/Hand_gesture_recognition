"""
Usage: python collect_data.py <label> <mode> <session_tag>
  label: gesture name e.g. thumbs_up, palm, fist, pinch, swipe_left, swipe_right, wave, no_gesture
  mode: static | dynamic
  session_tag: e.g. lighting1_userA

Static: press SPACE to capture one frame's landmarks as one sample.
Dynamic: press 'r' to start/stop recording a WINDOW-length sequence.

Saves to data/<mode>/<label>/<session_tag>_<timestamp>.npy
"""
import cv2, mediapipe as mp, numpy as np, os, sys, time
from utils import normalize_landmarks

WINDOW = 20  # frames per dynamic sequence

def main():
    label, mode, tag = sys.argv[1], sys.argv[2], sys.argv[3]
    out_dir = os.path.join("data", mode, label)
    os.makedirs(out_dir, exist_ok=True)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6)
    cap = cv2.VideoCapture(0)

    recording = False
    buffer = []
    count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        lm_vec = None
        if res.multi_hand_landmarks:
            hand = res.multi_hand_landmarks[0]
            pts = [[p.x, p.y, p.z] for p in hand.landmark]
            lm_vec = normalize_landmarks(pts)
            mp.solutions.drawing_utils.draw_landmarks(
                frame, hand, mp_hands.HAND_CONNECTIONS)

        cv2.putText(frame, f"{label} | {mode} | saved:{count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if mode == "dynamic":
            cv2.putText(frame, f"REC:{recording} buf:{len(buffer)}/{WINDOW}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("collect", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        if mode == "static":
            if key == ord(' ') and lm_vec is not None:
                fname = os.path.join(out_dir, f"{tag}_{int(time.time()*1000)}.npy")
                np.save(fname, lm_vec)
                count += 1

        elif mode == "dynamic":
            if key == ord('r'):
                recording = not recording
                if not recording:
                    buffer = []
            if recording and lm_vec is not None:
                buffer.append(lm_vec)
                if len(buffer) == WINDOW:
                    seq = np.stack(buffer)  # (WINDOW, 63)
                    fname = os.path.join(out_dir, f"{tag}_{int(time.time()*1000)}.npy")
                    np.save(fname, seq)
                    count += 1
                    buffer = []
                    recording = False

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
