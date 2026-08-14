import numpy as np

def normalize_landmarks(landmarks):
    # landmarks: (21,3) array from MediaPipe (x,y,z)
    pts = np.array(landmarks, dtype=np.float32)
    wrist = pts[0].copy()
    pts -= wrist  # translate wrist to origin
    scale = np.linalg.norm(pts[9])  # middle finger MCP as scale ref
    if scale < 1e-6:
        scale = 1.0
    pts /= scale

    # engineered fingertip-distance features (helps separate pinch/fist/palm)
    thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip = pts[4], pts[8], pts[12], pts[16], pts[20]
    extra = np.array([
        np.linalg.norm(thumb_tip - index_tip),   # key pinch signal
        np.linalg.norm(thumb_tip - middle_tip),
        np.linalg.norm(index_tip - pts[5]),       # index tip to its own MCP (curl amount)
        np.linalg.norm(middle_tip - pts[9]),
        np.linalg.norm(ring_tip - pts[13]),
        np.linalg.norm(pinky_tip - pts[17]),
    ], dtype=np.float32)

    return np.concatenate([pts.flatten(), extra])  # 63 + 6 = 69-dim