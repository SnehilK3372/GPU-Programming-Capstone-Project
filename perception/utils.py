import csv
import os

import cv2


def draw_tracks(img, tracks, color=(0, 255, 0)):
    """tracks: [(track_id, box xyxy, label, score)] on the host."""
    out = img.copy()
    for tid, box, label, score in tracks:
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f"ID:{tid} L:{label} S:{score:.2f}", (x1, max(10, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return out


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_detections_csv(path, rows):
    # rows: frame, track_id, class, x1, y1, x2, y2, score
    ensure_dir(os.path.dirname(path) or '.')
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'track_id', 'class', 'x1', 'y1', 'x2', 'y2', 'score'])
        writer.writerows(rows)
