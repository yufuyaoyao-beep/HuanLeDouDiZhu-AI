import sys
import cv2, numpy as np
d = np.load(sys.argv[1])
lab = d['labels']; thumbs = d['thumbs']
clusters = [int(c) for c in sys.argv[2].split(',')] if len(sys.argv) > 2 and sys.argv[2] else sorted(set(lab.tolist()))
per = int(sys.argv[3]) if len(sys.argv) > 3 else 24
out = sys.argv[4] if len(sys.argv) > 4 else '_dev/summary.jpg'
rng = np.random.default_rng(1)
rows = []
for c in clusters:
    idx = np.nonzero(lab == c)[0]
    pick = idx if len(idx) <= per else rng.choice(idx, per, replace=False)
    row = np.full((46, 60 + per * 46, 3), 50, np.uint8)
    cv2.putText(row, str(c), (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    for n, i in enumerate(pick):
        row[1:45, 60 + n * 46:60 + n * 46 + 44] = thumbs[i]
    rows.append(row)
img = np.vstack(rows)
cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(out)
print(img.shape)
