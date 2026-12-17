import sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parent.parent
A = ROOT / "hlddz_assets"; A.mkdir(exist_ok=True)
def ld(n): return cv2.imdecode(np.fromfile(str(ROOT / f'_dev/frames/rec2/{n:05d}.jpg'), dtype=np.uint8), 1)
def save(name, img): cv2.imencode('.png', img)[1].tofile(str(A / name))

# clock: left clock of frame 1774, face centre (366,370); keep ring + bells, drop the changing digits
im = ld(1774)
cx, cy = 366, 370
x1, y1, x2, y2 = cx - 62, cy - 85, cx + 62, cy + 72
tpl = im[y1:y2, x1:x2].copy()
hsv = cv2.cvtColor(tpl, cv2.COLOR_BGR2HSV)
h, w = tpl.shape[:2]
yy, xx = np.mgrid[0:h, 0:w]
r = np.sqrt((xx - (cx - x1)) ** 2 + (yy - (cy - y1)) ** 2)
orange = (hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 30) & (hsv[:, :, 1] >= 170) & (hsv[:, :, 2] >= 170)
silver = (hsv[:, :, 1] <= 60) & (hsv[:, :, 2] >= 120) & (yy < (cy - y1) - 30)
mask = ((orange & (r >= 30) & (r <= 52)) | silver).astype(np.uint8) * 255
save('clock.png', tpl); save('clock_mask.png', mask)
print('clock', tpl.shape, int(mask.mean() / 2.55), '% masked in')

# pass text "不出": right seat of frame 1306, bbox (1450,323)-(1602,392)
im = ld(1306)
x1, y1, x2, y2 = 1444, 317, 1608, 398
tpl = im[y1:y2, x1:x2].copy()
hsv = cv2.cvtColor(tpl, cv2.COLOR_BGR2HSV)
blue = (hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 110)
outline = (hsv[:, :, 1] <= 50) & (hsv[:, :, 2] >= 215)
m = (blue | outline).astype(np.uint8) * 255
m = cv2.dilate(m, np.ones((3, 3), np.uint8))
save('pass.png', tpl); save('pass_mask.png', m)
print('pass', tpl.shape, int(m.mean() / 2.55), '% masked in')

# my-seat clock is drawn ~1.2x bigger: frame 1358, face centre (861,583)
im = ld(1358)
cx, cy = 861, 583
x1, y1, x2, y2 = cx - 74, cy - 100, cx + 74, cy + 84
tpl = im[y1:y2, x1:x2].copy()
hsv = cv2.cvtColor(tpl, cv2.COLOR_BGR2HSV)
h, w = tpl.shape[:2]
yy, xx = np.mgrid[0:h, 0:w]
r = np.sqrt((xx - (cx - x1)) ** 2 + (yy - (cy - y1)) ** 2)
orange = (hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 30) & (hsv[:, :, 1] >= 170) & (hsv[:, :, 2] >= 170)
silver = (hsv[:, :, 1] <= 60) & (hsv[:, :, 2] >= 120) & (yy < (cy - y1) - 36) & (r <= 100)
mask = ((orange & (r >= 36) & (r <= 62)) | silver).astype(np.uint8) * 255
save('clock_me.png', tpl); save('clock_me_mask.png', mask)
print('clock_me', tpl.shape, int(mask.mean() / 2.55), '% masked in')
