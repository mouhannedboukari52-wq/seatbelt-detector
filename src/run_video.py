import sys, cv2
from collections import deque, Counter
from ultralytics import YOLO

MODEL = "models/seatbelt_v1.pt"
HI, LO, WS_MIN = 0.5, 0.2, 0.5

def decide(r):
    belt = max([float(b.conf) for b in r.boxes if int(b.cls) == 1], default=0.0)
    ws   = max([float(b.conf) for b in r.boxes if int(b.cls) == 2], default=0.0)
    if belt >= HI:
        return "seatbelt"
    if ws < WS_MIN:
        return "uncertain"
    if belt < LO:
        return "no_seatbelt"
    return "uncertain"

model = YOLO(MODEL)
src = sys.argv[1] if len(sys.argv) > 1 else "0"
cap = cv2.VideoCapture(0 if src == "0" else src)
history = deque(maxlen=10)
colors = {"seatbelt": (0, 200, 0), "no_seatbelt": (0, 0, 255), "uncertain": (0, 200, 255)}

while True:
    ok, frame = cap.read()
    if not ok:
        break
    r = model.predict(frame, imgsz=960, conf=0.05, verbose=False)[0]
    history.append(decide(r))
    label = Counter(history).most_common(1)[0][0]
    cv2.rectangle(frame, (0, 0), (360, 50), (0, 0, 0), -1)
    cv2.putText(frame, label, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, colors[label], 3)
    cv2.imshow("seatbelt", frame)
    if cv2.waitKey(1) == 27:      # Esc to quit
        break
cap.release()
cv2.destroyAllWindows()
