# Fake NeuroSight sender, for testing the FreeCAD side without the webcam.
# Close the Rust app first (both use UDP port 5005), tick "Live from NeuroSight" in FreeCAD, then:
#     python fake_neurosight.py
# A subject walks in from 3.5 m to 0.6 m, swaying, then acts out every gesture for 4 s each:
#     happiness, sadness, anger, fear, surprise, disgust, contempt, nod, shake, neutral
import json, math, socket, time

GESTURES = ["happiness", "sadness", "anger", "fear", "surprise", "disgust", "contempt",
            "nod", "shake", "neutral"]
WALK_S = 20.0                      # walk-in time
HOLD_S = 4.0                       # per gesture: longest signal 1.2 s + 2 s rest = 3.2 s < 4 s
CYCLE_S = WALK_S + HOLD_S * len(GESTURES)

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
t0 = time.time()
last = None
while True:
    t = time.time() - t0
    s = t % CYCLE_S
    if s < WALK_S:                 # walk in from 3.5 m to 0.6 m, swaying
        d = 3.5 - (2.9 * s / WALK_S)
        bearing = 40.0 * math.sin(0.5 * s) * (d / 3.5)
        gesture = "neutral"
    else:                          # then 4 s per gesture
        d, bearing = 0.6, 0.0
        gesture = GESTURES[int((s - WALK_S) // HOLD_S)]
    if gesture != last:
        print("%6.1f s  %s" % (s, gesture))
        last = gesture
    pkt = {"t": round(t, 3), "seen": True, "bearing": round(bearing, 1), "dist": round(d, 2),
           "facing": True, "view": "near" if d < 1.5 else "far", "gesture": gesture}
    sock.sendto(json.dumps(pkt).encode(), ("127.0.0.1", 5005))
    time.sleep(1 / 30)
