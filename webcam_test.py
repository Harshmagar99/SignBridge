"""Guided physical webcam check. No images or landmarks are written to disk."""
from contextlib import closing
from time import perf_counter
from collections import Counter
import cv2
import joblib
import numpy as np
from src.camera import frames
from src.core import MODEL, Gate, normalize, probabilities


def main():
    model, _ = joblib.load(MODEL)
    gate = Gate()
    steps = [("Get ready - show one hand", 4),
             ("L - thumb out, index up", 6), ("Lower hand", 2),
             ("A - fist, thumb alongside", 6), ("Lower hand", 2),
             ("B - fingers together, thumb across palm", 6)]
    latencies = []
    began = None
    try:
        with closing(frames(0)) as stream:
            for prompt, seconds in steps:
                votes, accepted, scores = Counter(), [], []
                count = 0
                start = None
                for rgb, hand, t in stream:
                    if start is None:
                        start = perf_counter()
                    if began is None:
                        began = start
                        print("Camera opened", rgb.shape, flush=True)
                    count += 1
                    label, score = None, 0.
                    if hand is not None:
                        p = probabilities(model, normalize(hand))
                        label, score = str(model.classes_[p.argmax()]), float(p.max())
                        votes[label] += 1
                        scores.append(score)
                    now = perf_counter()
                    token = gate.update(label, score, now)
                    if token:
                        accepted.append(token)
                    latencies.append((now-t)*1000)
                    left = seconds - (now-start)
                    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    cv2.rectangle(img,(0,0),(img.shape[1],68),(25,24,20),-1)
                    for i, line in enumerate([f"{prompt}   {max(0,left):.0f}s",
                            f"Guess: {label or '-'} {score:.0%}    Accepted: {','.join(accepted) or '-'}    Esc: stop"]):
                        cv2.putText(img,line,(10,26+i*30),cv2.FONT_HERSHEY_SIMPLEX,.62,(160,250,210),2)
                    cv2.imshow("SignBridge webcam check", img)
                    if cv2.waitKey(1) & 255 == 27 or cv2.getWindowProperty("SignBridge webcam check", cv2.WND_PROP_VISIBLE) < 1:
                        print("Stopped early")
                        return
                    if left <= 0:
                        break
                print(prompt, "hand frames",len(scores),"/",count,"top guesses",votes.most_common(3),
                      "above threshold",sum(x>=.85 for x in scores),"accepted",accepted,flush=True)
    finally:
        cv2.destroyAllWindows()
        if latencies:
            print("Frames",len(latencies),"FPS",round(len(latencies)/(perf_counter()-began),1),
                  "median capture + inference ms",round(np.median(latencies),1))


if __name__ == "__main__":
    main()
