"""MODULE 1 - CNN: pretrained YOLOv8n + ByteTrack vehicle detection and counting (no training).
'current' = vehicles visible now | 'unique' = distinct track IDs | 'line_crossings' = IDs crossing a virtual line."""
import os, json, base64, shutil, subprocess, urllib.request
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np, pandas as pd, cv2
from config import CONFIG, OUT

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}      # COCO ids
PLURAL = {"car": "cars", "motorcycle": "motorcycles", "bus": "buses", "truck": "trucks"}
COLORS = {"car": (0, 200, 0), "motorcycle": (255, 160, 0), "bus": (0, 0, 255), "truck": (200, 0, 200)}
VIDEO_URLS = ["https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4",
              "https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4"]


def video_ok(p):
    c = cv2.VideoCapture(str(p)); ok = c.isOpened() and int(c.get(cv2.CAP_PROP_FRAME_COUNT)) > 0; c.release(); return ok


def get_video(path="traffic_video.mp4"):
    """Use existing file, else try to download a sample video, else ask for a manual upload (Colab)."""
    if Path(path).exists() and video_ok(path):
        return path
    for u in VIDEO_URLS:
        try:
            urllib.request.urlretrieve(u, path)
            if video_ok(path): print("Downloaded", u); return path
        except Exception as e:
            print("download failed:", u, repr(e)[:120])
    print(">>> Please upload a SHORT traffic video (mp4, 10-60 s, fixed camera) now.")
    from google.colab import files
    up = files.upload(); os.replace(next(iter(up)), path)
    return path


def get_yolo():
    from ultralytics import YOLO
    return YOLO("yolov8n.pt")            # pretrained weights, auto-downloaded


def process_video(video_path, tag="video", model=None, max_seconds=None, conf=None, line_frac=None):
    max_seconds = max_seconds or CONFIG["MAX_VIDEO_SECONDS"]
    conf = conf or CONFIG["CONF"]; line_frac = line_frac or CONFIG["COUNT_LINE_FRAC"]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    Wd, Ht = int(cap.get(3)), int(cap.get(4)); n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    max_frames = min(n_total, int(max_seconds * fps)) if n_total > 0 else int(max_seconds * fps)
    line_y = int(Ht * line_frac)
    model = model or get_yolo()           # fresh model => fresh tracker state per video

    raw_path, final_path = OUT / f"{tag}_raw.mp4", OUT / f"{tag}_detected.mp4"
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (Wd, Ht))
    stream = model.track(source=str(video_path), tracker="bytetrack.yaml", classes=list(VEHICLE_CLASSES),
                         conf=conf, persist=True, stream=True, verbose=False)

    votes, last_cy, crossed, rows = defaultdict(Counter), {}, set(), []
    for f, r in enumerate(stream):
        if f >= max_frames: break
        frame = r.orig_img.copy(); cnt = Counter(); b = r.boxes
        if b is not None and len(b) > 0:
            xyxy = b.xyxy.cpu().numpy(); cls = b.cls.cpu().numpy().astype(int)
            ids = b.id.cpu().numpy().astype(int) if b.id is not None else -np.ones(len(cls), int)
            for (x1, y1, x2, y2), c, tid in zip(xyxy, cls, ids):
                name = VEHICLE_CLASSES.get(int(c))
                if name is None: continue
                cnt[name] += 1; cy = (y1 + y2) / 2
                if tid >= 0:                                   # only tracked boxes feed unique/crossing counts
                    votes[tid][name] += 1
                    if tid in last_cy and (last_cy[tid] - line_y) * (cy - line_y) < 0: crossed.add(tid)
                    last_cy[tid] = cy
                label = f"{name} #{tid}" if tid >= 0 else name
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), COLORS[name], 2)
                cv2.putText(frame, label, (int(x1), max(15, int(y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[name], 2)
        cv2.line(frame, (0, line_y), (Wd, line_y), (0, 255, 255), 2)
        cv2.putText(frame, f"in frame: {sum(cnt.values())} | unique: {len(votes)} | crossed: {len(crossed)}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(frame)
        rows.append({"frame": f, "time_s": round(f / fps, 3), "current_vehicles": sum(cnt.values()),
                     **{PLURAL[n]: cnt[n] for n in PLURAL}, "unique_so_far": len(votes), "crossings_so_far": len(crossed)})
    writer.release()
    if not rows: raise RuntimeError("no frames were processed")

    video_out = raw_path
    if shutil.which("ffmpeg"):            # H.264 so the video plays in browsers / Colab
        res = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_path), "-vcodec", "libx264",
                              "-pix_fmt", "yuv420p", str(final_path)])
        if res.returncode == 0 and final_path.exists(): video_out = final_path
    df = pd.DataFrame(rows); df.to_csv(OUT / f"{tag}_frame_counts.csv", index=False)

    final_cls = {tid: v.most_common(1)[0][0] for tid, v in votes.items()}      # class = majority vote per ID
    uniq = Counter(final_cls.values()); crs = Counter(final_cls[t] for t in crossed)
    tail = df.tail(max(1, int(3 * fps)))                                       # "current" = last 3 s of the clip
    cur = {PLURAL[n]: int(round(tail[PLURAL[n]].median())) for n in PLURAL}
    summary = {"current_vehicles": int(sum(cur.values())), **cur,
               "unique_vehicles": len(votes), "unique_by_class": {PLURAL[n]: uniq[n] for n in PLURAL},
               "line_crossings": len(crossed), "crossings_by_class": {PLURAL[n]: crs[n] for n in PLURAL},
               "avg_vehicles_per_frame": round(float(df.current_vehicles.mean()), 2),
               "peak_vehicles_in_frame": int(df.current_vehicles.max()),
               "duration_s": round(len(df) / fps, 2), "frames_processed": len(df), "fps": round(fps, 2),
               "annotated_video": str(video_out), "frame_csv": str(OUT / f"{tag}_frame_counts.csv")}
    flat = {k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in summary.items()}
    pd.DataFrame([flat]).to_csv(OUT / f"{tag}_summary.csv", index=False)
    return summary


_CACHE = {}
def run_cnn(video_path):
    """Cached wrapper used by the integration module."""
    key = str(video_path)
    if key not in _CACHE: _CACHE[key] = process_video(video_path, tag=Path(video_path).stem)
    return _CACHE[key]


def show_video(path, width=720):
    from IPython.display import HTML, display
    if Path(path).stat().st_size > 25e6:
        print("video is large - download it from the Files panel instead:", path); return
    data = base64.b64encode(open(path, "rb").read()).decode()
    display(HTML(f'<video width="{width}" controls><source src="data:video/mp4;base64,{data}" type="video/mp4"></video>'))


if __name__ == "__main__":
    vp = get_video()
    out = run_cnn(vp)
    print(json.dumps(out, indent=2))
    try: show_video(out["annotated_video"])
    except Exception: print("open", out["annotated_video"], "from the Files panel")
    assert out["unique_vehicles"] > 0, "YOLO found no vehicles - check the video / lower CONFIG['CONF']"
