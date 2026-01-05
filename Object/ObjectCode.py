from flask import Flask, render_template, Response, request, send_file
from ultralytics import YOLO
import cv2, os, numpy as np, csv

app = Flask(__name__)

MODEL_PATH = "static/models/yolov8n.pt"
model = YOLO(MODEL_PATH)

TEMP_FOLDER = "static/temp"
os.makedirs(TEMP_FOLDER, exist_ok=True)

# ---------------- رنگ ثابت ----------------
COLORS = {
    "airplane": (0,0,255),
    "drone": (255,0,0),
    "bird": (0,255,0),
    "person": (255,255,0),
    "child": (0,255,255),
    "car": (255,165,0),
    "dog": (128,0,128),
    "cat": (0,128,128),
    "train": (128,128,0),
    "boat": (0,0,128),
    "bicycle": (128,0,0),
    "motorcycle": (0,128,0)
}

# ---------------- تشخیص پهپاد بر اساس شکل ----------------
def refine_drone_shape(raw, frame, x1, y1, x2, y2, conf):
    if raw not in ["bird", "airplane"]:
        return raw

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return raw

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3,3), 0)
    edges = cv2.Canny(blur, 60, 180)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > 60]

    if len(contours) < 3:
        return raw  # پرنده معمولاً ساده است

    h, w = edges.shape
    if w < 15 or h < 15:
        return raw

    left = edges[:, :w//2]
    right = cv2.flip(edges[:, w//2:], 1)
    min_w = min(left.shape[1], right.shape[1])

    symmetry = np.mean(left[:, :min_w] == right[:, :min_w])
    edge_density = np.sum(edges > 0) / (h * w)

    if conf < 0.9 and symmetry > 0.45 and edge_density > 0.08:
        return "drone"

    return raw

# ---------------- تابع برچسب پایه ----------------
def smart_label(raw):
    mapping = {
        "person":"person","dog":"dog","cat":"cat","car":"car",
        "train":"train","boat":"boat","bicycle":"bicycle",
        "motorcycle":"motorcycle","bird":"bird","airplane":"airplane"
    }
    return mapping.get(raw, raw)

# ---------------- ویدیو ----------------
tracking_objects = {}

def generate_frames(video_path):
    global tracking_objects
    cap = cv2.VideoCapture(video_path)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(frame, persist=True)

        for r in results:
            if r.boxes is None:
                continue

            for box in r.boxes:
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                raw = model.names[int(box.cls)]
                label = smart_label(raw)
                label = refine_drone_shape(label, frame, x1,y1,x2,y2, conf)

                color = COLORS.get(label,(0,255,255))
                track_id = int(box.id[0]) if box.id is not None else -1

                cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                cv2.putText(frame,f"ID{track_id} {label} {conf:.2f}",
                            (x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)

                if conf >= 0.4:
                    tracking_objects[track_id] = {"label":label,"confidence":round(conf,2)}

        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

    cap.release()

# ---------------- مسیرها ----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload_file():
    file = request.files.get("file")
    mode = request.form.get("mode")
    if not file or not mode:
        return "خطا در ورودی", 400

    if mode == "image":
        path = os.path.join(TEMP_FOLDER,"input.jpg")
        file.save(path)

        img = cv2.imread(path)
        objects = []
        csv_rows = []

        results = model(img)

        for r in results:
            for box in r.boxes:
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                raw = model.names[int(box.cls)]

                label = smart_label(raw)
                label = refine_drone_shape(label, img, x1,y1,x2,y2, conf)

                color = COLORS.get(label,(255,255,255))
                cv2.rectangle(img,(x1,y1),(x2,y2),color,2)
                cv2.putText(img,f"{label} {conf:.2f}",
                            (x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)

                if conf >= 0.4:
                    objects.append({"label":label,"confidence":round(conf,2)})
                    csv_rows.append([label, round(conf,2), x1,y1,x2,y2])

        out_path = os.path.join(TEMP_FOLDER,"input_out.jpg")
        cv2.imwrite(out_path,img)

        csv_path = os.path.join(TEMP_FOLDER,"input_objects.csv")
        with open(csv_path,"w",newline="",encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["label","confidence","x1","y1","x2","y2"])
            writer.writerows(csv_rows)

        return render_template("index.html",
                               img=out_path,
                               video_ready=False,
                               objects=objects,
                               csv_file="static/temp/input_objects.csv")

    if mode == "video":
        path = os.path.join(TEMP_FOLDER,"input.mp4")
        file.save(path)
        tracking_objects.clear()
        return render_template("index.html", video_ready=True)

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(os.path.join(TEMP_FOLDER,"input.mp4")),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/objects_status")
def objects_status():
    return {"objects": list(tracking_objects.values())}

@app.route("/download_csv")
def download_csv():
    path = os.path.join(TEMP_FOLDER,"input_objects.csv")
    return send_file(path, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
