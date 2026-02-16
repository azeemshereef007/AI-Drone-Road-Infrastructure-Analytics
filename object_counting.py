import cv2
import gradio as gr
import os
from ultralytics import YOLO
from collections import defaultdict

# =========================
# PATHS
# =========================
BASE_PATH = "/content/drive/MyDrive/road_detection/L&T/road_detection1"
MODEL_PATH  = f"{BASE_PATH}/best.pt"
TRACKER_CFG = f"{BASE_PATH}/bytetrack_custom.yaml"

OUTPUT_VIDEO = f"{BASE_PATH}/annotated_output.mp4" # save locally (faster)

MIN_FRAMES = 10
COUNT_ZONE_RATIO = 0.8
CONF_THRESH = 0.4
IOU_THRESH = 0.2

# Demo limiter (important for Gradio stability)
MAX_FRAMES = 300   # ~20–25 seconds of video

# =========================
# LOAD MODEL ONCE
# =========================
print("Loading YOLO model...")
model = YOLO(MODEL_PATH)
print("Model loaded successfully!")

# =========================
# PROCESS FUNCTION
# =========================
def run_detection(video_path):

    if video_path is None:
        return "❌ No video selected.", None

    status = "🔄 Processing started... please wait.\n"

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return "❌ Failed to open video.", None

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)

    if fps == 0 or fps is None:
        fps = 25

    # 🔥 Reduce resolution for browser compatibility
    scale_percent = 50
    new_width = int(width * scale_percent / 100)
    new_height = int(height * scale_percent / 100)

    # Remove old file
    if os.path.exists(OUTPUT_VIDEO):
        os.remove(OUTPUT_VIDEO)

    # Stable codec for Colab
    out = cv2.VideoWriter(
        OUTPUT_VIDEO,
        cv2.VideoWriter_fourcc(*"mp4v"),
        15,  # fixed fps for smooth playback
        (new_width, new_height)
    )

    if not out.isOpened():
        return "❌ Failed to initialize VideoWriter.", None

    seen_frames = defaultdict(int)
    class_counts = defaultdict(set)

    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # 🎯 Limit frames for smooth demo
        if frame_count > MAX_FRAMES:
            break

        H, W, _ = frame.shape
        COUNT_LINE = int(H * COUNT_ZONE_RATIO)

        results = model.track(
            frame,
            persist=True,
            tracker=TRACKER_CFG,
            conf=CONF_THRESH,
            iou=IOU_THRESH,
            verbose=False
        )

        if results[0].boxes is not None and results[0].boxes.id is not None:
            for box, tid, cls in zip(
                results[0].boxes.xyxy,
                results[0].boxes.id,
                results[0].boxes.cls
            ):
                tid = int(tid)
                cls_name = model.names[int(cls)]
                x1, y1, x2, y2 = map(int, box)

                if y2 < COUNT_LINE:
                    continue

                seen_frames[tid] += 1

                if seen_frames[tid] == MIN_FRAMES:
                    class_counts[cls_name].add(tid)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    cls_name,
                    (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

        cv2.line(frame, (0, COUNT_LINE), (W, COUNT_LINE), (0, 0, 255), 3)

        y_text = 40
        for cls_name, ids in class_counts.items():
            cv2.putText(
                frame,
                f"{cls_name}: {len(ids)}",
                (20, y_text),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2
            )
            y_text += 35

        # 🔥 Resize before saving
        resized_frame = cv2.resize(frame, (new_width, new_height))
        out.write(resized_frame)

    cap.release()
    out.release()

    if not os.path.exists(OUTPUT_VIDEO):
        return "❌ Output video not created.", None

    status += "✅ Processing completed successfully!\n\n"
    status += "📊 Final Object Counts:\n"

    for k, v in class_counts.items():
        status += f"• {k}: {len(v)}\n"

    print("Video saved successfully.")
    print("Video size:", os.path.getsize(OUTPUT_VIDEO))

    return status, OUTPUT_VIDEO


# =========================
# GRADIO UI
# =========================
with gr.Blocks() as demo:

    gr.Markdown("## 🚧 Road Infrastructure Object Detection & Counting")
    gr.Markdown(
        "YOLO + ByteTrack based system for detecting and counting road-side objects from drone footage.\n\n"
        "⚡ Optimized demo version (compressed for browser compatibility)."
    )

    video_input = gr.Dropdown(
        choices=[
            f"{BASE_PATH}/CH 35.MP4",
            f"{BASE_PATH}/CH 36 _1.MP4"
        ],
        label="Select Input Video from Google Drive"
    )

    run_btn = gr.Button("Start Processing")

    status_box = gr.Textbox(label="Status", lines=10)
    output_video = gr.Video(label="Annotated Output Video")

    run_btn.click(
        fn=run_detection,
        inputs=video_input,
        outputs=[status_box, output_video]
    )

demo.launch(share=True, debug=False)
