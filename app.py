from flask import Flask, request, render_template, send_from_directory
import torch
import cv2
from PIL import Image
import torchvision.transforms as transforms
import os
from network.models import model_selection
import subprocess
import shutil

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'static/processed'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

MODEL_PATH = './pretrained_models/deepfake_c0_xception.pkl'
device = torch.device('cpu')

# Load Xception model
model = model_selection(modelname='xception', num_out_classes=2, dropout=0.5)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

def analyze_video(video_path, output_path):
    cap = cv2.VideoCapture(video_path)
    w, h = int(cap.get(3)), int(cap.get(4))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    temp_out_path = output_path.replace('.mp4', '_temp.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_out_path, fourcc, fps, (w, h))
    preprocess = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor()
    ])
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        input_tensor = preprocess(img).unsqueeze(0)
        with torch.no_grad():
            output = model(input_tensor)
            _, pred = torch.max(output, 1)
            label = 'Fake' if pred.item() == 1 else 'Real'
        color = (0, 0, 255) if label == 'Fake' else (0, 255, 0)
        cv2.putText(frame, label, (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        out.write(frame)
    cap.release()
    out.release()

    # Ensure browser compatibility with FFmpeg
    ffmpeg_cmd = [
        'ffmpeg', '-y',
        '-i', temp_out_path,
        '-c:v', 'libx264',
        '-preset', 'fast',
        '-crf', '22',
        '-movflags', '+faststart',
        '-c:a', 'aac',  # if input has audio, re-encode as AAC
        output_path
    ]
    try:
        subprocess.run(ffmpeg_cmd, check=True)
        os.remove(temp_out_path)
    except Exception:
        if os.path.exists(output_path):
            os.remove(output_path)
        shutil.move(temp_out_path, output_path)

    return output_path

@app.route('/', methods=['GET', 'POST'])
def index():
    filename = None
    error = None
    if request.method == 'POST':
        video = request.files['video']
        in_path = os.path.join(UPLOAD_FOLDER, video.filename)
        base = os.path.splitext(video.filename)[0]
        out_name = f'out_{base}.mp4'
        out_path = os.path.join(OUTPUT_FOLDER, out_name)
        video.save(in_path)
        analyze_video(in_path, out_path)
        if os.path.exists(out_path):
            filename = out_name
        else:
            error = "Processing failed or output video not found."
    return render_template('index.html', filename=filename, error=error)

@app.route('/static/processed/<filename>')
def static_files(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
