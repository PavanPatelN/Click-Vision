from flask import Flask, render_template, request, redirect, session
from datetime import timedelta
import os, json, threading, cv2, pygame, torch, webbrowser, time
import numpy as np
from ultralytics import YOLO
from torchvision import transforms, models
import traceback

# ---------------- Flask Setup ----------------
app = Flask(__name__)
app.secret_key = 'your_secret_key'
app.permanent_session_lifetime = timedelta(days=30)
UPLOAD_FOLDER = "uploads"
USER_FILE = "users.json"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------- User helpers ----------------
def load_users():
    if not os.path.exists(USER_FILE):
        return {}
    with open(USER_FILE, 'r') as f:
        return json.load(f)

def save_users(users):
    with open(USER_FILE, 'w') as f:
        json.dump(users, f)

@app.route('/')
def home():
    if 'user' in session:
        return redirect('/launcher')
    return redirect('/login')

@app.route('/login', methods=['GET', 'POST'])
def login():
    users = load_users()
    if 'user' in session:
        return redirect('/launcher')
    if request.method == 'POST':
        user = request.form['username']
        pwd = request.form['password']
        if users.get(user) == pwd:
            session['user'] = user
            session.permanent = True
            return redirect('/launcher')
        else:
            return "Invalid credentials. <a href='/login'>Try again</a>"
    return render_template("login.html")

@app.route('/register', methods=['GET', 'POST'])
def register():
    users = load_users()
    if 'user' in session:
        return redirect('/launcher')
    if request.method == 'POST':
        user = request.form['username']
        pwd = request.form['password']
        if user in users:
            return "Username already exists. <a href='/register'>Try again</a>"
        users[user] = pwd
        save_users(users)
        return "Registration successful! <a href='/login'>Login now</a>"
    return render_template("register.html")

@app.route('/launcher')
def launcher():
    if 'user' not in session:
        return redirect('/login')
    return render_template("launcher.html")

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect('/login')

# ---------------- Global config for detection ----------------
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
YOLO_MODEL = "yolov8n.pt"   # nano model = faster
DETECTION_SIZE = (640, 480) # width, height used for detection/resizing
CONF_THRESHOLD = 0.6
DETECTION_COOLDOWN = 0.5    # seconds between detection runs
CLASS_LABELS = ["operating_system", "computer_network", "cloud_computing", "doing_data_science", "titan_automatic"]

# ---------------- Initialize models ----------------
def init_two_step_models():
    print("Loading models... (this may take a moment)")
    # YOLO detector
    yolo_detector = YOLO(YOLO_MODEL)
    try:
        yolo_detector.to(DEVICE)
    except Exception:
        # .to may not be supported for certain ultralytics versions; ignore if so
        pass

    # Classifier (ResNet18) - expecting 4 classes used earlier
    classifier = models.resnet18(pretrained=False)
    classifier.fc = torch.nn.Linear(classifier.fc.in_features, len(CLASS_LABELS))
    if os.path.exists("book_classifier.pth"):
        try:
            classifier.load_state_dict(torch.load("book_classifier.pth", map_location=DEVICE))
            print("Loaded book_classifier.pth")
        except Exception as e:
            print("Failed to load book_classifier.pth:", e)
    else:
        print("Warning: book_classifier.pth not found. Classifier will produce random outputs until trained.")

    classifier = classifier.to(DEVICE)
    classifier.eval()

    # Normalization transform (we'll use it on tensors directly)
    normalize = transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])

    print(f"Device: {DEVICE} - YOLO: {YOLO_MODEL}")
    return yolo_detector, classifier, normalize, CLASS_LABELS

# ---------------- metadata helper ----------------
def get_metadata(label):
    metadata = {
        'operating_system': {
            'info': 'Operating Systems Book',
            'link': 'https://en.wikipedia.org/wiki/Operating_system',
            'buy': 'https://www.amazon.com/s?k=operating+systems+textbook'
        },
        'computer_network': {
            'info': 'Computer Networks Book',
            'link': 'https://en.wikipedia.org/wiki/Computer_network',
            'buy': 'https://www.amazon.com/s?k=computer+networks+book'
        },
        'cloud_computing': {
            'info': 'Cloud Computing Book',
            'link': 'https://en.wikipedia.org/wiki/Cloud_computing',
            'buy': 'https://www.amazon.in/Cloud-Computing-Practical-Approach-Velte/dp/0070683514'
        },
        'doing_data_science': {
            'info': 'Doing Data Science Book',
            'link': 'https://en.wikipedia.org/wiki/Data_science',
            'buy': 'https://www.amazon.com/s?k=doing+data+science+book'
        }
    }
    key = label.lower().strip().replace(' ', '_')
    return metadata.get(key, {
        'info': f'Info about {label}',
        'link': f'https://www.google.com/search?q={label}',
        'buy': f'https://www.amazon.in/s?k={label}'
    })

# ---------------- Detection / UI state ----------------
yolo_detector, book_classifier, classifier_normalize, class_labels = init_two_step_models()

# Shared state and locks
detected_objects = []   # list of detection dicts
selected_object = None  # currently selected detection
state_lock = threading.Lock()
last_detection_time = 0.0
detection_busy = False  # prevents overlapping detection threads

# ---------------- Detection function (runs in background) ----------------
def run_detection_on_frame(frame_for_detection):
    """
    frame_for_detection: BGR (OpenCV) frame in original orientation, not mirrored.
    Returns list of detections: dict with keys name, bbox (x,y,w,h), confidence, meta
    """
    global detection_busy
    with state_lock:
        if detection_busy:
            return []  # another detection is in progress
        detection_busy = True

    try:
        # Resize to detection size
        frame_small = cv2.resize(frame_for_detection, DETECTION_SIZE)
        # YOLO expects RGB
        frame_rgb = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)

        results = yolo_detector(frame_rgb, verbose=False)
        all_detections = []
        for r in results:
            for box in r.boxes:
                try:
                    cls_idx = int(box.cls[0])
                    name = yolo_detector.names.get(cls_idx, str(cls_idx)) if hasattr(yolo_detector, 'names') else str(cls_idx)
                    conf = float(box.conf[0])
                except Exception:
                    continue

                # Only consider detected "book" class and above threshold
                if name.lower() != "book" or conf < CONF_THRESHOLD:
                    continue

                # box.xyxy values are relative to the frame used for inference (frame_small)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                # Map box coordinates back to original frame size
                h_orig, w_orig = frame_for_detection.shape[:2]
                scale_x = w_orig / DETECTION_SIZE[0]
                scale_y = h_orig / DETECTION_SIZE[1]
                x1_orig = int(x1 * scale_x)
                y1_orig = int(y1 * scale_y)
                x2_orig = int(x2 * scale_x)
                y2_orig = int(y2 * scale_y)

                # Crop region from original (not resized) for classifier
                crop = frame_for_detection[y1_orig:y2_orig, x1_orig:x2_orig]
                if crop.size == 0:
                    continue

                # Prepare classifier tensor (opencv BGR -> RGB -> normalized tensor)
                try:
                    crop_resized = cv2.resize(crop, (224, 224))
                except Exception:
                    continue
                crop_rgb = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB)
                tensor = torch.tensor(crop_rgb / 255.0, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
                tensor = classifier_normalize(tensor.squeeze(0)).unsqueeze(0)

                with torch.no_grad():
                    outputs = book_classifier(tensor)
                    _, pred = torch.max(outputs, 1)
                    label = class_labels[pred.item()] if pred.item() < len(class_labels) else "unknown"
                meta = get_metadata(label)

                all_detections.append({
                    "name": label,
                    "bbox": [x1_orig, y1_orig, x2_orig - x1_orig, y2_orig - y1_orig],
                    "confidence": conf,
                    "meta": meta
                })
        return all_detections
    except Exception as e:
        print("Exception during detection:", e)
        traceback.print_exc()
        return []
    finally:
        with state_lock:
            detection_busy = False

# ---------------- Main ClickVision run function ----------------
def run_clickvision(mode, video_path=None):
    global detected_objects, selected_object, last_detection_time

    pygame.init()
    cap = cv2.VideoCapture(0 if mode != 'video' else video_path)
    if not cap.isOpened():
        print("Cannot open camera or video")
        return

    # Read first frame to set window size
    ret, frame = cap.read()
    if not ret:
        print("Cannot read first frame")
        cap.release()
        return

    # We'll display mirrored frame but run detection on the original non-mirrored frame
    video_height, video_width = frame.shape[0], frame.shape[1]
    screen = pygame.display.set_mode((video_width, video_height))
    pygame.display.set_caption("ClickVision - Book Recognition")
    font_medium = pygame.font.SysFont("Arial", 20)
    clock = pygame.time.Clock()

    buy_button_rect = None
    info_button_rect = None

    def detection_thread_func(frame_for_detection):
        # NO 'nonlocal' here — we'll update the global detected_objects inside a lock
        try:
            results = run_detection_on_frame(frame_for_detection)
            with state_lock:
                global detected_objects
                detected_objects = results
        except Exception as e:
            print("Detection thread error:", e)
            traceback.print_exc()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # We'll keep original_frame for detection, and display a mirrored frame
        original_frame = frame.copy()   # BGR
        display_frame = cv2.flip(frame, 1)  # mirror for user-friendly display

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                cap.release()
                pygame.quit()
                return

            if event.type == pygame.MOUSEBUTTONDOWN:
                mouse_pos = pygame.mouse.get_pos()

                # If a buy/info button is present and clicked, act on selected_object
                if buy_button_rect and buy_button_rect.collidepoint(mouse_pos):
                    with state_lock:
                        sel = selected_object
                    if sel:
                        webbrowser.open(sel["meta"]["buy"])
                        print("Opened buy link:", sel["meta"]["buy"])
                elif info_button_rect and info_button_rect.collidepoint(mouse_pos):
                    with state_lock:
                        sel = selected_object
                    if sel:
                        webbrowser.open(sel["meta"]["link"])
                        print("Opened info link:", sel["meta"]["link"])
                else:
                    # Click in display coordinates corresponds to mirrored coordinates in original frame.
                    # Convert clicked position to original_frame coordinates:
                    mx, my = mouse_pos
                    # Since display is mirrored horizontally: original_x = width - mx
                    orig_x = video_width - mx
                    orig_y = my

                    # Simple cooldown to avoid spamming detection
                    if time.time() - last_detection_time >= DETECTION_COOLDOWN:
                        last_detection_time = time.time()
                        # Start a background detection thread on a copy of the original frame
                        threading.Thread(target=detection_thread_func, args=(original_frame.copy(),), daemon=True).start()

                        # Try to select an object if we have any detections already (non-blocking)
                        with state_lock:
                            sel = None
                            for obj in detected_objects:
                                x, y, w, h = obj["bbox"]
                                rect = pygame.Rect(x, y, w, h)
                                if rect.collidepoint((orig_x, orig_y)):
                                    sel = obj
                                    break
                            selected_object = sel
                            if sel:
                                print("Selected object:", sel["name"])

        # ----- Render display_frame in pygame -----
        frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        surface = pygame.surfarray.make_surface(np.rot90(frame_rgb))
        screen.blit(surface, (0, 0))

        # Draw detections (we'll draw them on display coordinates -> must mirror bbox x)
        with state_lock:
            dets = list(detected_objects)  # copy for thread-safety

        for obj in dets:
            x, y, w, h = obj["bbox"]
            # Convert original bbox to display (mirrored) coordinates
            disp_x = video_width - (x + w)
            pygame.draw.rect(screen, (255, 255, 255), (disp_x, y, w, h), 3)
            label_text = f"{obj['name'].replace('_',' ').title()} ({obj['confidence']:.2f})"
            label_surface = font_medium.render(label_text, True, (255, 255, 255))
            screen.blit(label_surface, (disp_x, max(0, y - 22)))

        # Draw info panel if selected_object exists
        buy_button_rect = None
        info_button_rect = None
        with state_lock:
            sel = selected_object

        if sel:
            panel = pygame.Rect(20, 20, 300, 110)
            pygame.draw.rect(screen, (0, 0, 0), panel)
            pygame.draw.rect(screen, (255, 255, 255), panel, 2)

            title = font_medium.render(sel["name"].replace("_", " ").title(), True, (255, 255, 255))
            screen.blit(title, (panel.x + 10, panel.y + 10))

            info_text = sel["meta"].get("info", "")
            info_surface = font_medium.render(info_text, True, (200, 200, 200))
            screen.blit(info_surface, (panel.x + 10, panel.y + 40))

            def draw_button(x, y, w, h, text):
                pygame.draw.rect(screen, (40, 40, 40), (x, y, w, h))
                pygame.draw.rect(screen, (255, 255, 255), (x, y, w, h), 1)
                text_surface = font_medium.render(text, True, (255, 255, 255))
                screen.blit(text_surface, (x + 10, y + 5))
                return pygame.Rect(x, y, w, h)

            buy_button_rect = draw_button(panel.x + 15, panel.y + 65, 110, 30, "Buy Now")
            info_button_rect = draw_button(panel.x + 150, panel.y + 65, 130, 30, "More Info")

        pygame.display.flip()
        clock.tick(30)

# ---------------- Flask route to launch ClickVision ----------------
@app.route('/launch', methods=['POST'])
def launch_clickvision():
    if 'user' not in session:
        return redirect('/login')

    mode = request.form.get('mode', 'live')
    video_path = None

    if mode == 'video':
        file = request.files.get('videoFile')
        if file and file.filename:
            video_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(video_path)

    try:
        thread = threading.Thread(target=run_clickvision, args=(mode, video_path), daemon=True)
        thread.start()
        return "ClickVision launched. You can close this tab."
    except Exception as e:
        return f"Error launching ClickVision: {e}"

# ---------------- App entrypoint ----------------
if __name__ == '__main__':
    # open browser to the launcher
    try:
        webbrowser.open("http://127.0.0.1:5000")
    except Exception:
        pass
    app.run(debug=True, use_reloader=False)
