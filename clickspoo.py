from flask import Flask, render_template, request, redirect, session
from datetime import timedelta
import os, json, threading, cv2, pygame, torch, webbrowser
import numpy as np
from werkzeug.utils import secure_filename

# === YOLOv8 + CLASSIFIER IMPORTS ===
from ultralytics import YOLO
from torchvision import transforms, models
from PIL import Image

# --- Flask Setup ---
app = Flask(__name__)
app.secret_key = 'your_secret_key'
app.permanent_session_lifetime = timedelta(days=30)
UPLOAD_FOLDER = "uploads"
USER_FILE = "users.json"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ===============================================================
#                USER AUTHENTICATION ROUTES
# ===============================================================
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
        # Validate password strength: at least one uppercase, one digit,
        # one special character, and minimum length 8.
        import re
        pwd_pattern = re.compile(r'^(?=.*[A-Z])(?=.*\d)(?=.*[^A-Za-z0-9]).{8,}$')
        if not pwd_pattern.match(pwd):
            return ("Password must be at least 8 characters long and include at least "
                    "one uppercase letter, one number, and one special character. "
                    "<a href='/register'>Try again</a>")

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


# ===============================================================
#                   LAUNCHER AND DETECTION LOGIC
# ===============================================================
@app.route('/launch', methods=['POST'])
def launch_clickvision():
    if 'user' not in session:
        return redirect('/login')

    print("\n=== Starting ClickVision Launch ===")
    mode = request.form.get('mode', 'live')
    video_path = None

    if mode == 'video':
        file = request.files.get('videoFile')
        if not file or not file.filename:
            return "Select a video file before launching Upload Video mode.", 400
        filename = secure_filename(file.filename)
        if not filename:
            return "The selected video has an invalid filename.", 400
        video_path = os.path.abspath(os.path.join(UPLOAD_FOLDER, filename))
        file.save(video_path)
        print(f"Video file saved to: {video_path}")
    elif mode != 'live':
        return "Invalid launch mode.", 400

    try:
        thread = threading.Thread(target=run_clickvision, args=(mode, video_path), daemon=True)
        thread.start()
        print("ClickVision thread started successfully")
        return "ClickVision launched. You can close this tab."
    except Exception as e:
        print(f"Error launching ClickVision: {e}")
        return f"Error launching ClickVision: {str(e)}"


# ===============================================================
#                 YOLOv8 + BOOK CLASSIFIER INITIALIZER
# ===============================================================
def init_two_step_models():
    print("\n=== Loading YOLOv8 and Book Classifier ===")
    yolo_detector = YOLO("yolov8s.pt")

    # Define class labels first so we can size the classifier correctly
    class_labels = ["cloud_computing", "computer_network",  "doing_data_science","operating_system", "titan_automatic"]

    classifier = models.resnet18()
    # ensure the final layer matches the number of labels
    classifier.fc = torch.nn.Linear(classifier.fc.in_features, len(class_labels))
    if os.path.exists("book_classifier.pth"):
        classifier.load_state_dict(torch.load("book_classifier.pth", map_location='cpu'))
        print("✅ Loaded trained book classifier.")
    else:
        print("⚠️ book_classifier.pth not found — please train and place it in this folder.")
    classifier.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    
    print("✅ YOLOv8 + ResNet initialized successfully")
    return yolo_detector, classifier, transform, class_labels


# ===============================================================
#                        HELPER: METADATA
# ===============================================================
def get_metadata(label):
    metadata = {
        'cloud_computing': {
            'info': 'Cloud Computing Book',
            'link': 'https://en.wikipedia.org/wiki/Cloud_computing',
            'buy': 'https://www.amazon.in/Cloud-Computing-Practical-Approach-Velte/dp/0070683514'
        
        },
        'computer_network': {
            'info': 'Computer Networks Book',
            'link': 'https://en.wikipedia.org/wiki/Computer_network',
            'buy': 'https://www.amazon.com/s?k=computer+networks+book'
        },
        'doing_data_science': {
            'info': 'Doing Data Science Book',
            'link': 'https://en.wikipedia.org/wiki/Data_science',
            'buy': 'https://www.amazon.com/s?k=doing+data+science+book'
        },
        'operating_system': {
            'info': 'Operating Systems Book',
            'link': 'https://en.wikipedia.org/wiki/Operating_system',
            'buy': 'https://www.amazon.com/s?k=operating+systems+textbook'
        },
        'titan_automatic' : {
            'info' : 'Titan Automatic Watch',
            'link' : 'https://en.wikipedia.org/wiki/Titan_automatic',
            'buy' : 'https://www.amazon.com/s?k=titan+automatic+watch'
        },
       
    }
    key = label.lower().strip().replace(' ', '_')
    return metadata.get(key, {
        'info': f'Info about {label}',
        'link': f'https://www.google.com/search?q={label}',
        'buy': f'https://www.amazon.in/s?k={label}'
    })


# ===============================================================
#                   MAIN DETECTION FUNCTION
# ===============================================================
def run_clickvision(mode, video_path=None):
    print("\n=== ClickVision Startup ===")
    if mode == 'video' and not video_path:
        print("❌ Video mode requires a selected video file.")
        return
    pygame.init()

    cap = cv2.VideoCapture(0 if mode != 'video' else video_path)
    if not cap.isOpened():
        print("❌ Error: Cannot open camera or video.")
        return

    ret, frame = cap.read()
    if not ret:
        print("❌ Error: Cannot read frame.")
        return

    video_width, video_height = frame.shape[1], frame.shape[0]
    screen = pygame.display.set_mode((video_width, video_height))
    pygame.display.set_caption("ClickVision - Book Recognition")

    yolo8_detector, book_classifier, classifier_transform, class_labels = init_two_step_models()

    font_medium = pygame.font.SysFont("Arial", 20)
    clock = pygame.time.Clock()
    detected_objects = []
    selected_object = None
    buy_button = None
    info_button = None

    # ------------------ Detection Function ------------------
    def run_detection(frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        all_detections = []
        try:
            results = yolo8_detector(frame_rgb)
            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    # Accept YOLO detections that are books or watch/clock (so Titan watches can be picked up).
                    yolo_name = yolo8_detector.names[cls].lower() if hasattr(yolo8_detector, 'names') else str(cls)
                    # You can add more YOLO class names here if you want to classify other object types.
                    allowed_yolo_names = {"book", "watch", "clock"}
                    if yolo_name in allowed_yolo_names:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        crop = frame_rgb[y1:y2, x1:x2]
                        if crop.size == 0:
                            continue
                        pil_img = Image.fromarray(crop)
                        input_tensor = classifier_transform(pil_img).unsqueeze(0)
                        with torch.no_grad():
                            outputs = book_classifier(input_tensor)
                            _, pred = torch.max(outputs, 1)
                            label = class_labels[pred.item()]
                        meta = get_metadata(label)
                        all_detections.append({
                            "name": label,
                            "bbox": [x1, y1, x2-x1, y2-y1],
                            "confidence": conf,
                            "meta": meta
                        })
            return all_detections
        except Exception as e:
            print(f"Error in detection: {e}")
            return []

    # ------------------ Main Loop ------------------
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                cap.release()
                pygame.quit()
                return

            # 🖱️ Click-based manual detection
            if event.type == pygame.MOUSEBUTTONDOWN:
                mouse_pos = pygame.mouse.get_pos()

                # If user clicked Buy or Info button
                if buy_button and buy_button.collidepoint(mouse_pos) and selected_object:
                    webbrowser.open(selected_object["meta"]["buy"])
                    print(f"🛒 Opening: {selected_object['meta']['buy']}")
                elif info_button and info_button.collidepoint(mouse_pos) and selected_object:
                    webbrowser.open(selected_object["meta"]["link"])
                    print(f"ℹ️ Opening: {selected_object['meta']['link']}")
                else:
                    # Otherwise, run detection on click
                    print("🖱️ Click detected! Running book detection...")
                    detected_objects = run_detection(frame)

                    # Check if clicked on a detected book
                    selected_object = None
                    for obj in detected_objects:
                        x, y, w, h = obj["bbox"]
                        rect = pygame.Rect(x, y, w, h)
                        if rect.collidepoint(mouse_pos):
                            selected_object = obj
                            print(f"📘 Selected: {obj['name']}")
                            break

        # --- Display frame ---
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        surface = pygame.surfarray.make_surface(np.rot90(frame_rgb))
        screen.blit(surface, (0, 0))

        # --- Draw bounding boxes ---
        for obj in detected_objects:
            x, y, w, h = obj["bbox"]
            pygame.draw.rect(screen, (255, 255, 255), (x, y, w, h), 2)
            label_text = f"{obj['name'].title()} ({obj['confidence']:.2f})"
            label_surface = font_medium.render(label_text, True, (255, 255, 255))
            screen.blit(label_surface, (x, y - 20))

        # --- Info panel + buttons ---
        buy_button = None
        info_button = None
        if selected_object:
            panel = pygame.Rect(20, 20, 250, 100)
            pygame.draw.rect(screen, (0, 0, 0), panel)
            pygame.draw.rect(screen, (255, 255, 255), panel, 2)

            title = font_medium.render(selected_object["name"].replace("_", " ").title(), True, (255, 255, 255))
            screen.blit(title, (panel.x + 10, panel.y + 10))

            def draw_button(x, y, w, h, text):
                pygame.draw.rect(screen, (40, 40, 40), (x, y, w, h))
                pygame.draw.rect(screen, (255, 255, 255), (x, y, w, h), 1)
                text_surface = font_medium.render(text, True, (255, 255, 255))
                screen.blit(text_surface, (x + 10, y + 5))
                return pygame.Rect(x, y, w, h)

            buy_button = draw_button(panel.x + 15, panel.y + 60, 90, 25, "Buy Now")
            info_button = draw_button(panel.x + 130, panel.y + 60, 90, 25, "More Info")

        pygame.display.flip()
        clock.tick(30)


# ===============================================================
#                     APP ENTRY POINT
# ===============================================================
if __name__ == '__main__':
    webbrowser.open("http://127.0.0.1:5000")
    app.run(debug=True, use_reloader=False)
