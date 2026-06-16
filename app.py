from flask import Flask, Response, jsonify, send_from_directory
import cv2, time, collections, threading, os
from ultralytics import YOLO

WEIGHTS    = os.path.join('dat', 'runs', 'arsl_yolov8n', 'weights', 'best.pt')
STATIC_DIR = os.path.join(os.path.dirname(__file__), 'static')

AR = {
    'ALIF':'أ','BAA':'ب','TA':'ت','THA':'ث','JEEM':'ج','HAA':'ح',
    'KHAA':'خ','DELL':'د','DHELL':'ذ','RAA':'ر','ZAY':'ز','SEEN':'س',
    'SHEEN':'ش','SAD':'ص','DAD':'ض','TAA':'ط','DHAA':'ظ','AYN':'ع',
    'GHAYN':'غ','FAA':'ف','QAAF':'ق','KAAF':'ك','LAAM':'ل','MEEM':'م',
    'NOON':'ن','HA':'ه','WAW':'و','YA':'ي'
}
CLASS_NAMES = list(AR.keys())

CONF_THRESHOLD   = 0.55
STABILITY_FRAMES = 80
COOLDOWN_SEC     = 3.0
NO_HAND_FRAMES   = 40

app   = Flask(__name__, static_folder=STATIC_DIR, static_url_path='/static')
model = YOLO(WEIGHTS)

lock         = threading.Lock()
state        = {'letter':'','conf':0.0,'progress':0.0,'current_word':[],'words':[],'no_hand':0.0}
latest_frame = [None]
flip_state   = [False]

def camera_loop():
    cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
    if not cap.isOpened():
        print('ERROR: Camera not opened!')
        return
    print('Camera opened OK ✓')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    letter_buffer   = collections.deque(maxlen=STABILITY_FRAMES)
    last_added_time = 0
    no_hand_count   = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue
        if flip_state[0]:
            frame = cv2.flip(frame, 1)

        results  = model.predict(frame, imgsz=640, conf=CONF_THRESHOLD, verbose=False)[0]
        detected = None
        best_conf= 0.0
        best_box = None

        for box in results.boxes:
            c = float(box.conf[0])
            if c > best_conf:
                best_conf = c
                detected  = CLASS_NAMES[int(box.cls[0])]
                best_box  = box.xyxy[0].tolist()

        draw = frame.copy()
        if best_box and detected:
            x1,y1,x2,y2 = map(int, best_box)
            cv2.rectangle(draw,(x1,y1),(x2,y2),(80,200,80),3)
            label = f"{AR.get(detected,detected)}  {best_conf:.0%}"
            (tw,th),_ = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,1.2,2)
            cv2.rectangle(draw,(x1,y1-th-16),(x1+tw+10,y1),(80,200,80),-1)
            cv2.putText(draw,label,(x1+5,y1-8),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,0,0),2)

        latest_frame[0] = draw

        with lock:
            s = state
            if detected:
                no_hand_count = 0
                letter_buffer.append(detected)
                same = len(set(letter_buffer)) == 1
                if len(letter_buffer) == STABILITY_FRAMES and same:
                    s['progress'] = 1.0
                    now = time.time()
                    if now - last_added_time > COOLDOWN_SEC:
                        s['current_word'].append(AR[detected])
                        last_added_time = now
                        letter_buffer.clear()
                else:
                    s['progress'] = len(letter_buffer)/STABILITY_FRAMES if same else 0.0
                s['letter']  = AR.get(detected, detected)
                s['conf']    = best_conf
                s['no_hand'] = 0.0
            else:
                letter_buffer.clear()
                s['progress'] = 0.0
                s['letter']   = ''
                s['conf']     = 0.0
                no_hand_count += 1
                s['no_hand'] = min(no_hand_count/NO_HAND_FRAMES, 1.0)
                if no_hand_count >= NO_HAND_FRAMES and s['current_word']:
                    s['words'].append(''.join(s['current_word']))
                    s['current_word'] = []
                    no_hand_count = 0

def gen_frames():
    while True:
        frame = latest_frame[0]
        if frame is None:
            time.sleep(0.03)
            continue
        _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        time.sleep(0.033)

@app.route('/')
def index():
    return send_from_directory(STATIC_DIR, 'index.html')

@app.route('/signs')
def signs():
    return send_from_directory(STATIC_DIR, 'Signs_32_New.png')

@app.route('/video')
def video():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/state')
def get_state():
    with lock:
        s = state
        return jsonify({
            'letter':       s['letter'],
            'conf':         round(s['conf']*100),
            'progress':     round(s['progress']*100),
            'current_word': ''.join(s['current_word']),
            'words':        s['words'][-5:],
            'no_hand':      round(s['no_hand']*100),
        })

@app.route('/clear', methods=['POST'])
def clear():
    with lock:
        state['current_word'] = []
        state['words']        = []
    return jsonify({'ok': True})

@app.route('/flip', methods=['POST'])
def flip():
    flip_state[0] = not flip_state[0]
    return jsonify({'flip': flip_state[0]})

if __name__ == '__main__':
    threading.Thread(target=camera_loop, daemon=True).start()
    print('Server running → http://localhost:5000')
    app.run(host='0.0.0.0', port=5000, debug=False)