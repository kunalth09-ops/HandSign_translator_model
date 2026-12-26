import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import threading
import os
import math
import random
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from gtts import gTTS
import pygame
import urllib.request
from PIL import Image, ImageSequence

pygame.mixer.init()

class LandmarkMLP(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128),        nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64),         nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
    def forward(self, x): return self.net(x)

MODEL_PATH       = "best_landmark_model.pth"
HAND_MODEL_PATH  = "hand_landmarker.task"
FACE_MODEL_PATH  = "face_landmarker.task"
SEG_MODEL_PATH   = "selfie_multiclass.tflite"
HAIR_PATH        = "ssj_hair.png"
AURA_GIF_PATH    = "glow_mini.gif"
CONF_THRESHOLD   = 0.7
SMOOTH_WINDOW    = 7
STABLE_DURATION  = 0.5
AUDIO_CACHE_DIR  = "./audio_cache"
STOP_CLASS       = "Stop"
Take_Class       = "Super"   
U_CLASS          = "U"       
os.makedirs(AUDIO_CACHE_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

REQUIRED_MODELS = {
    HAND_MODEL_PATH: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    FACE_MODEL_PATH: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    SEG_MODEL_PATH:  "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
}
for fname, url in REQUIRED_MODELS.items():
    if not os.path.exists(fname):
        print(f"[INFO] Downloading {fname}...")
        urllib.request.urlretrieve(url, fname)
        print(f"[OK]   {fname} downloaded.")
    else:
        print(f"[OK]   {fname} found.")

if not os.path.exists(HAIR_PATH):
    raise FileNotFoundError(f"[ERROR] '{HAIR_PATH}' not found.")
_hair_bgra_orig = cv2.cvtColor(
    np.array(Image.open(HAIR_PATH).convert("RGBA")), cv2.COLOR_RGBA2BGRA
)
print(f"[OK]   {HAIR_PATH} loaded  {_hair_bgra_orig.shape[1]}x{_hair_bgra_orig.shape[0]}")

if not os.path.exists(AURA_GIF_PATH):
    raise FileNotFoundError(f"[ERROR] '{AURA_GIF_PATH}' not found.")
_aura_frames_bgra = []
_aura_durations   = []
gif = Image.open(AURA_GIF_PATH)
for frame in ImageSequence.Iterator(gif):
    _aura_frames_bgra.append(
        cv2.cvtColor(np.array(frame.convert("RGBA")), cv2.COLOR_RGBA2BGRA)
    )
    _aura_durations.append(frame.info.get("duration", 60))
print(f"[OK]   {AURA_GIF_PATH} loaded  {len(_aura_frames_bgra)} frames")

def get_aura_frame(elapsed_ms):
    total = sum(_aura_durations) or 1
    t = elapsed_ms % total
    acc = 0
    for i, d in enumerate(_aura_durations):
        acc += d
        if t < acc:
            return _aura_frames_bgra[i]
    return _aura_frames_bgra[-1]

CUSTOM_CLONES = [
    {"x": -100, "y": 100,  "scale": 0.90, "delay": 1000},
    {"x":  120, "y": 100,  "scale": 0.85, "delay": 1150},
    {"x": -180, "y": 140,  "scale": 0.80, "delay": 1300},
    {"x": -140, "y": 140,  "scale": 0.45, "delay": 1320},
    {"x":  180, "y": 160,  "scale": 0.70, "delay": 1450},
    {"x":  140, "y": 160,  "scale": 0.40, "delay": 1470},
    {"x": -250, "y": 140,  "scale": 0.70, "delay": 1600},
    {"x":  260, "y": 160,  "scale": 0.65, "delay": 1750},
    {"x": -100, "y": 150,  "scale": 0.60, "delay": 2500},
    {"x":  100, "y": 150,  "scale": 0.60, "delay": 2650},
]

ckpt          = torch.load(MODEL_PATH, map_location=device, weights_only=False)
class_names   = ckpt["class_names"]
num_classes   = len(class_names)
input_size    = ckpt.get("input_size", 63)
mean          = ckpt["mean"].to(device)
std           = ckpt["std"].to(device)
TWO_HAND_MODE = (input_size == 126)
print(f"[OK]   Model loaded | Classes: {class_names}")
model = LandmarkMLP(input_size, num_classes).to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()

SENTENCE_AUDIO = os.path.join(AUDIO_CACHE_DIR, "_sentence.mp3")
_is_speaking   = False

def speak_sentence(text):
    def _run():
        global _is_speaking
        _is_speaking = True
        try:
            pygame.mixer.music.stop()
            pygame.mixer.music.unload()
            time.sleep(0.1)
            gTTS(text=text, lang="ja").save(SENTENCE_AUDIO)
            pygame.mixer.music.load(SENTENCE_AUDIO)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.05)
        except Exception as e:
            print(f"Audio error: {e}")
        finally:
            _is_speaking = False
    threading.Thread(target=_run, daemon=True).start()

_latest_landmarks = None
_landmarks_lock   = threading.Lock()

def landmarks_callback(result, output_image, timestamp_ms):
    global _latest_landmarks
    with _landmarks_lock:
        _latest_landmarks = result

hand_detector = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=vision.RunningMode.LIVE_STREAM,
        result_callback=landmarks_callback,
        num_hands=2,
        min_hand_detection_confidence=0.4,
        min_hand_presence_confidence=0.4,
        min_tracking_confidence=0.4
    )
)

_latest_seg_mask = None
_seg_lock        = threading.Lock()

def seg_callback(result, output_image, timestamp_ms):
    global _latest_seg_mask
    if result.confidence_masks:
        masks       = result.confidence_masks
        person_mask = np.zeros(masks[0].numpy_view().shape, dtype=np.float32)
        for i in range(1, len(masks)):
            person_mask += masks[i].numpy_view()
        with _seg_lock:
            _latest_seg_mask = np.clip(person_mask, 0, 1)

segmenter = vision.ImageSegmenter.create_from_options(
    vision.ImageSegmenterOptions(
        base_options=mp_python.BaseOptions(model_asset_path=SEG_MODEL_PATH),
        running_mode=vision.RunningMode.LIVE_STREAM,
        output_confidence_masks=True,
        result_callback=seg_callback
    )
)

_latest_face_result = None
_face_lock          = threading.Lock()

_head_cx    = None
_head_cy    = None
_head_w     = None
_HEAD_ALPHA = 0.30

def face_callback(result, output_image, timestamp_ms):
    global _latest_face_result
    with _face_lock:
        _latest_face_result = result

face_detector = vision.FaceLandmarker.create_from_options(
    vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL_PATH),
        running_mode=vision.RunningMode.LIVE_STREAM,
        result_callback=face_callback,
        num_faces=1,
        min_face_detection_confidence=0.4,
        min_face_presence_confidence=0.4,
        min_tracking_confidence=0.4,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
)

_IDX_TOP   = 10
_IDX_LEFT  = 234
_IDX_RIGHT = 454

def update_head_ema(fw, fh):
    global _head_cx, _head_cy, _head_w
    with _face_lock:
        result = _latest_face_result
    if not result or not result.face_landmarks:
        return
    lms     = result.face_landmarks[0]
    top_y   = lms[_IDX_TOP].y   * fh
    left_x  = lms[_IDX_LEFT].x  * fw;  left_y  = lms[_IDX_LEFT].y  * fh
    right_x = lms[_IDX_RIGHT].x * fw;  right_y = lms[_IDX_RIGHT].y * fh
    raw_cx = (left_x + right_x) / 2
    raw_cy = (top_y  + (left_y + right_y) / 2) / 2
    raw_w  = abs(right_x - left_x)
    if _head_cx is None:
        _head_cx, _head_cy, _head_w = raw_cx, raw_cy, raw_w
    else:
        _head_cx = _HEAD_ALPHA * raw_cx + (1 - _HEAD_ALPHA) * _head_cx
        _head_cy = _HEAD_ALPHA * raw_cy + (1 - _HEAD_ALPHA) * _head_cy
        _head_w  = _HEAD_ALPHA * raw_w  + (1 - _HEAD_ALPHA) * _head_w

class AuraParticle:
    __slots__ = ["x","y","vx","vy","life","max_life","size","color"]

    def __init__(self, fw, fh, seg_mask):
        spawned = False
        if seg_mask is not None and random.random() < 0.75:
            mh, mw = seg_mask.shape[:2]
            for _ in range(25):
                px = random.randint(int(fw*0.1), int(fw*0.9))
                py = random.randint(int(fh*0.3), fh - 1)
                if seg_mask[int(py * mh / fh), int(px * mw / fw)] > 0.25:
                    self.x, self.y = float(px), float(py)
                    spawned = True
                    break
        if not spawned:
            self.x = random.uniform(fw * 0.1, fw * 0.9)
            self.y = random.uniform(fh * 0.5, fh)
        speed         = random.uniform(1.8, 5.5)
        angle         = random.uniform(-math.pi * 0.7, -math.pi * 0.3)
        self.vx       = speed * math.cos(angle) + random.uniform(-0.6, 0.6)
        self.vy       = speed * math.sin(angle)
        self.max_life = random.randint(35, 100)
        self.life     = self.max_life
        self.size     = random.uniform(2.0, 7.0)
        g             = random.randint(180, 255)
        self.color    = (random.randint(0, 50), g, random.randint(190, 255))

    def update(self):
        self.x  += self.vx
        self.vy -= 0.09
        self.y  += self.vy
        self.vx *= 0.98
        self.life -= 1

    @property
    def alive(self): return self.life > 0

    def draw(self, canvas):
        a  = self.life / self.max_life
        r  = max(1, int(self.size * a))
        cx, cy = int(self.x), int(self.y)
        cv2.circle(canvas, (cx, cy), r, self.color, -1, cv2.LINE_AA)
        if r > 2:
            gc = tuple(min(255, int(c * 1.35)) for c in self.color)
            cv2.circle(canvas, (cx, cy), r + 2, gc, 1, cv2.LINE_AA)

_particles: list = []
_MAX_PARTICLES   = 220

def update_particles(fw, fh, seg_mask):
    global _particles
    for _ in range(random.randint(5, 12)):
        if len(_particles) < _MAX_PARTICLES:
            _particles.append(AuraParticle(fw, fh, seg_mask))
    _particles = [p for p in _particles if p.alive]
    for p in _particles:
        p.update()

def draw_particles(canvas):
    for p in _particles:
        p.draw(canvas)

_lightning_bolts    = []
_lightning_timer    = 0.0
_LIGHTNING_INTERVAL = 0.10

def spawn_lightning(fw, fh):
    sx = random.uniform(fw * 0.15, fw * 0.85)
    sy = random.uniform(fh * 0.15, fh * 0.8)
    pts = [(int(sx), int(sy))]
    cx, cy = sx, sy
    for _ in range(random.randint(4, 10)):
        cx += random.uniform(-40, 40)
        cy += random.uniform(-55, 12)
        pts.append((int(cx), int(cy)))
    _lightning_bolts.append([pts, random.randint(3, 9)])

def update_draw_lightning(canvas, fw, fh, now_s):
    global _lightning_timer, _lightning_bolts
    if now_s - _lightning_timer > _LIGHTNING_INTERVAL:
        spawn_lightning(fw, fh)
        if random.random() < 0.45:
            spawn_lightning(fw, fh)
        _lightning_timer = now_s
    surviving = []
    for bolt in _lightning_bolts:
        pts, life = bolt
        r = int(200 * life / 9); g = int(220 * life / 9); b_c = int(180 * life / 9)
        thick = max(1, life // 4)
        for i in range(len(pts) - 1):
            cv2.line(canvas, pts[i], pts[i+1], (b_c, g, r), thick, cv2.LINE_AA)
            cv2.line(canvas, pts[i], pts[i+1], (255,255,255), 1, cv2.LINE_AA)
        bolt[1] -= 1
        if bolt[1] > 0:
            surviving.append(bolt)
    _lightning_bolts[:] = surviving

def draw_body_glow(canvas, seg_mask, fw, fh, pulse):
    if seg_mask is None:
        return
    mask_r   = cv2.resize(seg_mask, (fw, fh), interpolation=cv2.INTER_LINEAR)
    bin_mask = (mask_r > 0.3).astype(np.uint8) * 255
    glow     = np.zeros((fh, fw, 3), dtype=np.uint8)
    for dil_px, strength in [(42, 35), (22, 55), (10, 90)]:
        k       = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_px, dil_px))
        dilated = cv2.dilate(bin_mask, k)
        edge    = cv2.subtract(dilated, bin_mask)
        edge3   = cv2.merge([edge, edge, edge]).astype(np.float32) / 255.0
        gs      = int(strength * pulse)
        glow    = cv2.add(
            glow,
            (edge3 * np.array([0, gs, int(gs * 1.4)], dtype=np.float32)).astype(np.uint8)
        )
    canvas[:] = cv2.add(canvas, cv2.GaussianBlur(glow, (25, 25), 0))

def alpha_blend(canvas, overlay_bgra, ox=0, oy=0):
    ch, cw  = canvas.shape[:2]
    oh, ow  = overlay_bgra.shape[:2]
    sx1 = max(0, -ox);      sy1 = max(0, -oy)
    sx2 = min(ow, cw - ox); sy2 = min(oh, ch - oy)
    if sx2 <= sx1 or sy2 <= sy1: return
    dx1=ox+sx1; dy1=oy+sy1; dx2=ox+sx2; dy2=oy+sy2
    src = overlay_bgra[sy1:sy2, sx1:sx2]
    dst = canvas[dy1:dy2, dx1:dx2]
    a   = src[:, :, 3:4].astype(np.float32) / 255.0
    canvas[dy1:dy2, dx1:dx2] = (
        src[:, :, :3].astype(np.float32) * a +
        dst.astype(np.float32) * (1 - a)
    ).astype(np.uint8)

def grab_person(frame_bgr, seg_mask):
    fh, fw = frame_bgr.shape[:2]
    if seg_mask.shape != (fh, fw):
        seg_mask = cv2.resize(seg_mask, (fw, fh), interpolation=cv2.INTER_LINEAR)
    mask = cv2.GaussianBlur(seg_mask, (9, 9), 0)
    bgra = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2BGRA).astype(np.float32)
    bgra[:, :, 3] = np.clip(mask, 0, 1) * 255.0
    return bgra.astype(np.uint8)

def draw_super_saiyan(canvas, person_bgra, seg_mask, elapsed_ms, fw, fh, now_s):
    t_s   = elapsed_ms / 1000.0
    pulse = 0.70 + 0.30 * math.sin(t_s * 5.0)
    warm        = canvas.astype(np.float32)
    warm[:,:,2] = np.clip(warm[:,:,2] * 1.15, 0, 255)
    warm[:,:,1] = np.clip(warm[:,:,1] * 1.07, 0, 255)
    warm[:,:,0] = np.clip(warm[:,:,0] * 0.82, 0, 255)
    canvas[:]   = warm.astype(np.uint8)
    aura_raw = get_aura_frame(elapsed_ms)
    ah, aw   = aura_raw.shape[:2]
    scale    = (fh * 1.75) / max(ah, 1)
    naw, nah = int(aw * scale), int(ah * scale)
    if naw > 0 and nah > 0:
        aura_s = cv2.resize(aura_raw, (naw, nah), interpolation=cv2.INTER_LINEAR).copy()
        aura_s[:,:,3] = np.clip(
            aura_s[:,:,3].astype(np.float32) * pulse, 0, 255).astype(np.uint8)
        alpha_blend(canvas, aura_s, (fw - naw)//2, fh - nah)
    draw_body_glow(canvas, seg_mask, fw, fh, pulse)
    update_particles(fw, fh, seg_mask)
    draw_particles(canvas)
    update_draw_lightning(canvas, fw, fh, now_s)
    if person_bgra is not None:
        alpha_blend(canvas, person_bgra, 0, 0)
    update_head_ema(fw, fh)
    if _head_cx is not None and _head_w is not None:
        hw = int(_head_w * 2.5)
        oh, ow = _hair_bgra_orig.shape[:2]
        hh = int(oh * (hw / max(ow, 1)))
        if hw > 4 and hh > 4:
            hair_s = cv2.resize(_hair_bgra_orig, (hw, hh), interpolation=cv2.INTER_LINEAR)
            hx = int(_head_cx) - hw // 2
            hy = int(_head_cy) - hh + int(hh * 0.20)
            alpha_blend(canvas, hair_s, hx, hy)
    vign = np.zeros((fh, fw, 3), dtype=np.uint8)
    cv2.ellipse(vign, (fw//2, fh//2), (fw//2, fh//2), 0, 0, 360,
                (0, int(155*pulse), int(215*pulse)), int(fw * 0.16 * pulse))
    canvas[:] = cv2.addWeighted(canvas, 1.0,
                                cv2.GaussianBlur(vign, (71, 71), 0), 0.55, 0)
    gray_f = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, bright = cv2.threshold(gray_f, 195, 255, cv2.THRESH_BINARY)
    bloom = cv2.GaussianBlur(cv2.cvtColor(bright, cv2.COLOR_GRAY2BGR), (35, 35), 0)
    canvas[:] = cv2.addWeighted(canvas, 1.0, bloom, 0.40, 0)
    if t_s < 0.5:
        if t_s < 0.22:
            fade  = 1.0 - (t_s / 0.22)
            flash = np.ones((fh, fw, 3), dtype=np.uint8) * 255
            canvas[:] = cv2.addWeighted(canvas, 1 - fade, flash, fade, 0)
        intensity = int(9 * (1 - t_s / 0.5))
        M = np.float32([[1, 0, random.randint(-intensity, intensity)],
                        [0, 1, random.randint(-intensity, intensity)]])
        canvas[:] = cv2.warpAffine(canvas, M, (fw, fh))

def draw_clones(canvas, person_bgra, elapsed_ms, fh, fw):
    for cl in sorted(CUSTOM_CLONES, key=lambda c: c["scale"]):
        if elapsed_ms < cl["delay"]: continue
        s = cl["scale"]
        nw, nh = int(fw * s), int(fh * s)
        if nw < 1 or nh < 1: continue
        resized = cv2.resize(person_bgra, (nw, nh), interpolation=cv2.INTER_LINEAR)
        alpha_blend(canvas, resized, int(cl["x"] + fw*(1-s)/2), int(cl["y"]))

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)
]

def build_feature_vector(hand_landmarks):
    if not TWO_HAND_MODE:
        if hand_landmarks:
            coords = []
            for lm in hand_landmarks[0]:
                coords += [lm.x, lm.y, lm.z]
            return coords
        return [0.0] * 63
    coords = [0.0] * 126
    for h_idx, hand in enumerate(hand_landmarks[:2]):
        base = h_idx * 63
        for i, lm in enumerate(hand):
            coords[base+i*3]   = lm.x
            coords[base+i*3+1] = lm.y
            coords[base+i*3+2] = lm.z
    return coords

sentence          = []
stop_triggered    = False
pred_history      = []
confident_since   = 0.0
pending_label     = ""
last_added        = ""

clones_triggered  = False
clone_start_ms    = 0.0
_take_was_active  = False
_take_cooldown    = 0.0

ssj_on            = False
ssj_start_ms      = 0.0
_u_was_active     = False
_u_cooldown       = 0.0

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1980)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1020)

ret, tmp = cap.read()
FW = tmp.shape[1] if ret else 640
FH = tmp.shape[0] if ret else 480


while True:
    ret, frame = cap.read()
    if not ret: break

    frame     = cv2.flip(frame, 1)
    h, w, _   = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    now_ms    = time.time() * 1000
    now_s     = time.time()
    timestamp = int(now_ms)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    hand_detector.detect_async(mp_image, timestamp)
    segmenter.segment_async(mp_image, timestamp)
    face_detector.detect_async(mp_image, timestamp)

    with _landmarks_lock: result   = _latest_landmarks
    with _seg_lock:        seg_mask = _latest_seg_mask

    person_bgra = grab_person(frame, seg_mask) if seg_mask is not None else None

    if ssj_on:
        draw_super_saiyan(frame, person_bgra, seg_mask,
                          now_ms - ssj_start_ms, w, h, now_s)
    elif clones_triggered and person_bgra is not None:
        draw_clones(frame, person_bgra, now_ms - clone_start_ms, h, w)
        alpha_blend(frame, person_bgra, 0, 0)

    if result and result.hand_landmarks:
        for hand in result.hand_landmarks:
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame,
                         (int(hand[a].x*w), int(hand[a].y*h)),
                         (int(hand[b].x*w), int(hand[b].y*h)),
                         (0, 255, 200), 2)
            for lm in hand:
                cv2.circle(frame, (int(lm.x*w), int(lm.y*h)), 4, (0,80,255), -1)

        coords = build_feature_vector(result.hand_landmarks)
        X = torch.tensor(coords, dtype=torch.float32).to(device)
        X = ((X - mean) / std).unsqueeze(0)
        with torch.no_grad():
            probs = F.softmax(model(X), dim=1).squeeze()

        pred_history.append(probs)
        if len(pred_history) > SMOOTH_WINDOW:
            pred_history.pop(0)

        avg_probs  = torch.stack(pred_history).mean(dim=0)
        conf, pred = avg_probs.max(0)
        label      = class_names[pred.item()]
        confidence = conf.item()

        if label == U_CLASS and confidence >= CONF_THRESHOLD:
            if not _u_was_active and now_s > _u_cooldown:
                ssj_on = not ssj_on
                if ssj_on:
                    ssj_start_ms = now_ms
                    _particles.clear(); _lightning_bolts.clear()
                    print("SUPER SAIYAN!")
                else:
                    _particles.clear(); _lightning_bolts.clear()
                    print("Powered down.")
                _u_cooldown = now_s + 1.5
            _u_was_active = True
        else:
            _u_was_active = False

        if label == Take_Class and confidence >= CONF_THRESHOLD:
            if not _take_was_active and now_s > _take_cooldown:
                clones_triggered = not clones_triggered
                clone_start_ms   = now_ms if clones_triggered else clone_start_ms
                print("SHADOW CLONE JUTSU!" if clones_triggered else "Clones reset")
                _take_cooldown = now_s + 1.5
            _take_was_active = True
        else:
            _take_was_active = False
        if label == STOP_CLASS and confidence >= CONF_THRESHOLD:
            if not stop_triggered and not _is_speaking and sentence:
                speak_sentence(" ".join(sentence))
                sentence = []; last_added = ""; stop_triggered = True
        else:
            stop_triggered = False

        if label not in (STOP_CLASS, Take_Class, U_CLASS):
            if confidence >= CONF_THRESHOLD:
                if label != pending_label:
                    pending_label = label; confident_since = now_s
                if now_s - confident_since >= STABLE_DURATION and label != last_added:
                    sentence.append(label); last_added = label
                    confident_since = now_s + 999
                    print(f"'{label}' -> {sentence}")
            else:
                confident_since = 0; pending_label = ""

        color = (0,80,255)  if label == STOP_CLASS  else \
                (0,255,180) if label == Take_Class   else \
                (0,215,255) if label == U_CLASS       else \
                (0,220,0)   if confidence >= CONF_THRESHOLD else (0,100,255)
        display = label if confidence >= CONF_THRESHOLD else "uncertain"

        hand0 = result.hand_landmarks[0]
        xl = [int(lm.x*w) for lm in hand0]; yl = [int(lm.y*h) for lm in hand0]
        x1b = max(0,min(xl)-20); y1b = max(0,min(yl)-20)
        x2b = min(w,max(xl)+20); y2b = min(h,max(yl)+20)
        cv2.rectangle(frame, (x1b,y1b), (x2b,y2b), color, 2)

        text = f"{display}  {confidence*100:.1f}%"
        if _is_speaking:     text += "  speaking..."
        if clones_triggered: text += "  [CLONES]"
        if ssj_on:           text += "  [SSJ]"
        (tw_t, th_t), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.8, 2)
        cv2.rectangle(frame, (x1b, y1b-th_t-14), (x1b+tw_t+8, y1b), color, -1)
        cv2.putText(frame, text, (x1b+4, y1b-6),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (0,0,0), 2)

        top3_probs, top3_idx = torch.topk(avg_probs, k=min(3, num_classes))
        for i in range(len(top3_idx)):
            cname = class_names[top3_idx[i].item()]; p = top3_probs[i].item()
            bw = int(p*150); by1 = 10+i*26; by2 = by1+20
            bc = (0,80,255)  if cname == STOP_CLASS  else \
                 (0,200,150) if cname == Take_Class   else \
                 (0,215,255) if cname == U_CLASS       else (200,200,200)
            cv2.rectangle(frame, (10,by1), (10+bw,by2), bc, -1)
            cv2.putText(frame, f"{cname}: {p*100:.1f}%", (15,by2-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
    else:
        pred_history.clear()
        confident_since = 0; pending_label = ""; stop_triggered = False
        _take_was_active = False; _u_was_active = False
        cv2.putText(frame, "No hand detected", (10, h-20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80,80,80), 2)

    sd = " ".join(sentence) if sentence else "sign words... then Stop"
    cv2.rectangle(frame, (0,h-40), (w,h), (30,30,30), -1)
    cv2.putText(frame, sd, (10,h-10),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, (0,255,180), 2)

    cv2.imshow("Prediction Window ", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hand_detector.close()
face_detector.close()
segmenter.close()
pygame.mixer.quit()