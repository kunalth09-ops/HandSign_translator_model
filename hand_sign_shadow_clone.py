"""
Shadow Clone Jutsu + Gojo Unlimited Void Domain Expansion

Controls:
  I sign     -> Unlimited Void ON/OFF
  Peace sign -> Shadow Clone Jutsu ON/OFF
  Stop sign  -> speak sentence
  Q          -> quit
"""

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

pygame.mixer.init()

# ─────────────────────────────────────────────────────────────
#  Model
# ─────────────────────────────────────────────────────────────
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

# ─────────────────────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────────────────────
MODEL_PATH      = "best_landmark_model.pth"
HAND_MODEL_PATH = "hand_landmarker.task"
SEG_MODEL_PATH  = "selfie_multiclass.tflite"
CONF_THRESHOLD  = 0.7
SMOOTH_WINDOW   = 7
STABLE_DURATION = 0.5
AUDIO_CACHE_DIR = "./audio_cache"
STOP_CLASS      = "Stop"
PEACE_CLASS     = "Peace"
I_CLASS         = "I"

os.makedirs(AUDIO_CACHE_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────────────────────
#  Auto-download model files
# ─────────────────────────────────────────────────────────────
REQUIRED_MODELS = {
    HAND_MODEL_PATH: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    SEG_MODEL_PATH:  "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
}
for fname, url in REQUIRED_MODELS.items():
    if not os.path.exists(fname):
        print(f"[INFO] Downloading {fname}...")
        urllib.request.urlretrieve(url, fname)
        print(f"[OK]   {fname} downloaded.")
    else:
        print(f"[OK]   {fname} found.")

# Clone positions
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

# ─────────────────────────────────────────────────────────────
#  Load model
# ─────────────────────────────────────────────────────────────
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

# ─────────────────────────────────────────────────────────────
#  Audio
# ─────────────────────────────────────────────────────────────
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

# ─────────────────────────────────────────────────────────────
#  Tasks API: Hand Landmarker
# ─────────────────────────────────────────────────────────────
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

# ─────────────────────────────────────────────────────────────
#  Tasks API: Image Segmenter
# ─────────────────────────────────────────────────────────────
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

def alpha_blend(canvas, overlay_bgra, ox=0, oy=0):
    ch, cw  = canvas.shape[:2]
    oh, ow  = overlay_bgra.shape[:2]
    sx1 = max(0,-ox);       sy1 = max(0,-oy)
    sx2 = min(ow,cw-ox);    sy2 = min(oh,ch-oy)
    if sx2<=sx1 or sy2<=sy1: return
    dx1=ox+sx1; dy1=oy+sy1; dx2=ox+sx2; dy2=oy+sy2
    src=overlay_bgra[sy1:sy2,sx1:sx2]
    dst=canvas[dy1:dy2,dx1:dx2]
    a=src[:,:,3:4].astype(np.float32)/255.0
    canvas[dy1:dy2,dx1:dx2]=(src[:,:,:3].astype(np.float32)*a+
                               dst.astype(np.float32)*(1-a)).astype(np.uint8)

def grab_person(frame_bgr, seg_mask):
    fh, fw = frame_bgr.shape[:2]
    if seg_mask.shape != (fh,fw):
        seg_mask = cv2.resize(seg_mask,(fw,fh),interpolation=cv2.INTER_LINEAR)
    mask = cv2.GaussianBlur(seg_mask,(9,9),0)
    bgra = cv2.cvtColor(frame_bgr,cv2.COLOR_BGR2BGRA).astype(np.float32)
    bgra[:,:,3] = np.clip(mask,0,1)*255.0
    return bgra.astype(np.uint8)

# ─────────────────────────────────────────────────────────────
#  PRE-BAKE the void background (expensive, done once on activate)
#  Matches the reference image:
#   - Deep navy/black starfield bg
#   - Glowing blue concentric ripple rings (black hole style)
#   - Black ink splatter blobs
#   - White light burst flares at corners
# ─────────────────────────────────────────────────────────────
_void_bg_cache = None   # cached base layer, rebuilt on each activation

def make_starfield(fw, fh):
    bg = np.zeros((fh, fw, 3), dtype=np.uint8)
    # Very dark navy base
    bg[:] = (18, 12, 8)
    # Stars
    for _ in range(800):
        x = random.randint(0, fw-1)
        y = random.randint(0, fh-1)
        b = random.randint(100, 255)
        r = random.randint(1, 2)
        cv2.circle(bg, (x,y), r, (b,b,b), -1)
    return bg

def make_void_bg(fw, fh):
    bg = make_starfield(fw, fh)
    cx, cy = fw//2, fh//2

    # ── Concentric glowing rings (the signature void portal) ──
    max_r   = int(min(fw,fh) * 0.46)
    n_rings = 28
    for i in range(n_rings, 0, -1):
        frac  = i / n_rings
        r     = int(max_r * frac)
        # Outer rings: faint blue; inner rings: bright cyan-white
        blue  = int(60  + 160 * (1 - frac))
        green = int(20  + 80  * (1 - frac))
        red   = int(5   + 15  * (1 - frac))
        alpha = int(30  + 180 * (1 - frac)**1.5)
        color = (blue, green, red)
        thick = max(1, int(3 * (1 - frac) + 1))
        # Draw on overlay then blend
        ring_layer = bg.copy()
        cv2.circle(ring_layer, (cx,cy), r, color, thick, cv2.LINE_AA)
        blend = min(1.0, alpha / 255.0)
        bg = cv2.addWeighted(bg, 1-blend*0.4, ring_layer, blend*0.4, 0)

    # Bright innermost glow
    glow_layer = np.zeros_like(bg)
    for r in range(max_r//5, 0, -1):
        intensity = int(200 * (1 - r/(max_r//5))**2)
        cv2.circle(glow_layer,(cx,cy),r,(intensity, intensity//2, intensity//4),-1)
    bg = cv2.addWeighted(bg, 1.0, glow_layer, 0.6, 0)

    # Solid black centre (the void hole)
    hole_r = int(max_r * 0.22)
    cv2.circle(bg,(cx,cy), hole_r, (0,0,0), -1)

    # ── Ink splatter blobs (black, semi-transparent) ──────────
    for _ in range(14):
        # Random position biased around the centre ring
        angle  = random.uniform(0, 2*math.pi)
        dist   = random.uniform(max_r*0.3, max_r*0.95)
        bx     = int(cx + dist * math.cos(angle))
        by     = int(cy + dist * math.sin(angle))
        blob_r = random.randint(8, 40)
        blob_layer = bg.copy()
        cv2.circle(blob_layer,(bx,by),blob_r,(0,0,0),-1)
        # Splatter arms
        for _ in range(random.randint(3,8)):
            a2  = random.uniform(0, 2*math.pi)
            l   = random.randint(blob_r, blob_r*3)
            ex  = int(bx + l*math.cos(a2))
            ey  = int(by + l*math.sin(a2))
            sr  = random.randint(3, blob_r//2)
            cv2.line(blob_layer,(bx,by),(ex,ey),(0,0,0), sr//2)
            cv2.circle(blob_layer,(ex,ey),sr//2,(0,0,0),-1)
        bg = cv2.addWeighted(bg, 0.6, blob_layer, 0.4, 0)

    # ── White light burst flares at corners/edges ─────────────
    flare_positions = [
        (int(fw*0.08), int(fh*0.25)),
        (int(fw*0.92), int(fh*0.20)),
        (int(fw*0.12), int(fh*0.75)),
        (int(fw*0.88), int(fh*0.72)),
        (int(fw*0.50), int(fh*0.88)),
    ]
    for (fx,fy) in flare_positions:
        flare_layer = np.zeros_like(bg)
        # Main bright blob
        fr = random.randint(30,70)
        cv2.circle(flare_layer,(fx,fy),fr,(255,255,255),-1)
        # Lens flare streaks
        for ang in [0, 45, 90, 135]:
            rad = math.radians(ang)
            llen = random.randint(40, 120)
            ex = int(fx + llen*math.cos(rad))
            ey = int(fy + llen*math.sin(rad))
            ex2= int(fx - llen*math.cos(rad))
            ey2= int(fy - llen*math.sin(rad))
            cv2.line(flare_layer,(ex2,ey2),(ex,ey),(220,220,255),2)
        # Blur for glow effect
        flare_layer = cv2.GaussianBlur(flare_layer,(51,51),0)
        bg = cv2.addWeighted(bg, 1.0, flare_layer, 0.75, 0)

    # Final gaussian blur on whole bg for soft glow feel
    bg = cv2.addWeighted(bg, 0.7, cv2.GaussianBlur(bg,(5,5),0), 0.3, 0)
    return bg


def draw_unlimited_void(canvas, person_bgra, t, fw, fh):
    global _void_bg_cache

    # ── Animated rotating ring overlay (spins over static bg) ─
    void_frame = _void_bg_cache.copy()
    cx, cy     = fw//2, fh//2
    max_r      = int(min(fw,fh) * 0.46)

    # Subtle rotating arc sweep — gives the "spinning vortex" feel
    sweep_layer = np.zeros((fh,fw,3), dtype=np.uint8)
    sweep_angle = (t * 60) % 360   # degrees per second
    for i in range(6):
        start_a = int(sweep_angle + i*55) % 360
        arc_r   = int(max_r * (0.5 + i*0.08))
        arc_col = (int(80+i*15), int(20+i*8), int(10+i*3))
        cv2.ellipse(sweep_layer,(cx,cy),(arc_r,arc_r),0,
                    start_a, start_a+40, arc_col, 2, cv2.LINE_AA)
    sweep_blur = cv2.GaussianBlur(sweep_layer,(15,15),0)
    void_frame = cv2.addWeighted(void_frame,1.0,sweep_blur,0.5,0)

    # Pulsing centre glow
    pulse = 0.7 + 0.3*math.sin(t*4)
    glow_r = int(max_r * 0.18 * pulse)
    glow_layer = np.zeros((fh,fw,3),dtype=np.uint8)
    for r in range(glow_r,0,-1):
        intensity = int(180 * (1-r/glow_r)**1.5 * pulse)
        cv2.circle(glow_layer,(cx,cy),r,(intensity,intensity//2,intensity//4),-1)
    void_frame = cv2.addWeighted(void_frame,1.0,glow_layer,0.7,0)

    # ── Composite person desaturated into the centre ───────────
    if person_bgra is not None:
        p_bgr  = person_bgra[:,:,:3].copy()
        grey   = cv2.cvtColor(p_bgr, cv2.COLOR_BGR2GRAY)
        grey3  = cv2.cvtColor(grey,  cv2.COLOR_GRAY2BGR)
        desat  = cv2.addWeighted(p_bgr, 0.4, grey3, 0.6, 0)
        # Blue tint
        desat[:,:,0] = np.clip(desat[:,:,0].astype(np.int32)+25,0,255).astype(np.uint8)
        p_mod  = person_bgra.copy()
        p_mod[:,:,:3] = desat
        alpha_blend(void_frame, p_mod, 0, 0)

    # ── White flash on entry ───────────────────────────────────
    if t < 0.3:
        fade = 1.0 - (t/0.3)
        flash = np.ones((fh,fw,3),dtype=np.uint8)*255
        void_frame = cv2.addWeighted(void_frame, 1-fade, flash, fade, 0)

    canvas[:] = void_frame


# ─────────────────────────────────────────────────────────────
#  Clone helpers
# ─────────────────────────────────────────────────────────────
def draw_clones(canvas, person_bgra, elapsed_ms, fh, fw):
    for cl in sorted(CUSTOM_CLONES, key=lambda c: c["scale"]):
        if elapsed_ms < cl["delay"]: continue
        s = cl["scale"]
        nw,nh = int(fw*s),int(fh*s)
        if nw<1 or nh<1: continue
        resized = cv2.resize(person_bgra,(nw,nh),interpolation=cv2.INTER_LINEAR)
        px = int(cl["x"]+fw*(1-s)/2)
        py = int(cl["y"])
        alpha_blend(canvas, resized, px, py)

# ─────────────────────────────────────────────────────────────
#  State
# ─────────────────────────────────────────────────────────────
sentence          = []
stop_triggered    = False
pred_history      = []
confident_since   = 0.0
pending_label     = ""
last_added        = ""

clones_triggered  = False
clone_start_ms    = 0.0
_peace_was_active = False
_peace_cooldown   = 0.0

void_on           = False
void_start_t      = 0.0
_i_was_active     = False
_i_cooldown       = 0.0

# ─────────────────────────────────────────────────────────────
#  Camera
# ─────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

ret, tmp = cap.read()
FW = tmp.shape[1] if ret else 640
FH = tmp.shape[0] if ret else 480

print("I sign → Unlimited Void | Peace → Shadow Clone | Stop → speak | Q → quit")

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

    with _landmarks_lock: result   = _latest_landmarks
    with _seg_lock:        seg_mask = _latest_seg_mask

    person_bgra = grab_person(frame, seg_mask) if seg_mask is not None else None

    # ── Render ────────────────────────────────────────────────
    if void_on:
        void_t = now_s - void_start_t
        draw_unlimited_void(frame, person_bgra, void_t, w, h)
    else:
        if clones_triggered and person_bgra is not None:
            elapsed_ms = now_ms - clone_start_ms
            draw_clones(frame, person_bgra, elapsed_ms, h, w)
            alpha_blend(frame, person_bgra, 0, 0)

    # ── Prediction ────────────────────────────────────────────
    if result and result.hand_landmarks:
        for hand in result.hand_landmarks:
            for a,b in HAND_CONNECTIONS:
                cv2.line(frame,(int(hand[a].x*w),int(hand[a].y*h)),
                               (int(hand[b].x*w),int(hand[b].y*h)),(0,255,200),2)
            for lm in hand:
                cv2.circle(frame,(int(lm.x*w),int(lm.y*h)),4,(0,80,255),-1)

        coords = build_feature_vector(result.hand_landmarks)
        X = torch.tensor(coords,dtype=torch.float32).to(device)
        X = ((X-mean)/std).unsqueeze(0)
        with torch.no_grad():
            probs = F.softmax(model(X),dim=1).squeeze()

        pred_history.append(probs)
        if len(pred_history)>SMOOTH_WINDOW: pred_history.pop(0)

        avg_probs  = torch.stack(pred_history).mean(dim=0)
        conf,pred  = avg_probs.max(0)
        label      = class_names[pred.item()]
        confidence = conf.item()

        # I → void toggle
        if label==I_CLASS and confidence>=CONF_THRESHOLD:
            if not _i_was_active and now_s>_i_cooldown:
                void_on = not void_on
                if void_on:
                    void_start_t   = now_s
                    _void_bg_cache = make_void_bg(w, h)
                    print("Unlimited Void — Domain Expansion!")
                else:
                    print("Domain Closed")
                _i_cooldown = now_s+1.5
            _i_was_active = True
        else:
            _i_was_active = False

        # Peace → clones
        if label==PEACE_CLASS and confidence>=CONF_THRESHOLD:
            if not _peace_was_active and now_s>_peace_cooldown:
                if not clones_triggered:
                    clones_triggered=True; clone_start_ms=now_ms
                    print("SHADOW CLONE JUTSU!")
                else:
                    clones_triggered=False
                    print("Clones reset")
                _peace_cooldown=now_s+1.5
            _peace_was_active=True
        else:
            _peace_was_active=False

        # Stop → speak
        if label==STOP_CLASS and confidence>=CONF_THRESHOLD:
            if not stop_triggered and not _is_speaking and sentence:
                speak_sentence(" ".join(sentence))
                sentence=[]; last_added=""; stop_triggered=True
        else:
            stop_triggered=False

        # Other → sentence
        if label not in (STOP_CLASS,PEACE_CLASS,I_CLASS):
            if confidence>=CONF_THRESHOLD:
                if label!=pending_label: pending_label=label; confident_since=now_s
                if now_s-confident_since>=STABLE_DURATION and label!=last_added:
                    sentence.append(label); last_added=label
                    confident_since=now_s+999
                    print(f"'{label}' -> {sentence}")
            else:
                confident_since=0; pending_label=""

        # HUD
        color=(0,80,255) if label==STOP_CLASS else \
              (0,255,180) if label==PEACE_CLASS else \
              (180,100,255) if label==I_CLASS else \
              (0,220,0) if confidence>=CONF_THRESHOLD else (0,100,255)
        display=label if confidence>=CONF_THRESHOLD else "uncertain"

        hand0=result.hand_landmarks[0]
        xl=[int(lm.x*w) for lm in hand0]; yl=[int(lm.y*h) for lm in hand0]
        x1b=max(0,min(xl)-20); y1b=max(0,min(yl)-20)
        x2b=min(w,max(xl)+20); y2b=min(h,max(yl)+20)
        cv2.rectangle(frame,(x1b,y1b),(x2b,y2b),color,2)

        text=f"{display}  {confidence*100:.1f}%"
        if _is_speaking:     text+="  speaking..."
        if clones_triggered: text+="  [CLONES]"
        if void_on:          text+="  [VOID]"
        (tw_t,th_t),_=cv2.getTextSize(text,cv2.FONT_HERSHEY_DUPLEX,0.8,2)
        cv2.rectangle(frame,(x1b,y1b-th_t-14),(x1b+tw_t+8,y1b),color,-1)
        cv2.putText(frame,text,(x1b+4,y1b-6),cv2.FONT_HERSHEY_DUPLEX,0.8,(0,0,0),2)

        top3_probs,top3_idx=torch.topk(avg_probs,k=min(3,num_classes))
        for i in range(len(top3_idx)):
            cname=class_names[top3_idx[i].item()]; p=top3_probs[i].item()
            bw=int(p*150); by1=10+i*26; by2=by1+20
            bc=(0,80,255) if cname==STOP_CLASS else (0,200,150) if cname==PEACE_CLASS else \
               (180,100,255) if cname==I_CLASS else (200,200,200)
            cv2.rectangle(frame,(10,by1),(10+bw,by2),bc,-1)
            cv2.putText(frame,f"{cname}: {p*100:.1f}%",(15,by2-5),
                        cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),1)
    else:
        pred_history.clear(); confident_since=0; pending_label=""
        stop_triggered=False; _peace_was_active=False; _i_was_active=False
        cv2.putText(frame,"No hand detected",(10,h-20),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(80,80,80),2)

    sd=" ".join(sentence) if sentence else "sign words... then Stop"
    cv2.rectangle(frame,(0,h-40),(w,h),(30,30,30),-1)
    cv2.putText(frame,sd,(10,h-10),cv2.FONT_HERSHEY_DUPLEX,0.65,(0,255,180),2)

    cv2.imshow("Unlimited Void — Domain Expansion", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hand_detector.close()
segmenter.close()
pygame.mixer.quit()
