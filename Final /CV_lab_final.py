"""
Computer Vision Labs 1-9 - All Concepts in One Script

Converted from CV_Labs_1_to_9_All_Concepts.ipynb.
Each section starts with a comment block: the concept, and why we use it.

How to run:  python CV_Labs_1_to_9_All_Concepts.py
  - Put sample.jpg in the same folder (or change IMAGE_PATH).
  - Every figure opens in a window; close it to continue to the next one.
  - Results (videos, images, .npz, .ply) are saved in the outputs/ folder.
  - Deep-learning parts (Labs 8-9) need: pip install torch torchvision ultralytics
    If they are missing, those parts print a message and are skipped.
"""


##############################################################################
# COMPUTER VISION LABS 1–9 — ALL CONCEPTS IN ONE NOTEBOOK
##############################################################################
#
# This notebook puts every concept from Labs 1 to 9 into one place and runs them on one sample
# image (sample.jpg).
#
# How to read it
# * Each section starts with a small note: Concept (what it is) and Why (why we use it).
# * The code is kept short and simple. Run the cells from top to bottom.
# * If a lab needed a special input (a video, a chessboard, a tilted photo, a second image), we
#   make it from the sample image inside the notebook, so you only need one picture.
#
#   Lab | Main topic
#   1 | Python basics, loading/showing images, drawing, blur, ROI, blending, text, thresholds, rotation, masks, pixel stats
#   2 | Intensity transforms: histogram equalization, heatmaps, color balance, log, gamma, image fusion, video processing
#   3 | Geometric transforms with matrices: scale, rotate, shear, translate, rigid, similarity, affine, perspective, panorama, picture-in-frame
#   4 | *(No Lab 4 folder in the zip)* Extra concepts from the theory notes: convolution, filters, Sobel/Scharr/LoG, Harris, HOG, LBP, histograms, morphology, contrast stretching, Fourier, active contours, ORB
#   5 | Segmentation: global/adaptive/Otsu thresholds, CLAHE, HSV, Canny, region growing, watershed, K-Means
#   6 | Hough lines/circles, SIFT + FLANN + RANSAC, wavelets, object tracking in video, panorama stitcher, lane detection, motion/security system
#   7 | 2D/3D transforms, homogeneous coordinates, affine vs homography, unwarping, camera calibration, Structure-from-Motion (COLMAP idea)
#   8 | R-CNN family: selective search, RoI pooling, RPN anchors, dataset CSV handling, IoU, NMS, precision/recall, Faster R-CNN code
#   9 | YOLO, SSD, RetinaNet (focal loss), benchmarking, zero/one/few-shot learning, pose estimation and joint angles
#
# > Note on deep-learning cells (Labs 8–9): these need torch, torchvision, ultralytics (and
# mediapipe for one cell) and they download pretrained weights.
# > They run fine in Google Colab. If a library is missing, the cell prints a message and skips
# instead of crashing.
# > All the *ideas* behind them (IoU, NMS, anchors, RoI pooling, focal loss, prototypes, joint
# angles…) are also shown with plain NumPy so they always run.
# Setup: libraries used in almost every lab
import cv2                      # OpenCV: reading and processing images
import numpy as np              # NumPy: images are just number arrays
import matplotlib.pyplot as plt # Matplotlib: showing images and plots
import pandas as pd             # Pandas: tables of numbers
import math, time, os

os.makedirs("outputs", exist_ok=True)   # all saved results go here

def show(images, titles=None, cols=4, size=4):
    """Show a list of images in a grid. Gray images get a gray colormap.
    Color images are expected in BGR (OpenCV order) and are converted to RGB."""
    if not isinstance(images, (list, tuple)):
        images, titles = [images], [titles]
    rows = math.ceil(len(images) / cols)
    cols = min(cols, len(images))
    plt.figure(figsize=(size * cols, size * rows))
    for i, im in enumerate(images):
        plt.subplot(rows, cols, i + 1)
        if im.ndim == 2:
            plt.imshow(im, cmap="gray")
        else:
            plt.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        if titles: plt.title(titles[i])
        plt.axis("off")
    plt.tight_layout()
    plt.show()

print("OpenCV version:", cv2.__version__)


# ============================================================================
# Load the sample input image
# ============================================================================
# Concept: cv2.imread reads an image file into a NumPy array of shape *(height, width, 3)*. OpenCV
# stores colors in BGR order.
#
# Why: Every lab starts here. We always check for None, because imread does not raise an error
# when the path is wrong — it silently returns None (this is the "safe image loading" idea from
# Lab 1).
#
# We also resize while keeping the aspect ratio so every lab runs quickly.
IMAGE_PATH = "sample.jpg"          # change this to use your own picture

img = cv2.imread(IMAGE_PATH)
if img is None:
    # fallback so the notebook still runs: a standard test photo from scikit-image
    from skimage import data
    img = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
    print("sample.jpg not found -> using scikit-image test photo")

# Resize so the width is 512 px, keeping the same aspect ratio
target_w = 512
scale = target_w / img.shape[1]
img = cv2.resize(img, (target_w, int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)   # used in many labs
H, W = gray.shape
print("Image shape (height, width, channels):", img.shape)
show(img, "Sample input image")


##############################################################################
# LAB 1 — PYTHON BASICS AND BASIC IMAGE OPERATIONS
##############################################################################
#
# ============================================================================
# 1.1 Object-Oriented Programming (class + methods)
# ============================================================================
# Concept: A class groups data and the functions (methods) that work on it. Lab 1 built a *Grocery
# Manager* with add / remove / view / total.
#
# Why: Bigger CV projects keep images, settings and results together in classes. Here the same
# idea manages a small image collection, with checks for bad input.
class ImageManager:
    def __init__(self):
        self.images = {}                      # dictionary: name -> image

    def add(self, name, image):
        if image is None or image.size == 0:  # input checking
            print("Error: empty image, not added.")
            return
        self.images[name] = image
        print(f"{name} added.")

    def remove(self, name):
        if name in self.images:
            del self.images[name]
            print(f"{name} removed.")
        else:
            print(f"Error: {name} does not exist.")

    def view(self):
        for name, im in self.images.items():
            print(f"{name}: shape={im.shape}")

    def total_pixels(self):
        return sum(im.shape[0] * im.shape[1] for im in self.images.values())

manager = ImageManager()
manager.add("color", img)
manager.add("gray", gray)
manager.add("empty", np.array([]))
manager.view()
print("Total pixels:", manager.total_pixels())
manager.remove("gray")
manager.remove("missing")


# ============================================================================
# 1.2 Dictionaries, loops and search (student-record style)
# ============================================================================
# Concept: Lab 1 stored student records in a dictionary of dictionaries and found the highest
# average and searched by major.
#
# Why: The same pattern is used to store results per image (e.g. brightness of each crop) and then
# search or rank them.
# Split the image into 4 quarters and store info about each one
records = {}
for i, (name, crop) in enumerate({
        "top-left": img[:H//2, :W//2], "top-right": img[:H//2, W//2:],
        "bottom-left": img[H//2:, :W//2], "bottom-right": img[H//2:, W//2:]}.items()):
    records[f"Q{i+1}"] = {"Name": name,
                          "Type": "bright" if crop.mean() > 100 else "dark",
                          "Means": [round(crop[:, :, c].mean(), 1) for c in range(3)]}

def brightest(recs):
    best, best_avg = None, -1
    for key, data in recs.items():
        avg = sum(data["Means"]) / len(data["Means"])
        if avg > best_avg:
            best, best_avg = data["Name"], avg
    return best

def search_by_type(recs, kind):
    found = [d["Name"] for d in recs.values() if d["Type"].lower() == kind.lower()]
    print(f"{kind} parts:", found if found else "none found")

print(pd.DataFrame(records).T)
print("Brightest quarter:", brightest(records))
search_by_type(records, "dark")


# ============================================================================
# 1.3 BGR → RGB, grayscale and resolution
# ============================================================================
# Concept: OpenCV uses BGR, Matplotlib expects RGB. Grayscale keeps only brightness (one channel).
#
# Why: Without the conversion red and blue swap places. Grayscale is used before thresholding,
# edges and most feature detectors because it is simpler and faster.
plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1); plt.imshow(img); plt.title("Wrong: BGR shown as RGB"); plt.axis("off")
plt.subplot(1, 3, 2); plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); plt.title("Correct: converted to RGB", color="darkred"); plt.axis("off")
plt.subplot(1, 3, 3); plt.imshow(gray, cmap="gray"); plt.title("Grayscale (cmap='gray')"); plt.axis("off")
plt.tight_layout(); plt.show()
print("Color shape:", img.shape, "| Gray shape:", gray.shape, "| one pixel BGR value:", img[100, 100])


# ============================================================================
# 1.4 Blank canvas and drawing shapes
# ============================================================================
# Concept: np.zeros((h, w, 3)) makes a black image. cv2.circle, cv2.rectangle, cv2.line draw on
# it. thickness=-1 fills the shape.
#
# Why: Drawing is how we show results: boxes around objects, circles on keypoints, lines for
# lanes. Lab 1 drew a target board with a bounding box.
canvas = np.zeros((400, 400, 3), dtype=np.uint8)
center = (canvas.shape[1] // 2, canvas.shape[0] // 2)
radii  = [150, 120, 90, 60, 30]
colors = [(255, 0, 0), (255, 255, 255), (0, 0, 255), (255, 255, 255), (0, 255, 255)]  # BGR
for r, c in zip(radii, colors):
    cv2.circle(canvas, center, r, c, thickness=-1)
R0 = radii[0]
cv2.rectangle(canvas, (center[0]-R0, center[1]-R0), (center[0]+R0, center[1]+R0), (0, 255, 0), 3)  # bounding box
cv2.line(canvas, (0, 0), (399, 399), (200, 200, 200), 1)
print("Exact centre:", center)
show(canvas, "Target board + bounding box")


# ============================================================================
# 1.5 Gaussian blur and ROI (Region of Interest) with NumPy slicing
# ============================================================================
# Concept: Gaussian blur averages each pixel with its neighbours (bigger kernel = stronger blur).
# An ROI is a crop: image[y1:y2, x1:x2] (rows first, then columns).
#
# Why: Blur removes noise before edge detection. ROI lets us work only on the part we care about.
blurred = cv2.GaussianBlur(img, (25, 25), 0)        # kernel size must be odd
roi = min(200, H, W); half = roi // 2
cx, cy = W // 2, H // 2
orig_roi = img[cy-half:cy+half, cx-half:cx+half]
blur_roi = blurred[cy-half:cy+half, cx-half:cx+half]
show([blurred, orig_roi, blur_roi], ["Blurred (25x25)", "Original centre ROI", "Blurred centre ROI"], cols=3)


# ============================================================================
# 1.6 Alpha blending, cv2.add and text
# ============================================================================
# Concept: cv2.addWeighted(a, α, b, β, 0) = α·a + β·b. cv2.add adds pixels and saturates at 255
# (no wrap-around). cv2.putText writes text.
#
# Why: Blending makes a semi-transparent caption box; it is also how heatmaps and overlays are
# drawn on images.
overlay = img.copy()
box_top = int(H * 0.80)
cv2.rectangle(overlay, (0, box_top), (W, H), (255, 0, 0), -1)          # solid blue box
caption = cv2.addWeighted(overlay, 0.5, img, 0.5, 0)                     # 50% transparent
cv2.putText(caption, "Lab 1 - alpha blending", (20, box_top + (H - box_top)//2 + 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

brighter_np = img + 100                                   # NumPy wraps around (bad)
brighter_cv = cv2.add(img, np.full_like(img, 100))        # OpenCV saturates (good)
show([caption, brighter_np, brighter_cv], ["Transparent caption", "NumPy +100 (wraps)", "cv2.add +100 (saturates)"], cols=3)


# ============================================================================
# 1.7 Global vs adaptive threshold, and rotation with a matrix
# ============================================================================
# Concept: A global threshold uses one cut-off for the whole image. An adaptive threshold computes
# a different cut-off for each small neighbourhood. getRotationMatrix2D(center, angle, scale)
# gives a 2×3 matrix and warpAffine applies it.
#
# Why: Adaptive thresholding handles uneven lighting. Rotation is the first matrix-based geometric
# transform.
_, global_th = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
adaptive_th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
M = cv2.getRotationMatrix2D((W // 2, H // 2), 45, 0.8)     # 45 degrees, 80% size
rotated = cv2.warpAffine(adaptive_th, M, (W, H), borderValue=255)
print("Rotation matrix (2x3):\n", M.round(3))
show([global_th, adaptive_th, rotated], ["Global T=127", "Adaptive (11, C=2)", "Adaptive rotated 45°"], cols=3)


# ============================================================================
# 1.8 Masking with bitwise logic (and flipping)
# ============================================================================
# Concept: A mask is a black/white image. bitwise_and(img, img, mask=m) keeps pixels only where
# the mask is white. bitwise_not inverts the mask, bitwise_or joins two parts. cv2.flip mirrors an
# image.
#
# Why: Masks let us cut out a region from one image and paste it into another — the base of
# segmentation and compositing.
image1 = img
image2 = cv2.applyColorMap(cv2.flip(gray, 1), cv2.COLORMAP_OCEAN)   # second image: flipped + colored
mask = np.zeros((H, W), np.uint8)
cv2.circle(mask, (W // 2, H // 2), int(min(H, W) * 0.33), 255, -1)
foreground = cv2.bitwise_and(image1, image1, mask=mask)
background = cv2.bitwise_and(image2, image2, mask=cv2.bitwise_not(mask))
combined = cv2.bitwise_or(foreground, background)
show([image1, image2, mask, combined], ["First image", "Second (flipped)", "Binary mask", "Combined"])


# ============================================================================
# 1.9 Pixel statistics with Pandas, and saving
# ============================================================================
# Concept: reshape(-1, 3) turns the image into a table: one row per pixel, one column per channel.
# describe() gives mean, min, max, std. cv2.imwrite saves an image.
#
# Why: Numbers tell us if an image is dark, low contrast, or has a color cast.
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
pixels = pd.DataFrame(rgb.reshape(-1, 3), columns=["Red", "Green", "Blue"])
print(pixels.describe().loc[["mean", "min", "max", "std"]].round(2))
cv2.imwrite("outputs/lab1_caption.png", caption)
print("Saved outputs/lab1_caption.png")


##############################################################################
# LAB 2 — INTENSITY TRANSFORMATIONS (MEDICAL-IMAGING STYLE)
##############################################################################
# Lab 2 improved an X-ray, fused CT + MRI, and enhanced an echocardiogram video. Here the
# grayscale sample plays the role of the scan.
#
# ============================================================================
# 2.1 Histogram equalization
# ============================================================================
# Concept: A histogram counts how many pixels have each brightness. Equalization spreads the
# brightness values over the full 0–255 range.
#
# Why: Low-contrast scans (X-ray) become clearer, hidden details appear.
equalized = cv2.equalizeHist(gray)
h1 = cv2.calcHist([gray], [0], None, [256], [0, 256])
h2 = cv2.calcHist([equalized], [0], None, [256], [0, 256])
show([gray, equalized], ["Original gray", "Histogram equalized"], cols=2)
plt.figure(figsize=(10, 3))
plt.plot(h1, label="before"); plt.plot(h2, label="after"); plt.legend(); plt.title("Histograms"); plt.show()


# ============================================================================
# 2.2 False-color heatmap and 2.3 gray-world color balance
# ============================================================================
# Concept: applyColorMap turns gray levels into colors (JET: blue=dark → red=bright; BONE: bluish-
# gray). Gray-world color balance scales each channel so all channels have the same average.
#
# Why: Our eyes see small differences in color better than in gray. Color balance removes the
# strong color cast a colormap (or bad lighting) creates.
def color_balance(image):
    """Gray-world: make the mean of B, G and R equal."""
    f = image.astype(np.float32)
    means = f.mean(axis=(0, 1))
    scale = means.mean() / (means + 1e-6)
    return np.clip(f * scale, 0, 255).astype(np.uint8)

heat_jet  = cv2.applyColorMap(equalized, cv2.COLORMAP_JET)
heat_bone = cv2.applyColorMap(equalized, cv2.COLORMAP_BONE)
balanced  = color_balance(heat_jet)
print("Channel means before:", heat_jet.mean(axis=(0, 1)).round(1), "after:", balanced.mean(axis=(0, 1)).round(1))
show([heat_jet, heat_bone, balanced], ["JET heatmap", "BONE colormap", "JET + color balance"], cols=3)


# ============================================================================
# 2.4 Keep only the brightest ("densest tissue") region
# ============================================================================
# Concept: Threshold at a high value to build a mask, then bitwise_and to keep only those pixels.
#
# Why: In an X-ray the brightest pixels are bone/dense tissue — we isolate just them.
_, dense_mask = cv2.threshold(equalized, 200, 255, cv2.THRESH_BINARY)
dense_only = cv2.bitwise_and(equalized, equalized, mask=dense_mask)
show([dense_mask, dense_only], ["Mask (pixels > 200)", "Brightest region only"], cols=2)


# ============================================================================
# 2.5 Log transform and 2.6 power-law (gamma) transform
# ============================================================================
# Concept:
# * Log: s = c · log(1 + r) with c = 255 / log(1 + max). It stretches dark values and squeezes
#   bright ones.
# * Gamma: s = 255 · (r/255)^γ. γ < 1 brightens (shows soft tissue), γ > 1 darkens (reduces too-
#   bright noise).
#
# Why: These reveal detail hidden in dark or bright parts of a scan.
def log_transform(image):
    f = image.astype(np.float32)
    if f.max() == 0: return np.zeros_like(image)
    c = 255 / np.log1p(f.max())
    return np.uint8(np.clip(c * np.log1p(f), 0, 255))

def power_law(image, gamma):
    return np.uint8(255 * (image / 255.0) ** gamma)

show([gray, log_transform(gray), power_law(gray, 0.6), power_law(gray, 1.5)],
     ["Original", "Log transform", "Gamma 0.6 (brighter)", "Gamma 1.5 (darker)"])


# ============================================================================
# 2.7 Multi-modal image fusion (CT + MRI idea)
# ============================================================================
# Concept: Two aligned scans of the same thing (e.g. CT shows bone edges, MRI shows soft tissue)
# are equalized, colored differently, then mixed with addWeighted. Sizes must match, so we resize
# if needed.
#
# Why: One fused image shows information from both scans. A higher weight is given to the scan
# with the sharper structure.
#
# Here: *modality 1* = grayscale sample (structure), *modality 2* = a smoothed, inverted version
# (stands in for the second scanner).
mod1 = gray
mod2 = cv2.resize(cv2.GaussianBlur(255 - gray, (9, 9), 0), (W // 2, H // 2))   # different size on purpose
if mod1.shape != mod2.shape:
    mod2 = cv2.resize(mod2, (mod1.shape[1], mod1.shape[0]))
    print("Second modality resized to match the first.")
c1 = cv2.applyColorMap(cv2.equalizeHist(mod1), cv2.COLORMAP_BONE)
c2 = cv2.applyColorMap(cv2.equalizeHist(mod2), cv2.COLORMAP_JET)
fused = cv2.addWeighted(c1, 0.65, c2, 0.35, 0)
fused_final = power_law(log_transform(fused), 0.9)
show([c1, c2, fused, fused_final], ["Modality 1 (BONE)", "Modality 2 (JET)", "Weighted fusion", "Fusion + log + gamma"])


# ============================================================================
# 2.8 Video processing frame by frame (echocardiogram idea)
# ============================================================================
# Concept: A video is a sequence of images. cv2.VideoCapture reads frames in a while loop. Each
# frame goes through the same pipeline (gray → equalize → JET → balance → log → gamma). Panels are
# resized without distortion (keep aspect ratio, pad with black), labelled, and put side by side
# with cv2.hconcat.
#
# Why: Real-time enhancement of ultrasound/webcam video. On your own PC you would show each frame
# with cv2.imshow(...) and stop with cv2.waitKey(25) & 0xFF == ord('q'); in a notebook we save and
# plot frames instead.
#
# First we create a short test video from the sample image (it slowly zooms and changes
# brightness).
def resize_keep_aspect(image, tw, th):
    h, w = image.shape[:2]
    s = min(tw / w, th / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    small = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((th, tw, 3), np.uint8)
    x0, y0 = (tw - nw) // 2, (th - nh) // 2
    canvas[y0:y0+nh, x0:x0+nw] = small
    return canvas

# 1) make a test video from the sample image
VIDEO = "outputs/test_video.avi"
writer = cv2.VideoWriter(VIDEO, cv2.VideoWriter_fourcc(*"MJPG"), 10, (W, H))
for i in range(30):
    z = 1 + i * 0.01
    Mz = cv2.getRotationMatrix2D((W/2, H/2), 0, z)
    frame = cv2.warpAffine(img, Mz, (W, H))
    frame = cv2.convertScaleAbs(frame, alpha=0.6 + i * 0.01, beta=0)   # darker video
    writer.write(frame)
writer.release()

# 2) read it back and enhance every frame
cap = cv2.VideoCapture(VIDEO)
if not cap.isOpened():
    raise FileNotFoundError(VIDEO)
print("FPS:", cap.get(cv2.CAP_PROP_FPS), "| frames:", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
saved, count = [], 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    enhanced = power_law(log_transform(color_balance(cv2.applyColorMap(cv2.equalizeHist(g), cv2.COLORMAP_JET))), 1.3)
    raw_d = resize_keep_aspect(frame, 320, 240)
    enh_d = resize_keep_aspect(enhanced, 320, 240)
    cv2.putText(raw_d, "RAW", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(enh_d, "ENHANCED", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    side_by_side = cv2.hconcat([raw_d, enh_d])
    if count in (0, 29):
        saved.append(side_by_side)
    if count == 0:
        cv2.imwrite("outputs/lab2_video_first_frame.png", side_by_side)
    count += 1
cap.release()
print("Processed frames:", count)
show(saved, ["Frame 0", "Frame 29"], cols=1, size=6)


##############################################################################
# LAB 3 — GEOMETRIC TRANSFORMATIONS WITH MATRICES
##############################################################################
# Every geometric transform moves pixel positions using a matrix. OpenCV's warpAffine needs a 2×3
# matrix; warpPerspective takes a full 3×3 matrix.
#
# ============================================================================
# 3.1 Scaling: 2×2 matrix → 3×3 homogeneous matrix, about the centre vs growing the canvas
# ============================================================================
# Concept: A 2×2 scale matrix [[sx,0],[0,sy]] scales around the top-left corner (0,0). To scale
# around the centre we add a shift tx=(1-sx)·cx, ty=(1-sy)·cy. Adding a third row [0,0,1] makes it
# a 3×3 homogeneous matrix, so the shift fits in the same matrix.
#
# Why: Option A keeps the same window size (a zoom). Option B makes the canvas bigger so nothing
# is cut off (a fingerprint enlarged for analysis).
sx = sy = 2.0
S2 = np.array([[sx, 0], [0, sy]], np.float32)
cx, cy = (W - 1) / 2, (H - 1) / 2
M_zoom = np.array([[sx, 0, (1 - sx) * cx],
                   [0, sy, (1 - sy) * cy],
                   [0, 0, 1]], np.float32)
zoom_same = cv2.warpAffine(img, M_zoom[:2], (W, H), flags=cv2.INTER_CUBIC)   # 2x3 for warpAffine

new_W, new_H = int(W * sx), int(H * sy)
M_grow = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], np.float32)
zoom_grow = cv2.warpAffine(img, M_grow[:2], (new_W, new_H), flags=cv2.INTER_CUBIC)
print("2x2 S =\n", S2, "\n3x3 centred S =\n", M_zoom)
print("Canvas A:", (W, H), " Canvas B:", (new_W, new_H))
show([img, zoom_same, zoom_grow], ["Original", "A: 2x about centre (same canvas)", "B: 2x, canvas grown"], cols=3)


# ============================================================================
# 3.2 Rotation without cutting corners
# ============================================================================
# Concept: Rotation matrix R = [[cosθ, -sinθ],[sinθ, cosθ]]. After rotating, the image needs a
# bigger canvas: new_w = |w·cosθ| + |h·sinθ|, new_h = |h·cosθ| + |w·sinθ|. We then shift the
# matrix so the image sits in the middle.
#
# Why: Straightening a satellite or scanned image without losing its corners.
theta_deg = -45
t = math.radians(theta_deg)
R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
nw = math.ceil(abs(W * math.cos(t)) + abs(H * math.sin(t)))
nh = math.ceil(abs(H * math.cos(t)) + abs(W * math.sin(t)))
M = cv2.getRotationMatrix2D((W / 2, H / 2), theta_deg, 1.0)
M[0, 2] += (nw - W) / 2          # shift to centre of new canvas
M[1, 2] += (nh - H) / 2
rot_full = cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_CUBIC)
print("2x2 R =\n", R.round(3), "\nNew size:", nw, "x", nh)
show([img, rot_full], ["Original", "Rotated -45°, full canvas"], cols=2)


# ============================================================================
# 3.3 Shear (skew correction)
# ============================================================================
# Concept: Horizontal shear [[1, k],[0, 1]] moves each row sideways by k·y. The width grows, so we
# compute the new width from the extreme x values and shift by -min_x.
#
# Why: A barcode or text printed at a slant is straightened by a shear in the opposite direction.
k = -0.30
min_x = min(0.0, k * H)
max_x = max(float(W), W + k * H)
new_w = int(np.ceil(max_x - min_x))
M_shear = np.array([[1, k, -min_x], [0, 1, 0]], np.float32)
sheared = cv2.warpAffine(img, M_shear, (new_w, H), flags=cv2.INTER_CUBIC)
print("2x3 shear matrix:\n", M_shear)
show([img, sheared], ["Original", f"Horizontal shear k={k}"], cols=2)


# ============================================================================
# 3.4 Translation with a 3×3 matrix
# ============================================================================
# Concept: T = [[1,0,tx],[0,1,ty],[0,0,1]] slides the image. A 3×3 matrix can be applied with
# warpPerspective.
#
# Why: Translation cannot be written as a 2×2 multiplication — this is exactly why the 3rd
# (homogeneous) coordinate is used.
tx, ty = 150, 80
T = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], np.float32)
translated = cv2.warpPerspective(img, T, (W + tx, H + ty))
print("T =\n", T)
show([img, translated], ["Original", f"Translated by ({tx}, {ty})"], cols=2)


# ============================================================================
# 3.5 Rigid transform (rotate + translate) and 3.6 similarity transform (scale + rotate + translate)
# ============================================================================
# Concept: Combine matrices by multiplying them: M = T @ R (rigid) and M = T @ R @ S (similarity).
# The right-most matrix is applied first. We transform the 4 image corners to find how big the
# output must be, then shift if any corner is negative.
#
# Why: Aligning a chip/board (rigid: shape and size kept) or fixing a blueprint (similarity: size
# changes, shape kept).
def mat_R(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)
def mat_T(tx, ty): return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], np.float32)
def mat_S(s):      return np.array([[s, 0, 0], [0, s, 0], [0, 0, 1]], np.float32)

def warp_fit(image, M):
    """Apply 3x3 M and grow/shift the canvas so the whole result is visible."""
    h, w = image.shape[:2]
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float32).T
    tc = M @ corners
    min_x, min_y = tc[0].min(), tc[1].min()
    M = M.copy()
    M[0, 2] += -min_x if min_x < 0 else 0
    M[1, 2] += -min_y if min_y < 0 else 0
    out_w = int(math.ceil(tc[0].max() + max(0, -min_x)))
    out_h = int(math.ceil(tc[1].max() + max(0, -min_y)))
    return cv2.warpPerspective(image, M, (out_w, out_h)), M

rigid, M_rigid = warp_fit(img, mat_T(120, 60) @ mat_R(-30))
similar, M_sim = warp_fit(img, mat_T(100, 80) @ mat_R(25) @ mat_S(1.5))
print("Rigid T@R =\n", M_rigid.round(3))
print("Similarity T@R@S =\n", M_sim.round(3))
show([rigid, similar], ["Rigid: rotate -30°, then move", "Similarity: scale 1.5, rotate 25°, move"], cols=2)


# ============================================================================
# 3.7 Affine transform by solving equations (3 point pairs)
# ============================================================================
# Concept: An affine map has 6 unknowns: X = a·x + b·y + tx, Y = c·x + d·y + ty. Each point pair
# gives 2 equations, so 3 pairs give 6 equations. We solve A·p = B with np.linalg.solve, and
# compare with OpenCV's getAffineTransform.
#
# Why: Fixing a "glitched" photo when we know where 3 points should go.
src = np.float32([[100, 100], [300, 100], [100, 300]])
dst = np.float32([[120, 80], [350, 120], [100, 350]])
A, B = [], []
for (x, y), (X, Y) in zip(src, dst):
    A.append([x, y, 1, 0, 0, 0]); B.append(X)
    A.append([0, 0, 0, x, y, 1]); B.append(Y)
p = np.linalg.solve(np.array(A, float), np.array(B, float))
M_aff = p.reshape(2, 3).astype(np.float32)
print("Solved by hand:\n", M_aff.round(4))
print("cv2.getAffineTransform:\n", cv2.getAffineTransform(src, dst).round(4))
affine_img = cv2.warpAffine(img, M_aff, (W, H))
show([img, affine_img], ["Original", "Affine (3 point pairs)"], cols=2)


# ============================================================================
# 3.8 Perspective transform: bird's-eye view (4 point pairs)
# ============================================================================
# Concept: A homography (3×3, 8 unknowns) needs 4 point pairs. Order must match: top-left, top-
# right, bottom-right, bottom-left. getPerspectiveTransform finds the matrix, warpPerspective
# applies it.
#
# Why: Turning an angled photo of sidewalk art / a document into a flat top-down square.
n = 400
src4 = np.float32([[150, 120], [400, 140], [480, 450], [60, 430]])   # a slanted region in the photo
dst4 = np.float32([[0, 0], [n - 1, 0], [n - 1, n - 1], [0, n - 1]])
Hb = cv2.getPerspectiveTransform(src4, dst4)
birds_eye = cv2.warpPerspective(img, Hb, (n, n))
marked = img.copy()
cv2.polylines(marked, [src4.astype(np.int32)], True, (0, 255, 0), 3)
print("Homography:\n", Hb.round(4))
show([marked, birds_eye], ["Chosen 4 corners", "Bird's-eye view 400x400"], cols=2)


# ============================================================================
# 3.9 Panorama from two overlapping images (manual homography)
# ============================================================================
# Concept:
# 1. Find matching points in both images (here we know them because we cut both views from the
#   sample).
# 2. findHomography(p2, p1, RANSAC) maps image 2 into image 1's coordinates (RANSAC ignores wrong
#   pairs).
# 3. Transform image 2's corners with perspectiveTransform to find the full panorama box.
# 4. Add a translation so nothing is negative, warp image 2, paste image 1, and average pixels
#   where both overlap (masks).
#
# Why: Stitching left and right photos of a stadium into one wide image.
offset = int(W * 0.4)
left  = img[:, :int(W * 0.65)]
right = img[:, offset:]
h1, w1 = left.shape[:2]; h2, w2 = right.shape[:2]
p1 = np.float32([[250, 100], [300, 100], [300, 400], [250, 400], [280, 250]])   # points in left
p2 = p1 - np.float32([offset, 0])                                                 # same points in right
p2[4] += 40   # one deliberately wrong pair -> RANSAC should reject it
Hp, inl = cv2.findHomography(p2, p1, cv2.RANSAC, 3.0)
print("Inlier flags:", inl.ravel())
c2 = cv2.perspectiveTransform(np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2), Hp).reshape(-1, 2)
allp = np.vstack([np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]), c2])
min_x, min_y = np.floor(allp.min(0)).astype(int)
max_x, max_y = np.ceil(allp.max(0)).astype(int)
Tp = np.array([[1, 0, -min_x], [0, 1, -min_y], [0, 0, 1]], np.float64)
out_w, out_h = max_x - min_x, max_y - min_y
pano2 = cv2.warpPerspective(right, Tp @ Hp, (out_w, out_h))
mask2 = cv2.warpPerspective(np.full((h2, w2), 255, np.uint8), Tp @ Hp, (out_w, out_h)) > 0
pano1 = np.zeros_like(pano2); mask1 = np.zeros((out_h, out_w), bool)
pano1[-min_y:-min_y + h1, -min_x:-min_x + w1] = left
mask1[-min_y:-min_y + h1, -min_x:-min_x + w1] = True
final = pano2.copy()
final[mask1 & ~mask2] = pano1[mask1 & ~mask2]
both = mask1 & mask2
final[both] = (0.5 * pano1[both].astype(np.float32) + 0.5 * pano2[both]).astype(np.uint8)
show([left, right, final], ["Image 1 (left)", "Image 2 (right)", "Panorama"], cols=3)


# ============================================================================
# 3.10 Put a picture inside a frame on a wall
# ============================================================================
# Concept: Map the 4 corners of the picture to the 4 inner corners of a frame with a homography.
# Warp a white mask the same way, erode it a little (so the frame border stays visible), then copy
# picture pixels only where the mask is on.
#
# Why: Virtual advertising, AR posters, "painting in a museum frame".
wall = np.full((450, 700, 3), (180, 200, 215), np.uint8)              # plain wall
frame_pts = np.float32([[300, 70], [560, 100], [550, 380], [290, 400]])  # a slightly slanted frame
cv2.polylines(wall, [frame_pts.astype(np.int32)], True, (40, 30, 20), 14)
src_c = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
Hf = cv2.getPerspectiveTransform(src_c, frame_pts)
warped = cv2.warpPerspective(img, Hf, (wall.shape[1], wall.shape[0]))
mask = cv2.warpPerspective(np.full((H, W), 255, np.uint8), Hf, (wall.shape[1], wall.shape[0]))
mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=6)
result = wall.copy()
result[mask > 0] = warped[mask > 0]
show([wall, result], ["Wall with empty frame", "Picture fitted in frame"], cols=2, size=5)


##############################################################################
# LAB 4 — EXTRA CONCEPTS FROM THE THEORY NOTES
##############################################################################
# The zip has no Lab 4 folder. The two *Theory notes* PDFs list topics that do not appear in any
# lab code (features, convolution filters, morphology, etc.), and the Others folder uses a few
# more functions. They are all covered here so nothing is missed. (Segmentation, which the notes
# also list under Lab 4, is fully covered in Lab 5 below.)
#
# ============================================================================
# 4.1 Convolution and filters (box, Gaussian, sharpen, emboss, median, bilateral)
# ============================================================================
# Concept: Convolution slides a small matrix (kernel) over the image, multiplies and adds.
# cv2.filter2D applies any kernel. getGaussianKernel builds the Gaussian weights. Median blur
# takes the middle value (great for salt-and-pepper noise). Bilateral blurs but keeps edges sharp.
#
# Why: Smoothing removes noise, sharpening boosts detail, emboss gives a 3D look; choosing the
# right filter matters before any detection.
box = np.ones((5, 5), np.float32) / 25
g1d = cv2.getGaussianKernel(5, 1.0)
gauss_k = g1d @ g1d.T                                # 2D Gaussian kernel
sharpen = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)
emboss  = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], np.float32)
print("Gaussian kernel 5x5:\n", gauss_k.round(3))

noisy = gray.copy()
rng = np.random.default_rng(0)
pts = rng.integers(0, noisy.size, 4000)
noisy.flat[pts[:2000]] = 0; noisy.flat[pts[2000:]] = 255      # salt-and-pepper noise
show([cv2.filter2D(gray, -1, box), cv2.filter2D(gray, -1, gauss_k), cv2.filter2D(gray, -1, sharpen),
      cv2.filter2D(gray, -1, emboss), noisy, cv2.medianBlur(noisy, 5), cv2.GaussianBlur(noisy, (5, 5), 0),
      cv2.bilateralFilter(img, 9, 75, 75)],
     ["Box blur", "Gaussian kernel", "Sharpen", "Emboss", "Salt & pepper noise", "Median blur (fixes it)",
      "Gaussian blur (smears it)", "Bilateral (edges kept)"])


# ============================================================================
# 4.2 Edge detectors: Sobel, Scharr, Laplacian / LoG
# ============================================================================
# Concept: Sobel measures change in x (Gx) and y (Gy); edge strength = sqrt(Gx² + Gy²). Scharr is
# a more accurate 3×3 version. LoG = Gaussian blur then Laplacian (2nd derivative; edges are where
# it crosses zero). convertScaleAbs turns negative float results into a viewable 0–255 image.
#
# Why: Edges are the outlines of objects — the input for Hough, contours and many features.
gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
mag = np.sqrt(gx**2 + gy**2)
mag_u8 = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
scharr = cv2.convertScaleAbs(cv2.Scharr(gray, cv2.CV_64F, 1, 0))
log_img = cv2.convertScaleAbs(cv2.Laplacian(cv2.GaussianBlur(gray, (5, 5), 1.4), cv2.CV_64F))
show([cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy), mag_u8, scharr, log_img],
     ["Sobel Gx", "Sobel Gy", "Gradient magnitude", "Scharr x", "LoG (Laplacian of Gaussian)"], cols=5, size=3.2)


# ============================================================================
# 4.3 Harris corners
# ============================================================================
# Concept: A corner is a point where brightness changes in both directions. cv2.cornerHarris gives
# a corner score per pixel; we mark pixels with a high score.
#
# Why: Corners are stable points for matching and tracking.
harris = cv2.cornerHarris(np.float32(gray), blockSize=2, ksize=3, k=0.04)
corners_img = img.copy()
corners_img[harris > 0.01 * harris.max()] = (0, 0, 255)
print("Corner pixels found:", int((harris > 0.01 * harris.max()).sum()))
show(corners_img, "Harris corners (red)")


# ============================================================================
# 4.4 HOG (Histogram of Oriented Gradients) and 4.5 LBP (Local Binary Pattern)
# ============================================================================
# Concept:
# * HOG: split the image into cells (8×8), make a histogram of gradient directions in each cell,
#   normalise over blocks → one long feature vector (shape description).
# * LBP: compare each pixel with its 8 neighbours → a binary code; the histogram of codes
#   describes texture.
#
# Why: Classic hand-made features for pedestrian detection (HOG) and texture classification (LBP).
from skimage.feature import hog, local_binary_pattern
small = cv2.resize(gray, (256, int(256 * H / W)))
features, hog_img = hog(small, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)
lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
lbp_hist, _ = np.histogram(lbp, bins=np.arange(0, 11), density=True)
print("HOG feature vector length:", len(features))
print("LBP histogram (10 bins):", lbp_hist.round(3))
show([small, (hog_img / hog_img.max() * 255).astype(np.uint8), (lbp / lbp.max() * 255).astype(np.uint8)],
     ["Input", "HOG visualisation", "LBP codes"], cols=3)


# ============================================================================
# 4.6 Color histogram, and 4.7 HED / HIG (edge-direction and gradient histograms)
# ============================================================================
# Concept:
# * Color histogram (calcHist with 8×8×8 bins) counts which colors appear → a 512-number global
#   feature.
# * HED = histogram of edge directions (arctan2(Gy, Gx)), HIG = histogram of gradient strengths.
#
# Why: Simple global features to compare or classify whole images.
hist3d = cv2.calcHist([img], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
color_feature = cv2.normalize(hist3d, None).flatten()
orientation = (np.degrees(np.arctan2(gy, gx)) + 360) % 360
strong = mag > 50                                      # only real edges
hed, _ = np.histogram(orientation[strong], bins=8, range=(0, 360))
hig, _ = np.histogram(mag[strong], bins=8)
print("Color feature length:", color_feature.shape[0])
fig, ax = plt.subplots(1, 3, figsize=(15, 3.5))
for i, c in enumerate(("b", "g", "r")):
    ax[0].plot(cv2.calcHist([img], [i], None, [256], [0, 256]), color=c)
ax[0].set_title("Per-channel color histogram")
ax[1].bar(range(8), hed); ax[1].set_title("HED: edge directions (45° bins)")
ax[2].bar(range(8), hig); ax[2].set_title("HIG: gradient strengths")
plt.tight_layout(); plt.show()


# ============================================================================
# 4.8 Morphology: erosion, dilation, opening, closing, gradient
# ============================================================================
# Concept: Work on binary shapes with a structuring element (small shape, getStructuringElement).
# * Erode shrinks white areas, dilate grows them.
# * Opening = erode then dilate → removes small white noise.
# * Closing = dilate then erode → fills small black holes.
# * Gradient = dilate − erode → outline.
#
# Why: Cleaning masks after thresholding — used in watershed, HSV masks, document detection and
# motion detection.
_, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
show([bw, cv2.erode(bw, kernel), cv2.dilate(bw, kernel), cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel),
      cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel), cv2.morphologyEx(bw, cv2.MORPH_GRADIENT, kernel)],
     ["Binary (Otsu)", "Erode", "Dilate", "Opening", "Closing", "Gradient (outline)"], cols=6, size=2.8)


# ============================================================================
# 4.9 Contrast stretching, piecewise transform, fast gamma with a lookup table (LUT)
# ============================================================================
# Concept:
# * Contrast stretching maps the darkest value to 0 and the brightest to 255 (cv2.normalize with
#   MINMAX).
# * Piecewise linear transform uses different straight lines for dark / middle / bright ranges.
# * A LUT pre-computes the answer for all 256 values once; cv2.LUT then just looks them up (very
#   fast).
#
# Why: Fix dull images quickly; LUTs are used for real-time video.
dull = cv2.convertScaleAbs(gray, alpha=0.4, beta=60)                 # make a low-contrast version
stretched = cv2.normalize(dull, None, 0, 255, cv2.NORM_MINMAX)
r = np.arange(256)
piece = np.interp(r, [0, 70, 180, 255], [0, 30, 230, 255]).astype(np.uint8)   # piecewise curve
gamma_lut = np.array([255 * (i / 255) ** 0.5 for i in r], np.uint8)
print("Dull range:", dull.min(), "-", dull.max(), "| stretched range:", stretched.min(), "-", stretched.max())
show([dull, stretched, cv2.LUT(dull, piece), cv2.LUT(gray, gamma_lut)],
     ["Low contrast", "Contrast stretched", "Piecewise transform", "Gamma 0.5 via LUT"])


# ============================================================================
# 4.10 Fourier transform (frequency view)
# ============================================================================
# Concept: The 2D FFT shows which patterns (slow/large or fast/fine) are in an image. The
# magnitude has a huge range, so we display log(1 + magnitude) — a real use of the log transform.
#
# Why: Frequency filtering, compression ideas, and seeing repeating patterns/noise.
F = np.fft.fftshift(np.fft.fft2(gray))
spectrum = np.log1p(np.abs(F))
mask_lp = np.zeros_like(gray, np.float32)
cv2.circle(mask_lp, (W // 2, H // 2), 30, 1, -1)                   # keep only low frequencies
low_pass = np.abs(np.fft.ifft2(np.fft.ifftshift(F * mask_lp)))
show([gray, cv2.normalize(spectrum, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
      cv2.normalize(low_pass, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)],
     ["Image", "log magnitude spectrum", "Low-pass filtered"], cols=3)


# ============================================================================
# 4.11 Active contour (snake)
# ============================================================================
# Concept: A snake is a closed curve that moves step by step towards strong edges while staying
# smooth.
#
# Why: Refining object boundaries (e.g. organ outlines) and tracking shapes.
from skimage.segmentation import active_contour
from skimage.filters import gaussian
s = np.linspace(0, 2 * np.pi, 200)
init = np.array([H * 0.32 + 110 * np.sin(s), W * 0.45 + 110 * np.cos(s)]).T   # (row, col) circle
snake = active_contour(gaussian(gray, 3, preserve_range=False), init, alpha=0.015, beta=10, gamma=0.001)
plt.figure(figsize=(5, 5)); plt.imshow(gray, cmap="gray")
plt.plot(init[:, 1], init[:, 0], "--r", label="start")
plt.plot(snake[:, 1], snake[:, 0], "-b", lw=2, label="final snake")
plt.legend(); plt.axis("off"); plt.title("Active contour"); plt.show()


# ============================================================================
# 4.12 ORB features with a brute-force matcher
# ============================================================================
# Concept: ORB is a fast, free alternative to SIFT with binary descriptors, compared using Hamming
# distance in BFMatcher. drawKeypoints shows the detected points (size + orientation).
#
# Why: When speed matters more than maximum accuracy (mobile, real-time). SIFT vs ORB: SIFT = more
# robust, ORB = much faster.
orb = cv2.ORB_create(500)
rot_scene = cv2.warpAffine(img, cv2.getRotationMatrix2D((W / 2, H / 2), 30, 0.8), (W, H))
kp1, d1 = orb.detectAndCompute(gray, None)
kp2, d2 = orb.detectAndCompute(cv2.cvtColor(rot_scene, cv2.COLOR_BGR2GRAY), None)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
matches = sorted(bf.match(d1, d2), key=lambda m: m.distance)
print("ORB keypoints:", len(kp1), len(kp2), "| matches:", len(matches))
kp_img = cv2.drawKeypoints(img, kp1, None, color=(0, 255, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
match_img = cv2.drawMatches(img, kp1, rot_scene, kp2, matches[:40], None, flags=2)
show([kp_img, match_img], ["ORB keypoints", "Best 40 ORB matches"], cols=2, size=6)


##############################################################################
# LAB 5 — IMAGE SEGMENTATION
##############################################################################
# Segmentation = splitting an image into meaningful regions (object vs background, or one region
# per object).
#
# ============================================================================
# 5.1 Global thresholds vs adaptive threshold under uneven lighting
# ============================================================================
# Concept: We add a light gradient (one side dark, other side bright) to imitate a badly lit
# document. Three global thresholds each fail somewhere; the adaptive threshold follows the local
# lighting.
#
# Why: Documents, sudoku photos and receipts are rarely lit evenly.
light = np.tile(np.linspace(0.35, 1.3, W), (H, 1))               # dark left -> bright right
uneven = np.clip(gray * light, 0, 255).astype(np.uint8)
thresholds = [80, 120, 160]
globals_ = [cv2.threshold(uneven, t, 255, cv2.THRESH_BINARY)[1] for t in thresholds]
adaptive = cv2.adaptiveThreshold(uneven, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
show([uneven] + globals_ + [adaptive], ["Uneven lighting"] + [f"Global T={t}" for t in thresholds] + ["Adaptive (11, C=2)"], cols=5, size=3.2)


# ============================================================================
# 5.2 Adaptive threshold parameter study (Mean vs Gaussian, block size, C)
# ============================================================================
# Concept: blockSize = size of the neighbourhood (odd). C is subtracted from the local
# mean/weighted mean. Mean uses a plain average; Gaussian gives more weight to nearby pixels.
#
# Why: Too small a block → noisy, broken strokes. Too large → not local anymore. Bigger C → fewer
# black pixels.
configs = [("Mean", cv2.ADAPTIVE_THRESH_MEAN_C, 7, 2), ("Mean", cv2.ADAPTIVE_THRESH_MEAN_C, 15, 5),
           ("Mean", cv2.ADAPTIVE_THRESH_MEAN_C, 31, 10), ("Gaussian", cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 7, 2),
           ("Gaussian", cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 15, 5), ("Gaussian", cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 31, 10)]
results = [cv2.adaptiveThreshold(uneven, 255, m, cv2.THRESH_BINARY, b, c) for _, m, b, c in configs]
show(results, [f"{n} b={b} C={c}" for n, _, b, c in configs], cols=3)


# ============================================================================
# 5.3 Otsu's automatic threshold, and CLAHE
# ============================================================================
# Concept: Otsu looks at the histogram and picks the threshold that best separates two groups
# (works best with two humps = *bimodal*). CLAHE (Contrast Limited Adaptive Histogram
# Equalization) equalizes small tiles separately, with a clip limit so noise is not over-boosted.
#
# Why: No need to guess a threshold. CLAHE changes the histogram, so Otsu picks a different value.
def otsu(x):
    return cv2.threshold(x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
t1, m1 = otsu(gray)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
clahe_img = clahe.apply(gray)
t2, m2 = otsu(clahe_img)
print(f"Otsu threshold: original={t1:.1f}, after CLAHE={t2:.1f}")
fig, ax = plt.subplots(1, 5, figsize=(20, 3.8))
ax[0].imshow(gray, cmap="gray"); ax[0].set_title("Original")
ax[1].hist(gray.ravel(), 256, [0, 256]); ax[1].axvline(t1, color="red"); ax[1].set_title("Histogram + Otsu T")
ax[2].imshow(m1, cmap="gray"); ax[2].set_title(f"Otsu T={t1:.0f}")
ax[3].imshow(clahe_img, cmap="gray"); ax[3].set_title("CLAHE")
ax[4].imshow(m2, cmap="gray"); ax[4].set_title(f"CLAHE + Otsu T={t2:.0f}")
for a in ax[[0, 2, 3, 4]]: a.axis("off")
plt.tight_layout(); plt.show()


# ============================================================================
# 5.4 HSV color segmentation (inRange)
# ============================================================================
# Concept: HSV = Hue (which color), Saturation (how strong), Value (how bright). inRange keeps
# pixels between a lower and upper HSV bound. Red sits at both ends of the hue circle (0–10 and
# 170–180), so we join two masks with bitwise_or. A too-narrow range misses real pixels;
# opening/closing cleans the mask.
#
# Why: Color separates objects better than brightness alone (e.g. picking yellow Smarties, or the
# red parts here).
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
restrictive = cv2.inRange(hsv, np.array([0, 170, 150]), np.array([6, 255, 255]))
red1 = cv2.inRange(hsv, np.array([0, 100, 70]), np.array([10, 255, 255]))
red2 = cv2.inRange(hsv, np.array([170, 100, 70]), np.array([180, 255, 255]))
final_mask = cv2.bitwise_or(red1, red2)
k3 = np.ones((3, 3), np.uint8)
final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, k3, iterations=1)
final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, k3, iterations=2)
extracted = cv2.bitwise_and(img, img, mask=final_mask)
print("Pixels kept -> restrictive:", cv2.countNonZero(restrictive), "| final:", cv2.countNonZero(final_mask))
show([img, restrictive, final_mask, extracted], ["Original", "Restrictive red range", "Final red mask (2 ranges)", "Extracted red"])


# ============================================================================
# 5.5 Canny edge detection and its two thresholds (hysteresis)
# ============================================================================
# Concept: Canny = (1) Gaussian blur, (2) gradients, (3) non-maximum suppression (thin edges), (4)
# hysteresis: pixels above *high* are strong edges; pixels between *low* and *high* are kept only
# if connected to a strong edge.
#
# Why: Gives thin, connected edges. Lower thresholds → more edges (and more noise); higher → only
# strong outlines.
blur = cv2.GaussianBlur(gray, (5, 5), 1)
pairs = [(30, 80), (50, 120), (50, 200)]
edges_list = [cv2.Canny(blur, lo, hi) for lo, hi in pairs]
for (lo, hi), e in zip(pairs, edges_list):
    print(f"Canny {lo}/{hi}: edge pixels = {cv2.countNonZero(e)}")
show([img] + edges_list, ["Original"] + [f"Canny {lo}/{hi}" for lo, hi in pairs])


# ============================================================================
# 5.6 Region growing (written by hand)
# ============================================================================
# Concept: Start at a seed pixel. Look at its neighbours (8-connected); add a neighbour if its
# intensity is within tolerance of the seed. Repeat with a queue (deque) until nothing new is
# added. Contours + boundingRect can first crop the useful area (as in the MRI task).
#
# Why: Segments one connected region (e.g. a tumour) from a single click. Different seeds give
# different regions; larger tolerance can leak into neighbouring tissue.
from collections import deque

def grow(im, seed, tol):
    h, w = im.shape
    mask = np.zeros((h, w), np.uint8)
    seen = np.zeros((h, w), bool)
    q = deque([seed])
    ref = int(im[seed])
    while q:
        r, c = q.popleft()
        if r < 0 or r >= h or c < 0 or c >= w or seen[r, c]:
            continue
        seen[r, c] = True
        if abs(int(im[r, c]) - ref) <= tol:
            mask[r, c] = 255
            q.extend([(r-1, c), (r+1, c), (r, c-1), (r, c+1), (r-1, c-1), (r-1, c+1), (r+1, c-1), (r+1, c+1)])
    return mask

small_g = cv2.GaussianBlur(cv2.resize(gray, (256, int(256 * H / W))), (5, 5), 0)
sh, sw = small_g.shape
seeds = [(int(0.15 * sh), int(0.80 * sw)), (int(0.70 * sh), int(0.30 * sw))]
tolerances = [5, 15, 30]
fig, ax = plt.subplots(2, 4, figsize=(15, 7.5))
for r, seed in enumerate(seeds):
    ax[r, 0].imshow(small_g, cmap="gray"); ax[r, 0].scatter(seed[1], seed[0], c="red", s=45)
    ax[r, 0].set_title(f"Seed {seed}"); ax[r, 0].axis("off")
    for c, tol in enumerate(tolerances, start=1):
        m = grow(small_g, seed, tol)
        ax[r, c].imshow(m, cmap="gray", vmin=0, vmax=255)
        ax[r, c].set_title(f"tol={tol}, pixels={np.count_nonzero(m)}"); ax[r, c].axis("off")
plt.suptitle("Region growing: 2 seeds x 3 tolerances"); plt.tight_layout(); plt.show()


# ============================================================================
# 5.7 Marker-based watershed
# ============================================================================
# Concept: Think of the image as a landscape; water floods from markers, and walls (red lines) are
# built where floods meet. Steps:
# blur → Otsu (inverted) → opening (remove noise) → dilate = *sure background* → distance
# transform (distance to nearest background) → threshold it = *sure foreground* → *unknown* =
# background − foreground → connectedComponents gives one marker per object → watershed.
#
# Why: Separates touching objects (coins, cells) that one threshold would merge.
blur5 = cv2.GaussianBlur(gray, (5, 5), 0)
_, th = cv2.threshold(blur5, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
kernel = np.ones((3, 3), np.uint8)
opening = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=2)
sure_bg = cv2.dilate(opening, kernel, iterations=3)
dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
_, sure_fg = cv2.threshold(dist, 0.5 * dist.max(), 255, 0)
sure_fg = np.uint8(sure_fg)
unknown = cv2.subtract(sure_bg, sure_fg)
n_markers, markers = cv2.connectedComponents(sure_fg)
markers = markers + 1                 # background = 1, not 0
markers[unknown == 255] = 0           # 0 = "let watershed decide"
markers = cv2.watershed(img, markers)
ws = img.copy()
boundary = markers == -1
boundary[0, :] = boundary[-1, :] = False; boundary[:, 0] = boundary[:, -1] = False   # drop image border
ws[cv2.dilate(boundary.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (0, 0, 255)   # thicker lines to see them
regions = cv2.applyColorMap(np.uint8(markers * 37 % 255), cv2.COLORMAP_JET)          # one color per region
print("Foreground markers:", n_markers - 1, "| regions after watershed:", len(np.unique(markers)) - 1)
show([th, sure_bg, (dist / dist.max() * 255).astype(np.uint8), sure_fg, unknown, regions, ws],
     ["Otsu (inverted)", "Sure background", "Distance transform", "Sure foreground", "Unknown", "Regions (one color each)", "Watershed lines (red)"])


# ============================================================================
# 5.8 Watershed tuning: the distance-threshold fraction
# ============================================================================
# Concept: The sure-foreground threshold is a fraction of dist.max(). Small fraction → big cores,
# objects may merge. Large fraction → tiny cores, some objects may disappear.
#
# Why: Picking this value decides how many objects are separated. We record markers and regions
# for each value in a table.
rows, vis_list = [], []
for f in [0.3, 0.4, 0.5, 0.6]:
    _, fg = cv2.threshold(dist, f * dist.max(), 255, 0)
    fg = np.uint8(fg)
    unk = cv2.subtract(sure_bg, fg)
    n, m = cv2.connectedComponents(fg)
    m = m + 1; m[unk == 255] = 0
    m = cv2.watershed(img.copy(), m)
    separated = len([v for v in np.unique(m) if v > 1])
    vis = img.copy(); vis[cv2.dilate(np.uint8(m == -1), np.ones((3, 3), np.uint8)) > 0] = (0, 0, 255)
    vis_list.append(vis)
    rows.append({"fraction": f, "foreground markers": n - 1, "separated regions": separated})
print(pd.DataFrame(rows).to_string(index=False))
show(vis_list, [f"{r['fraction']} x max" for r in rows])


# ============================================================================
# 5.9 K-Means color segmentation
# ============================================================================
# Concept: Reshape the image to a list of pixels (N×3). K-Means groups them into K color clusters;
# each pixel is replaced by its cluster's center color. setRNGSeed makes results repeatable;
# KMEANS_PP_CENTERS picks smart starting centers.
#
# Why: Simplifies an image into its main color regions. Small K = strong simplification, larger K
# = closer to the original.
data_px = np.float32(img.reshape(-1, 3))
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
def kmeans_segment(K):
    cv2.setRNGSeed(42)
    _, labels, centers = cv2.kmeans(data_px, K, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    return np.uint8(centers)[labels.flatten()].reshape(img.shape)
km_results = {K: kmeans_segment(K) for K in [2, 4, 6]}
show([img] + list(km_results.values()), ["Original"] + [f"K={k}" for k in km_results])


# ============================================================================
# 5.10 Comparing segmentation approaches
# ============================================================================
#   Method | Assumes | Main parameter
#   Global threshold | object and background differ in brightness | threshold T
#   HSV threshold | target has a known color | H/S/V bounds
#   Canny | objects have clear outlines | low/high thresholds
#   K-Means | pixels form K color groups | K
#   Watershed | touching objects with markers | distance fraction
#
# Why: Pick the method that matches what makes your target different (brightness, color, edges, or
# shape).
_, global_mask = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)
canny_mask = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.0), 50, 120)
show([img, global_mask, final_mask, canny_mask, km_results[4]],
     ["Original", "Global T=150", "HSV (red)", "Canny 50/120", "K-Means K=4"], cols=5, size=3.2)
cv2.imwrite("outputs/lab5_kmeans_k4.png", km_results[4])


##############################################################################
# LAB 6 — HOUGH TRANSFORM, SIFT, WAVELETS, VIDEO ANALYSIS
##############################################################################
#
# ============================================================================
# 6.1 Hough lines + finding rectangles (screen / monitor detection)
# ============================================================================
# Concept: The Hough transform turns line detection into voting: every edge pixel votes for all
# lines through it; lines with many votes win.
# * HoughLines returns infinite lines as (ρ, θ).
# * HoughLinesP (probabilistic) returns line segments (x1, y1, x2, y2); minLineLength and
#   maxLineGap control them.
# Then we keep near-horizontal/vertical lines, close gaps (morphology), find contours (RETR_LIST
# also gives inner contours), simplify each with approxPolyDP (using arcLength), keep 4-corner
# shapes with a sensible area and aspect ratio, and remove duplicate boxes with IoU (overlap).
#
# *(.reshape(-1, 4) makes the result work on every OpenCV version.)*
#
# Why: Finding monitors, windows, doors, documents — anything rectangular.
edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
linesP = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60, minLineLength=40, maxLineGap=8)
lines_std = cv2.HoughLines(edges, 1, np.pi / 180, 150)
hv = img.copy()
for x1, y1, x2, y2 in (linesP.reshape(-1, 4) if linesP is not None else []):
    ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) % 180
    if ang < 10 or ang > 170 or 80 < ang < 100:                 # horizontal or vertical
        cv2.line(hv, (x1, y1), (x2, y2), (0, 255, 0), 2)
std_img = img.copy()
for rho, th_ in (lines_std.reshape(-1, 2)[:10] if lines_std is not None else []):
    a, b = np.cos(th_), np.sin(th_); x0, y0 = a * rho, b * rho
    cv2.line(std_img, (int(x0 - 1000 * b), int(y0 + 1000 * a)), (int(x0 + 1000 * b), int(y0 - 1000 * a)), (255, 0, 0), 2)

def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx)); iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter + 1e-6)

closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
cands = []
for c in contours:
    approx = cv2.approxPolyDP(c, 0.03 * cv2.arcLength(c, True), True)
    x, y, w, h = cv2.boundingRect(approx)
    if len(approx) == 4 and w * h > 1500 and 0.3 < w / h < 3.5 and w < 0.95 * W:
        cands.append((x, y, w, h))
cands.sort(key=lambda r: r[2] * r[3], reverse=True)
boxes = []
for r in cands:
    if all(iou(r, k) < 0.5 for k in boxes):
        boxes.append(r)
rect_img = img.copy()
for i, (x, y, w, h) in enumerate(sorted(boxes)):                 # sorted left-to-right
    cv2.rectangle(rect_img, (x, y), (x + w, y + h), (0, 255, 255), 3)
    cv2.putText(rect_img, f"#{i+1}", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
print("Line segments:", 0 if linesP is None else len(linesP), "| rectangle candidates kept:", len(boxes))
show([edges, std_img, hv, rect_img], ["Canny edges", "HoughLines (rho, theta)", "HoughLinesP horiz/vert", "Rectangles (4 corners)"])


# ============================================================================
# 6.2 SIFT + FLANN + Lowe's ratio test + RANSAC homography (asset tracking)
# ============================================================================
# Concept:
# * SIFT finds keypoints that survive scale and rotation (Difference-of-Gaussians extrema → keep
#   stable ones → assign orientation → 128-number descriptor = 4×4 cells × 8 directions).
# * FLANN quickly finds the 2 nearest descriptors (knnMatch, k=2).
# * Ratio test: keep a match only if best distance < 0.7 × second best (removes ambiguous
#   matches).
# * RANSAC homography keeps only geometrically consistent matches (inliers) and gives a matrix to
#   draw the object's outline in the scene.
#
# Why: Find a known object (a monitor, a logo, a book) in a new photo even if it is rotated,
# smaller or partly covered.
sift = cv2.SIFT_create()
ref = img[int(H * 0.1):int(H * 0.55), int(W * 0.25):int(W * 0.75)]          # the "asset" we look for
Ms = cv2.getRotationMatrix2D((W / 2, H / 2), 25, 0.7)
scene = cv2.warpAffine(img, Ms, (W, H), borderValue=(60, 60, 60))           # scene: rotated + smaller
kp1, des1 = sift.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), None)
kp2, des2 = sift.detectAndCompute(cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY), None)
flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
knn = flann.knnMatch(des1, des2, k=2)
good = [m for m, n2 in knn if m.distance < 0.7 * n2.distance]
print("Keypoints:", len(kp1), len(kp2), "| raw matches:", len(knn), "| after ratio test:", len(good))
located = scene.copy()
MIN_MATCHES = 10
if len(good) >= MIN_MATCHES:
    s_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    d_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    Hs, inliers = cv2.findHomography(s_pts, d_pts, cv2.RANSAC, 5.0)
    hr, wr = ref.shape[:2]
    box = cv2.perspectiveTransform(np.float32([[0, 0], [wr, 0], [wr, hr], [0, hr]]).reshape(-1, 1, 2), Hs)
    cv2.polylines(located, [np.int32(box)], True, (0, 255, 0), 3, cv2.LINE_AA)
    cv2.putText(located, f"FOUND ({int(inliers.sum())} inliers)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    print("RANSAC inliers:", int(inliers.sum()), "of", len(good))
match_vis = cv2.drawMatches(ref, kp1, scene, kp2, good[:50], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
show([match_vis, located], ["SIFT matches after ratio test", "Asset localised by homography"], cols=2, size=6)


# ============================================================================
# 6.3 Wavelets: denoising and anomaly detection (1D signal) + 2D image wavelet
# ============================================================================
# Concept: A wavelet transform splits a signal into a smooth part (approximation, slow behaviour)
# and detail parts (fast changes) at several scales.
# * DWT = discrete transform (compression, denoising). CWT = continuous (oscillating signals). WPT
#   = wavelet packets (more flexible split). Inverse transform rebuilds the signal.
# * Denoising: estimate noise from the finest details (σ = median(|d|)/0.6745), soft-threshold the
#   details, rebuild.
# * Anomalies: residual = signal − denoised; flag samples whose residual > 3.5 robust standard
#   deviations (MAD).
#
# We write a tiny Haar wavelet with NumPy so it always runs. With PyWavelets the lab code is
# coeffs = pywt.wavedec(signal, 'db4', level=4), pywt.threshold(d, t, mode='soft'),
# pywt.waverec(coeffs, 'db4').
#
# Why: Find sudden faults in sensor data; compress images (JPEG-2000 uses wavelets).
def haar_dwt(x):                       # one level
    a = (x[0::2] + x[1::2]) / np.sqrt(2); d = (x[0::2] - x[1::2]) / np.sqrt(2)
    return a, d
def haar_idwt(a, d):
    x = np.empty(a.size * 2); x[0::2] = (a + d) / np.sqrt(2); x[1::2] = (a - d) / np.sqrt(2)
    return x
def wavedec(x, level):
    details = []
    for _ in range(level):
        x, d = haar_dwt(x); details.append(d)
    return x, details
def waverec(a, details):
    for d in reversed(details):
        a = haar_idwt(a, d)
    return a
def soft(d, t):
    return np.sign(d) * np.maximum(np.abs(d) - t, 0)

# synthetic sensor signal: slow machine behaviour + noise + 3 injected anomalies
np.random.seed(0)
N = 1024; tt = np.arange(N)
signal = 2 * np.sin(2 * np.pi * tt / 256) + 0.3 * np.random.randn(N)
for pos, size in [(200, 4), (530, -5), (800, 3.5)]:
    signal[pos:pos + 3] += size

a, details = wavedec(signal, level=4)
sigma = np.median(np.abs(details[0])) / 0.6745                  # noise estimate
thr = sigma * np.sqrt(2 * np.log(N))                            # universal threshold
denoised = waverec(a, [soft(d, thr) for d in details])
residual = signal - denoised
mad = np.median(np.abs(residual - np.median(residual)))
robust_std = 1.4826 * mad
anomalies = np.where(np.abs(residual - np.median(residual)) > 3.5 * robust_std)[0]
print("Detected anomaly samples:", anomalies)

fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
ax[0].plot(signal, lw=0.8, label="signal"); ax[0].plot(denoised, lw=2, label="denoised"); ax[0].legend()
ax[0].set_title("Wavelet denoising (Haar, 4 levels, soft threshold)")
ax[1].plot(residual, lw=0.8); ax[1].scatter(anomalies, residual[anomalies], c="red", label="anomaly")
ax[1].axhline(3.5 * robust_std, ls="--", c="r"); ax[1].axhline(-3.5 * robust_std, ls="--", c="r")
ax[1].legend(); ax[1].set_title("Residual and 3.5 robust-std limits")
plt.tight_layout(); plt.show()

# 2D wavelet on the image: rows then columns -> LL, LH, HL, HH sub-bands
g = np.float64(gray[:H - H % 2, :W - W % 2])
def dwt2(im):
    lo = (im[:, 0::2] + im[:, 1::2]) / 2; hi = (im[:, 0::2] - im[:, 1::2]) / 2
    LL = (lo[0::2] + lo[1::2]) / 2; LH = (lo[0::2] - lo[1::2]) / 2
    HL = (hi[0::2] + hi[1::2]) / 2; HH = (hi[0::2] - hi[1::2]) / 2
    return LL, LH, HL, HH
def idwt2(LL, LH, HL, HH):
    lo = np.empty((LL.shape[0] * 2, LL.shape[1])); hi = np.empty_like(lo)
    lo[0::2], lo[1::2] = LL + LH, LL - LH; hi[0::2], hi[1::2] = HL + HH, HL - HH
    im = np.empty((lo.shape[0], lo.shape[1] * 2)); im[:, 0::2], im[:, 1::2] = lo + hi, lo - hi
    return im
LL, LH, HL, HH = dwt2(g)
rebuilt = idwt2(LL, LH, HL, HH)
compressed = idwt2(LL, LH * 0, HL * 0, HH * 0)               # drop all details = compression
print("Perfect reconstruction error:", float(np.abs(rebuilt - g).max()))
to8 = lambda x: cv2.normalize(np.abs(x), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
show([to8(LL), to8(LH), to8(HL), to8(HH), np.uint8(np.clip(compressed, 0, 255))],
     ["LL (approximation)", "LH detail", "HL detail", "HH detail", "Rebuilt from LL only"], cols=5, size=3.2)


# ============================================================================
# 6.4 Object recognition in a video with SIFT
# ============================================================================
# Concept: Same SIFT → FLANN → ratio test → RANSAC pipeline as 6.2, but every frame of a video. We
# read size/FPS with CAP_PROP_*, and write an annotated output video with VideoWriter (no GUI
# windows needed). A minimum number of inliers decides "found" vs "not found".
#
# Why: Track a product, a book or a robot target across frames despite scale, rotation and partial
# occlusion.
#
# We make a test video: the sample rotates and shrinks, and in the middle a grey block covers part
# of it (occlusion).
VID_IN, VID_OUT = "outputs/sift_input.avi", "outputs/sift_tracked.avi"
wr = cv2.VideoWriter(VID_IN, cv2.VideoWriter_fourcc(*"MJPG"), 10, (W, H))
for i in range(24):
    Mv = cv2.getRotationMatrix2D((W / 2 + 3 * i, H / 2), i * 4, 1 - i * 0.015)
    fr = cv2.warpAffine(img, Mv, (W, H), borderValue=(40, 40, 40))
    if 8 <= i < 16:
        cv2.rectangle(fr, (W // 2, H // 3), (W // 2 + 120, H // 3 + 120), (128, 128, 128), -1)   # occlusion
    wr.write(fr)
wr.release()

cap = cv2.VideoCapture(VID_IN)
fps = cap.get(cv2.CAP_PROP_FPS); fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(VID_OUT, cv2.VideoWriter_fourcc(*"MJPG"), fps, (fw, fh))
hr, wr_ = ref.shape[:2]
found_frames, total, shown = 0, 0, []
while True:
    ok, frame = cap.read()
    if not ok: break
    total += 1
    kpf, desf = sift.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
    status = "NOT FOUND"
    if desf is not None and len(kpf) >= 2:
        good_f = [m for m, n2 in flann.knnMatch(des1, desf, k=2) if m.distance < 0.7 * n2.distance]
        if len(good_f) >= MIN_MATCHES:
            sp = np.float32([kp1[m.queryIdx].pt for m in good_f]).reshape(-1, 1, 2)
            dp = np.float32([kpf[m.trainIdx].pt for m in good_f]).reshape(-1, 1, 2)
            Hv, inl = cv2.findHomography(sp, dp, cv2.RANSAC, 5.0)
            if Hv is not None and inl.sum() >= 10:
                poly = cv2.perspectiveTransform(np.float32([[0, 0], [wr_, 0], [wr_, hr], [0, hr]]).reshape(-1, 1, 2), Hv)
                cv2.polylines(frame, [np.int32(poly)], True, (0, 255, 0), 3, cv2.LINE_AA)
                status = f"FOUND {int(inl.sum())} inliers"; found_frames += 1
    cv2.putText(frame, f"frame {total}: {status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    out.write(frame)
    if total in (1, 12, 24): shown.append(frame)
cap.release(); out.release()
print(f"Object found in {found_frames}/{total} frames  ({fps:.0f} FPS, {fw}x{fh}) -> saved {VID_OUT}")
show(shown, ["Frame 1", "Frame 12 (occluded)", "Frame 24"], cols=3)


# ============================================================================
# 6.5 Panorama with OpenCV's Stitcher
# ============================================================================
# Concept: cv2.Stitcher_create(cv2.Stitcher_PANORAMA) does the whole pipeline inside: features →
# matching → camera estimation → warping → seam finding → exposure compensation. We check the
# status code, then crop the black border (threshold → findNonZero → boundingRect).
#
# Why: One line for a panorama. Needs ~30–50 % overlap, the camera turned about one point, and
# textured (not plain) scenes.
views = [img[:, :int(W * 0.55)], img[:, int(W * 0.3):int(W * 0.85)], img[:, int(W * 0.6):]]
stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
status, pano = stitcher.stitch(views)
if status == cv2.Stitcher_OK:
    _, valid = cv2.threshold(cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY), 1, 255, cv2.THRESH_BINARY)
    x, y, w, h = cv2.boundingRect(cv2.findNonZero(valid))
    pano_crop = pano[y:y + h, x:x + w]
    print("Stitching OK. Panorama size:", pano_crop.shape[1], "x", pano_crop.shape[0])
    show(views + [pano_crop], ["View 1", "View 2", "View 3", "Stitched + cropped"])
else:
    print("Stitching failed, status code:", status)


# ============================================================================
# 6.6 Lane detection with a region-of-interest mask
# ============================================================================
# Concept: Canny edges → keep only a trapezoid ROI (fillPoly + bitwise_and) → HoughLinesP → split
# segments by slope (left lane: negative, right lane: positive) → average each side → extrapolate
# to the bottom of the image → draw and blend with addWeighted.
#
# Why: Self-driving lane keeping. The ROI ignores sky and buildings. (Our sample is not a road, so
# the found "lanes" are just the strongest slanted edges in the ROI — the steps are the same for a
# road photo.)
roi_mask = np.zeros_like(edges)
trap = np.array([[(int(W * 0.05), H), (int(W * 0.42), int(H * 0.55)), (int(W * 0.58), int(H * 0.55)), (int(W * 0.95), H)]], np.int32)
cv2.fillPoly(roi_mask, trap, 255)
roi_edges = cv2.bitwise_and(edges, roi_mask)
segs = cv2.HoughLinesP(roi_edges, 1, np.pi / 180, 30, minLineLength=25, maxLineGap=15)
left_l, right_l = [], []
for x1, y1, x2, y2 in (segs.reshape(-1, 4) if segs is not None else []):
    if x2 == x1: continue
    slope = (y2 - y1) / (x2 - x1)
    if abs(slope) < 0.4: continue                     # ignore nearly flat lines
    (left_l if slope < 0 else right_l).append((slope, y1 - slope * x1))

def extrapolate(params, y_bottom, y_top):
    if not params: return None
    m, b = np.mean(params, axis=0)
    return (int((y_bottom - b) / m), y_bottom, int((y_top - b) / m), y_top)

lane_layer = np.zeros_like(img)
for line, col in [(extrapolate(left_l, H, int(H * 0.6)), (255, 0, 0)), (extrapolate(right_l, H, int(H * 0.6)), (0, 0, 255))]:
    if line: cv2.line(lane_layer, line[:2], line[2:], col, 8, cv2.LINE_AA)
lanes = cv2.addWeighted(img, 0.8, lane_layer, 1.0, 0)
cv2.polylines(lanes, trap, True, (0, 255, 255), 2)
print("Left segments:", len(left_l), "| right segments:", len(right_l))
show([roi_mask, roi_edges, lanes], ["Trapezoid ROI", "Edges inside ROI", "Averaged + extrapolated lines"], cols=3)


# ============================================================================
# 6.7 Hough circles: detect and count round objects
# ============================================================================
# Concept: A circle is (x−a)² + (y−b)² = r²; Hough circles vote for centres (a, b) and radii r.
# Parameters: minDist (avoid duplicates), param1 (internal Canny high threshold), param2 (votes
# needed — lower = more circles, more false ones), minRadius/maxRadius (expected size). Median
# blur first removes noise.
#
# Why: Counting coins, cells, pupils, bottle caps.
mblur = cv2.medianBlur(gray, 5)
circles = cv2.HoughCircles(mblur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=40, param1=120, param2=40, minRadius=15, maxRadius=80)
circ_img = img.copy(); count = 0
if circles is not None:
    for x, y, r in np.uint16(np.around(circles.reshape(-1, 3))):
        count += 1
        cv2.circle(circ_img, (x, y), r, (0, 255, 0), 2); cv2.circle(circ_img, (x, y), 2, (0, 0, 255), 3)
cv2.putText(circ_img, f"Count: {count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
print("Circles found:", count)
show(circ_img, "Hough circles")


# ============================================================================
# 6.8 Smart security system: background subtraction + restricted zone
# ============================================================================
# Concept: MOG2 learns what the empty scene looks like over the first frames; anything new becomes
# foreground. Shadows (value 127) are removed by thresholding at 254. Opening/closing clean the
# mask, findContours (RETR_EXTERNAL) + an area threshold find real objects, boundingRect boxes
# them, and if a box overlaps the security zone we raise an ALARM.
#
# Why: Intrusion detection with a fixed camera. Sudden lighting changes or camera shake cause
# false alarms.
#
# We build a test video: the sample is the static background; an "intruder" (dark block) walks in
# from the left into a red zone.
SEC_IN, SEC_OUT = "outputs/security_input.avi", "outputs/security_alarm.avi"
wv = cv2.VideoWriter(SEC_IN, cv2.VideoWriter_fourcc(*"MJPG"), 10, (W, H))
for i in range(60):
    fr = img.copy()
    fr = cv2.add(fr, np.random.default_rng(i).integers(0, 6, fr.shape, dtype=np.uint8))  # sensor noise
    if i >= 20:
        x = 10 + (i - 20) * 9
        cv2.rectangle(fr, (x, int(H * 0.55)), (x + 50, int(H * 0.55) + 110), (30, 30, 90), -1)
    wv.write(fr)
wv.release()

zone = (int(W * 0.55), int(H * 0.45), int(W * 0.95), int(H * 0.9))          # x1, y1, x2, y2
bg_sub = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=40, detectShadows=True)
cap = cv2.VideoCapture(SEC_IN)
out = cv2.VideoWriter(SEC_OUT, cv2.VideoWriter_fourcc(*"MJPG"), 10, (W, H))
alarm_frames, idx, snaps = 0, 0, []
while True:
    ok, frame = cap.read()
    if not ok: break
    idx += 1
    fg = bg_sub.apply(frame)
    _, fg = cv2.threshold(fg, 254, 255, cv2.THRESH_BINARY)                    # drop shadows
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    alarm = False
    for c in cnts:
        if cv2.contourArea(c) < 800: continue                              # ignore small noise
        x, y, w, h = cv2.boundingRect(c)
        cv2.drawContours(frame, [c], -1, (255, 255, 0), 1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        if x < zone[2] and x + w > zone[0] and y < zone[3] and y + h > zone[1]:
            alarm = True
    cv2.rectangle(frame, zone[:2], zone[2:], (0, 0, 255), 2)
    if alarm:
        alarm_frames += 1
        cv2.putText(frame, "ALARM: zone entered!", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
    out.write(frame)
    if idx in (15, 35, 58): snaps.append((frame.copy(), fg.copy()))
cap.release(); out.release()
print(f"Alarm raised in {alarm_frames} of {idx} frames -> saved {SEC_OUT}")
show([s[0] for s in snaps] + [s[1] for s in snaps],
     ["Frame 15 (empty)", "Frame 35 (moving)", "Frame 58 (in zone)", "mask 15", "mask 35", "mask 58"], cols=3)


##############################################################################
# LAB 7 — TRANSFORMATIONS, CAMERA CALIBRATION AND 3D RECONSTRUCTION
##############################################################################
# The lab goes from 2D matrix maths → modelling a real camera → warping perspective → building 3D
# from many photos (COLMAP).
#
# ============================================================================
# 7.1 2D transformations as 3×3 matrices (translation, rotation, scaling, shearing)
# ============================================================================
# Concept: With homogeneous coordinates every 2D move is [x', y', 1]ᵀ = M · [x, y, 1]ᵀ:
#
#   Transform | Matrix M | Effect
#   Translation | [[1,0,tx],[0,1,ty],[0,0,1]] | slides, shape same
#   Rotation | [[cos,-sin,0],[sin,cos,0],[0,0,1]] | spins, lengths & angles same
#   Scaling | [[sx,0,0],[0,sy,0],[0,0,1]] | resizes, angles same
#   Shearing | [[1,shx,0],[shy,1,0],[0,0,1]] | tilts: rectangle → parallelogram
#
# Why: One matrix form for everything; we check it by sending the 4 image corners through each
# matrix.
c, s = np.cos(np.radians(20)), np.sin(np.radians(20))
mats = {"Translation": np.array([[1, 0, 80], [0, 1, 40], [0, 0, 1]], float),
        "Rotation 20°": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float),
        "Scaling 0.6": np.array([[0.6, 0, 0], [0, 0.6, 0], [0, 0, 1]], float),
        "Shear x 0.4": np.array([[1, 0.4, 0], [0, 1, 0], [0, 0, 1]], float)}
framed = img.copy(); cv2.rectangle(framed, (0, 0), (W - 1, H - 1), (0, 0, 255), 6)
corners_h = np.array([[0, 0, 1], [W, 0, 1], [W, H, 1], [0, H, 1]], float).T
outs, titles = [], []
for name, M in mats.items():
    canvas_size = (int(W * 1.6), int(H * 1.3))
    outs.append(cv2.warpPerspective(framed, M, canvas_size, borderValue=(235, 235, 235)))
    titles.append(name)
    print(f"{name:13s} corners ->", [tuple(np.round(p[:2]).astype(int)) for p in (M @ corners_h).T])
show(outs, titles)


# ============================================================================
# 7.2 3D transformations: rotate about x, y, z and translate (4×4 matrices)
# ============================================================================
# Concept: A 3D point is (x, y, z, 1). Rotations about each axis (Rx, Ry, Rz) and a translation
# are 4×4 matrices. A sequence of moves is one matrix M = T · Rz · Ry · Rx (right-most applied
# first). A rigid move keeps all edge lengths. A pinhole camera then flattens 3D to 2D: x_img =
# f·X/Z, y_img = f·Y/Z.
#
# Why: Moving 3D objects/cameras in space — the base of robotics, AR, games and the camera model
# below.
def Rx(a): a = np.radians(a); return np.array([[1, 0, 0, 0], [0, np.cos(a), -np.sin(a), 0], [0, np.sin(a), np.cos(a), 0], [0, 0, 0, 1]])
def Ry(a): a = np.radians(a); return np.array([[np.cos(a), 0, np.sin(a), 0], [0, 1, 0, 0], [-np.sin(a), 0, np.cos(a), 0], [0, 0, 0, 1]])
def Rz(a): a = np.radians(a); return np.array([[np.cos(a), -np.sin(a), 0, 0], [np.sin(a), np.cos(a), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
def T3(tx, ty, tz): M = np.eye(4); M[:3, 3] = [tx, ty, tz]; return M

# a small "house": a box with a roof (not symmetric, so rotations are easy to see)
house = np.array([[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0], [0, 0, 1.5], [2, 0, 1.5], [2, 1, 1.5], [0, 1, 1.5],
                  [0, 0.5, 2.3], [2, 0.5, 2.3]], float)
edges3d = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7),
           (4, 8), (7, 8), (5, 9), (6, 9), (8, 9)]
M3 = T3(3, 1, 2) @ Rz(20) @ Ry(45) @ Rx(30)
house_h = np.hstack([house, np.ones((len(house), 1))]).T          # 4 x N homogeneous
moved = (M3 @ house_h)[:3].T
len_before = [np.linalg.norm(house[a] - house[b]) for a, b in edges3d]
len_after = [np.linalg.norm(moved[a] - moved[b]) for a, b in edges3d]
print("Combined 4x4 matrix:\n", M3.round(3))
print("Edge lengths unchanged (rigid motion):", np.allclose(len_before, len_after))

fig = plt.figure(figsize=(13, 4.5))
ax = fig.add_subplot(1, 2, 1, projection="3d")
for pts, col, lab in [(house, "blue", "original"), (moved, "red", "rotated + moved")]:
    for a, b in edges3d:
        ax.plot(*zip(pts[a], pts[b]), color=col)
    ax.scatter(*pts.T, color=col, s=8, label=lab)
ax.legend(); ax.set_title("3D transform with one 4x4 matrix")
f = 500; cam = moved + np.array([0, 0, 6])                         # place in front of a camera
proj = np.c_[f * cam[:, 0] / cam[:, 2], f * cam[:, 1] / cam[:, 2]]
ax2 = fig.add_subplot(1, 2, 2)
for a, b in edges3d:
    ax2.plot(*zip(proj[a], proj[b]), color="red")
ax2.invert_yaxis(); ax2.set_aspect("equal"); ax2.set_title("What a pinhole camera sees: x=f·X/Z, y=f·Y/Z")
plt.tight_layout(); plt.show()


# ============================================================================
# 7.3 Homogeneous coordinates
# ============================================================================
# Concept: (x, y) → [x, y, 1]. To go back, divide by the last number: [X, Y, W] → (X/W, Y/W). If W
# = 0 the point is at infinity (a direction, e.g. a vanishing point).
#
# Why: (1) translation becomes a multiplication, (2) many moves chain into one matrix, (3)
# perspective needs the divide by W.
p = np.array([2.0, 3.0, 1.0])
print("Point (2,3) in homogeneous form:", p)
print("[4, 6, 2] means the same point:", np.array([4, 6, 2])[:2] / 2)
T_ = np.array([[1, 0, 5], [0, 1, -1], [0, 0, 1]]); R_ = mat_R(90).astype(float)
print("Rotate 90° then translate in ONE matrix:", (T_ @ R_ @ p)[:2].round(3))
Hh = np.array([[1, 0, 0], [0, 1, 0], [0.001, 0, 1]])           # a tiny perspective effect
q = Hh @ p
print("After homography:", q, "-> divide by W:", (q[:2] / q[2]).round(4))
print("Point at infinity (direction along x):", np.array([1, 0, 0]))


# ============================================================================
# 7.4 Affine transformation: straight lines stay straight, parallel lines stay parallel
# ============================================================================
# Concept: Affine = any mix of translation, rotation, scaling and shear (last row [0, 0, 1]). It
# has 6 unknowns → 3 point pairs (getAffineTransform). We draw a grid, warp it, and measure that
# the warped lines still point the same way as each other.
#
# Why: Shows what affine can do (tilt, stretch) and what it cannot do (make parallel lines meet →
# needs a homography).
grid = img.copy()
for x in range(0, W, 64): cv2.line(grid, (x, 0), (x, H - 1), (0, 0, 255), 2)
for y in range(0, H, 64): cv2.line(grid, (0, y), (W - 1, y), (255, 0, 0), 2)
src3 = np.float32([[0, 0], [W - 1, 0], [0, H - 1]])
dst3 = np.float32([[60, 40], [W - 40, 90], [120, H - 30]])
Ma = cv2.getAffineTransform(src3, dst3)
aff = cv2.warpAffine(grid, Ma, (W + 60, H + 60), borderValue=(235, 235, 235))
def direction(p1, p2):
    q = cv2.transform(np.float32([[p1, p2]]), Ma)[0]
    v = q[1] - q[0]; return np.degrees(np.arctan2(v[1], v[0]))
verticals = [direction((x, 0), (x, H - 1)) for x in range(0, W, 64)]
print("Angle of every warped vertical line (all equal = still parallel):", np.round(verticals, 2))
show([grid, aff], ["Grid before", "After affine: rectangle -> parallelogram"], cols=2, size=5.5)


# ============================================================================
# 7.5 Perspective projection with apply_perspective_transform — "tilted view from below", then the inverse (unwarping)
# ============================================================================
# Concept: A homography (3×3, 8 unknowns → 4 point pairs) can make parallel lines converge. The
# lab's function takes 4 source and 4 destination points. Pushing the top corners inward by
# offset_x (bottom stays wide) gives a *view from below*. Swapping source and destination gives
# the inverse matrix (H_inv = H⁻¹) and flattens the view again.
#
# Why: Perspective = far things look smaller. Undoing it turns an angled photo of a book/page into
# a straight, top-down image.
def apply_perspective_transform(image, src_points, dst_points, out_size=None):
    M = cv2.getPerspectiveTransform(np.float32(src_points), np.float32(dst_points))
    out_size = out_size or (image.shape[1], image.shape[0])
    return cv2.warpPerspective(image, M, out_size), M

offset_x = int(W * 0.25)
src_rect = [[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]
dst_tilt = [[offset_x, 0], [W - 1 - offset_x, 0], [W - 1, H - 1], [0, H - 1]]     # top edge squeezed
tilted, H_fwd = apply_perspective_transform(img, src_rect, dst_tilt)
restored, H_inv = apply_perspective_transform(tilted, dst_tilt, src_rect)          # inputs swapped
print("H_inv equals inverse of H_fwd:", np.allclose(H_inv, np.linalg.inv(H_fwd) / np.linalg.inv(H_fwd)[2, 2]))
show([img, tilted, restored], ["Original", f"Tilted view from below (offset_x={offset_x})", "Inverse: flattened again"], cols=3)


# ============================================================================
# 7.6 Automatic document unwarping (find the 4 corners yourself)
# ============================================================================
# Concept: For a real photo we don't know the corners, so: gray → blur → Otsu → closing → largest
# contour → approxPolyDP to 4 corners (fallback minAreaRect + boxPoints) → order corners (top-left
# has the smallest x+y, bottom-right the largest; top-right has the smallest y−x) → output size
# from the longest opposite edges → warp. Finally check the corners are ~90°.
#
# Why: This is how phone "scanner" apps work. (On a PC you can also click the 4 corners with
# cv2.setMouseCallback and cv2.EVENT_LBUTTONDOWN.)
#
# We make a "phone photo": the sample image printed on paper (white margin, made with
# copyMakeBorder) lying tilted on a dark desk.
desk = np.full((720, 820, 3), (45, 60, 75), np.uint8)
printout = cv2.copyMakeBorder(img, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=(245, 245, 245))   # white paper margin
ph, pw = printout.shape[:2]
paper_pts = np.float32([[260, 70], [690, 190], [600, 680], [110, 540]])
Hd = cv2.getPerspectiveTransform(np.float32([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]]), paper_pts)
paper = cv2.warpPerspective(printout, Hd, (desk.shape[1], desk.shape[0]))
pmask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), Hd, (desk.shape[1], desk.shape[0]))
photo = desk.copy(); photo[pmask > 0] = paper[pmask > 0]

g_ = cv2.GaussianBlur(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), (5, 5), 0)
_, bw_ = cv2.threshold(g_, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
bw_ = cv2.morphologyEx(bw_, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
cnts, _ = cv2.findContours(bw_, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
biggest = max(cnts, key=cv2.contourArea)
approx = cv2.approxPolyDP(biggest, 0.02 * cv2.arcLength(biggest, True), True)
quad = approx.reshape(-1, 2) if len(approx) == 4 else cv2.boxPoints(cv2.minAreaRect(biggest))

def order_corners(pts):
    pts = np.float32(pts); s_ = pts.sum(1); d_ = np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s_)], pts[np.argmin(d_)], pts[np.argmax(s_)], pts[np.argmax(d_)]])

tl, tr, br, bl = quad = order_corners(quad)
out_w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
out_h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
flat, _ = apply_perspective_transform(photo, quad, [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], (out_w, out_h))

def corner_angle(a, b, c):
    v1, v2 = a - b, c - b
    return np.degrees(np.arccos(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))))
print("Detected corners (TL, TR, BR, BL):\n", quad.round(1))
print("True corners:\n", paper_pts)
print("Corner angles in the photo:", [round(float(corner_angle(quad[i - 1], quad[i], quad[(i + 1) % 4])), 1) for i in range(4)], "-> after the warp all four are 90°")
marked = photo.copy(); cv2.polylines(marked, [quad.astype(np.int32)], True, (0, 255, 0), 4)
for p_, name in zip(quad, ["TL", "TR", "BR", "BL"]):
    cv2.putText(marked, name, tuple(p_.astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
show([photo, bw_, marked, flat], ["'Phone photo'", "Otsu + closing", "Largest contour corners", "Flattened (unwarped)"])


# ============================================================================
# 7.7 The pinhole camera model and lens distortion
# ============================================================================
# Concept:
# * Intrinsic matrix K = the camera's inside: focal lengths fx, fy, principal point (optical
#   centre) cx, cy, and skew s (usually 0):
#   K = [[fx, s, cx], [0, fy, cy], [0, 0, 1]]
# * Extrinsics (R, t) = where the camera is and where it looks in the world.
# * A 3D point projects as x = K · [R | t] · X.
# * Radial distortion (k1, k2, k3): straight lines bend — barrel (bulge out, k1 < 0) or pincushion
#   (pinch in, k1 > 0).
# * Tangential distortion (p1, p2): lens not perfectly parallel to the sensor.
#
# Why: Real lenses bend lines; calibration measures K and the distortion so we can remove it and
# do accurate measurement/3D.
K_true = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]], float)
grid3d = np.array([[x, y, 0] for y in np.linspace(-2, 2, 15) for x in np.linspace(-2.7, 2.7, 21)], np.float32)
rvec0, tvec0 = np.zeros(3), np.array([0, 0, 4.0])
fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
for a, (name, D) in zip(ax, [("No distortion", [0, 0, 0, 0, 0]), ("Barrel k1=-0.3", [-0.3, 0, 0, 0, 0]),
                             ("Pincushion k1=+0.3", [0.3, 0, 0, 0, 0]), ("Tangential p1=0.03", [0, 0, 0.03, 0, 0])]):
    pts2d, _ = cv2.projectPoints(grid3d, rvec0, tvec0, K_true, np.array(D, float))
    a.scatter(pts2d[:, 0, 0], pts2d[:, 0, 1], s=4); a.set_xlim(0, 640); a.set_ylim(480, 0)
    a.set_title(name); a.set_aspect("equal")
plt.suptitle("Same flat grid seen through different lenses (cv2.projectPoints)"); plt.tight_layout(); plt.show()
print("K =\n", K_true)


# ============================================================================
# 7.8 Camera calibration with a checkerboard
# ============================================================================
# Concept (lab procedure):
# 1. Print a checkerboard (here 9×6 inner corners) and know the square size.
# 2. Take 15–30 photos from different angles/distances.
# 3. findChessboardCorners finds the inner corners; cornerSubPix refines them to sub-pixel
#   accuracy; drawChessboardCorners shows them.
# 4. Make the 3D object points with np.mgrid (the board lies on the Z = 0 plane).
# 5. calibrateCamera → camera matrix mtx (K), distortion dist [k1, k2, p1, p2, k3], and per-photo
#   rvecs, tvecs (extrinsics).
# 6. Check the reprojection error (project the 3D corners back with projectPoints and measure the
#   pixel distance; good: < 0.5–1 px), and save the parameters.
#
# Why: No webcam here, so we simulate a camera: a known K and distortion take 15 photos of a
# virtual board at random angles. Then we check that calibration recovers the true values.
D_true = np.array([-0.25, 0.08, 0.001, -0.001, 0.0])
CB = (9, 6)                                   # inner corners (cols, rows)
SQ, MARGIN = 40, 40
board = np.full(((CB[1] + 1) * SQ + 2 * MARGIN, (CB[0] + 1) * SQ + 2 * MARGIN), 255, np.uint8)
for r in range(CB[1] + 1):
    for c_ in range(CB[0] + 1):
        if (r + c_) % 2 == 0:
            board[MARGIN + r * SQ:MARGIN + (r + 1) * SQ, MARGIN + c_ * SQ:MARGIN + (c_ + 1) * SQ] = 0
bh, bw = board.shape
to_board = lambda u, v: [(u - MARGIN - SQ) / SQ, (v - MARGIN - SQ) / SQ, 0]       # template pixel -> board units
tmpl_corners = np.float32([[0, 0], [bw - 1, 0], [bw - 1, bh - 1], [0, bh - 1]])
tmpl_3d = np.float32([to_board(u, v) for u, v in tmpl_corners])

# map that adds lens distortion to a perfect image
ys, xs = np.indices((480, 640))
pix = np.stack([xs, ys], -1).reshape(-1, 1, 2).astype(np.float32)
ideal = cv2.undistortPoints(pix, K_true, D_true, P=K_true).reshape(480, 640, 2)
add_distortion = lambda im: cv2.remap(im, ideal[..., 0], ideal[..., 1], cv2.INTER_LINEAR, borderValue=(128, 128, 128))

rng = np.random.default_rng(1)
views = []
for i in range(15):
    rvec = np.radians(rng.uniform(-25, 25, 3)); rvec[2] = np.radians(rng.uniform(-15, 15))
    tvec = np.array([-4 + rng.uniform(-1, 1), -2.5 + rng.uniform(-1, 1), rng.uniform(13, 18)])
    quad2d, _ = cv2.projectPoints(tmpl_3d, rvec, tvec, K_true, np.zeros(5))
    Hc = cv2.getPerspectiveTransform(tmpl_corners, quad2d.reshape(4, 2).astype(np.float32))
    view = cv2.warpPerspective(board, Hc, (640, 480), borderValue=128)
    view = add_distortion(view)
    view = np.clip(view + rng.normal(0, 3, view.shape), 0, 255).astype(np.uint8)   # sensor noise
    views.append(view)

objp = np.zeros((CB[0] * CB[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CB[0], 0:CB[1]].T.reshape(-1, 2)                       # Z = 0 plane
obj_points, img_points = [], []
term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
for v in views:
    found, corners = cv2.findChessboardCorners(v, CB, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if found:
        corners = cv2.cornerSubPix(v, corners, (11, 11), (-1, -1), term)
        obj_points.append(objp); img_points.append(corners)
print(f"Corners found in {len(img_points)} of {len(views)} images")

# k3 is fixed to 0: with few views it is hard to separate from k2 (common practice for normal lenses)
ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, (640, 480), None, None, flags=cv2.CALIB_FIX_K3)
print(f"\nRMS reprojection error: {ret:.3f} px")
print("Camera matrix (estimated):\n", mtx.round(1))
print("Camera matrix (true):\n", K_true)
print("Distortion estimated:", dist.ravel().round(4))
print("Distortion true:     ", D_true)

errors = []
for op, ip, rv, tv in zip(obj_points, img_points, rvecs, tvecs):
    proj, _ = cv2.projectPoints(op, rv, tv, mtx, dist)
    errors.append(np.linalg.norm(ip.reshape(-1, 2) - proj.reshape(-1, 2), axis=1).mean())
print("Mean error per image (px):", np.round(errors, 3))

drawn = cv2.drawChessboardCorners(cv2.cvtColor(views[0], cv2.COLOR_GRAY2BGR), CB, img_points[0], True)
show([board, views[0], views[5], drawn], ["Checkerboard (9x6 inner)", "Simulated photo 1", "Simulated photo 6", "Detected corners"])


# ============================================================================
# 7.9 Save the parameters, undistort images, and the live-feed version
# ============================================================================
# Concept: np.savez / np.load store K and dist so you calibrate only once. undistort removes
# distortion from one image. For video, initUndistortRectifyMap builds the pixel map once and
# remap uses it every frame (faster). getOptimalNewCameraMatrix(alpha): alpha=0 crops to valid
# pixels only, alpha=1 keeps all pixels (black edges).
#
# Why: Corrected images give straight lines and correct measurements. A real setup grabs frames
# from cv2.VideoCapture(0); here a tiny SimulatedCamera class gives the same read() interface.
np.savez("outputs/camera_params.npz", K=mtx, dist=dist)
params = np.load("outputs/camera_params.npz")
K_l, D_l = params["K"], params["dist"]
print("Loaded K:\n", K_l.round(1))

sample_640 = cv2.resize(img, (640, 480))
distorted_sample = add_distortion(sample_640)                     # what this lens would show
undist1 = cv2.undistort(distorted_sample, K_l, D_l)
newK0, roi0 = cv2.getOptimalNewCameraMatrix(K_l, D_l, (640, 480), alpha=0)
newK1, _ = cv2.getOptimalNewCameraMatrix(K_l, D_l, (640, 480), alpha=1)
map1, map2 = cv2.initUndistortRectifyMap(K_l, D_l, None, newK0, (640, 480), cv2.CV_32FC1)
undist_alpha0 = cv2.remap(distorted_sample, map1, map2, cv2.INTER_LINEAR)
undist_alpha1 = cv2.undistort(distorted_sample, K_l, D_l, None, newK1)
show([distorted_sample, undist1, undist_alpha0, undist_alpha1],
     ["Distorted (barrel)", "cv2.undistort", "remap, alpha=0 (cropped)", "alpha=1 (all pixels)"])

class SimulatedCamera:
    """Same interface as cv2.VideoCapture: read() -> (ok, frame)."""
    def __init__(self, frames): self.frames, self.i = frames, 0
    def isOpened(self): return self.i < len(self.frames)
    def read(self):
        if self.i >= len(self.frames): return False, None
        self.i += 1; return True, self.frames[self.i - 1]
    def release(self): pass

frames = [add_distortion(cv2.resize(cv2.warpAffine(img, cv2.getRotationMatrix2D((W / 2, H / 2), a, 1), (W, H)), (640, 480))) for a in range(0, 20, 2)]
cam = SimulatedCamera(frames)                       # 10 frames of a slowly turning view
n_frames = 0
while cam.isOpened():
    ok, frame = cam.read()
    if not ok: break
    fixed = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)       # maps reused for every frame
    n_frames += 1
cam.release()
print("Live-feed simulation: undistorted", n_frames, "frames with one precomputed map")


# ============================================================================
# 7.10 Structure-from-Motion (SfM) — the COLMAP pipeline
# ============================================================================
# Concept: COLMAP turns many overlapping photos into a 3D point cloud + every camera's pose:
# 1. Correspondence search: feature extraction (SIFT) → matching → geometric verification (keep
#   only matches that fit an Essential/Fundamental matrix).
# 2. Incremental reconstruction: initialise with two images → register more images one by one
#   (PnP) → triangulate 3D points → bundle adjustment (optimise all poses + points together to
#   reduce reprojection error) → outlier filtering.
# 3. Output: sparse point cloud + camera poses (MVS can then make it dense).
#
# Why: 3D models of buildings, objects and rooms from ordinary photos.
#
# (a) Geometric verification on real SIFT matches — the fundamental matrix with RANSAC keeps only
# matches consistent with two camera views.
kpA, desA = sift.detectAndCompute(gray, None)
kpB, desB = sift.detectAndCompute(cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY), None)
gm = [m for m, n2 in flann.knnMatch(desA, desB, k=2) if m.distance < 0.75 * n2.distance]
ptsA = np.float32([kpA[m.queryIdx].pt for m in gm]); ptsB = np.float32([kpB[m.trainIdx].pt for m in gm])
Fm, inl = cv2.findFundamentalMat(ptsA, ptsB, cv2.FM_RANSAC, 1.0, 0.99)
print(f"Matches after ratio test: {len(gm)} | geometrically verified (F-matrix inliers): {int(inl.sum())}")
print("Fundamental matrix:\n", Fm.round(6))


# (b) Two-view reconstruction — we place colored 3D points (a house shape, colored from the sample
# image) in front of two cameras, take their 2D "photos", and then rebuild the 3D points using
# only the 2D matches and K:
# findEssentialMat (+RANSAC) → recoverPose (relative R, t) → triangulatePoints → check
# reprojection error. (Scale cannot be known from images alone, so we compare after matching
# scale.)
rng = np.random.default_rng(3)
surf = []
for a, b in edges3d:                                         # many points along the house edges
    for t_ in np.linspace(0, 1, 25): surf.append(house[a] * (1 - t_) + house[b] * t_)
surf += list(rng.uniform([0, 0, 0], [2, 1, 1.5], (400, 3)))  # plus points inside the box
X = np.array(surf) - [1, 0.5, 1]
colors = cv2.cvtColor(cv2.resize(img, (len(X), 1)), cv2.COLOR_BGR2RGB)[0] / 255.0

K_s = np.array([[700, 0, 320], [0, 700, 240], [0, 0, 1]], float)
R1, t1 = np.eye(3), np.array([0, 0, 6.0])
R2 = cv2.Rodrigues(np.radians([5, -20, 2]))[0]; t2 = np.array([2.0, 0.1, 6.5])
def project(P3, R, t):
    p = (K_s @ (R @ P3.T + t[:, None])).T
    return p[:, :2] / p[:, 2:]
x1 = project(X, R1, t1) + rng.normal(0, 0.3, (len(X), 2))
x2 = project(X, R2, t2) + rng.normal(0, 0.3, (len(X), 2))

E, emask = cv2.findEssentialMat(x1, x2, K_s, cv2.RANSAC, 0.999, 1.0)
_, R_est, t_est, pmask = cv2.recoverPose(E, x1, x2, K_s)
P1 = K_s @ np.hstack([np.eye(3), np.zeros((3, 1))])
P2 = K_s @ np.hstack([R_est, t_est])
Xh = cv2.triangulatePoints(P1, P2, x1.T, x2.T)
X_rec = (Xh[:3] / Xh[3]).T                                   # back from homogeneous

X_true_cam1 = (R1 @ X.T + t1[:, None]).T
scale = np.linalg.norm(t2 - R2 @ R1.T @ t1)                  # true baseline length (unknown to the algorithm)
err3d = np.linalg.norm(X_rec * scale - X_true_cam1, axis=1)
reproj = project(X_rec, np.eye(3), np.zeros(3)) - x1
print("Recovered rotation close to truth:", np.allclose(R_est, R2 @ R1.T, atol=0.02))
print(f"Mean reprojection error: {np.linalg.norm(reproj, axis=1).mean():.3f} px")
print(f"Mean 3D error after fixing scale: {err3d.mean():.4f} units")

fig = plt.figure(figsize=(13, 5))
ax = fig.add_subplot(1, 2, 1); ax.scatter(x1[:, 0], x1[:, 1], s=3, c=colors); ax.invert_yaxis(); ax.set_title("2D view from camera 1"); ax.set_aspect("equal")
ax = fig.add_subplot(1, 2, 2, projection="3d")
ax.scatter(X_rec[:, 0], X_rec[:, 2], -X_rec[:, 1], s=4, c=colors)
c2 = -R_est.T @ t_est.ravel()
ax.scatter([0, c2[0]], [0, c2[2]], [0, -c2[1]], c="red", s=60, marker="^")
ax.set_title("Reconstructed sparse 3D cloud + 2 cameras (red)")
plt.tight_layout(); plt.show()

# Save the point cloud as a .ply file (what COLMAP/Open3D export)
with open("outputs/sparse_cloud.ply", "w") as fh:
    fh.write(f"ply\nformat ascii 1.0\nelement vertex {len(X_rec)}\nproperty float x\nproperty float y\nproperty float z\n"
             "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    for p_, c_ in zip(X_rec, (colors * 255).astype(int)):
        fh.write(f"{p_[0]:.4f} {p_[1]:.4f} {p_[2]:.4f} {c_[0]} {c_[1]} {c_[2]}\n")
print("Saved outputs/sparse_cloud.ply (open in MeshLab / CloudCompare)")


# (c) Real COLMAP (pycolmap) — the full pipeline on a folder of your own overlapping photos. Needs
# pip install pycolmap and 10+ photos of one scene in my_images/; it skips if they are missing.
try:
    import pycolmap
    from pathlib import Path
    img_dir, work = Path("my_images"), Path("outputs/colmap")
    if not img_dir.exists() or len(list(img_dir.glob("*.jpg"))) < 3:
        raise FileNotFoundError("Put 10+ overlapping .jpg photos in my_images/")
    work.mkdir(parents=True, exist_ok=True)
    db = work / "database.db"
    pycolmap.extract_features(db, img_dir)              # 1. SIFT features
    pycolmap.match_exhaustive(db)                      # 2. matching + geometric verification
    maps = pycolmap.incremental_mapping(db, img_dir, work / "sparse")   # 3. init, register, triangulate, bundle adjustment
    rec = max(maps.values(), key=lambda r: r.num_reg_images())
    print(rec.summary())
    rec.export_PLY(str(work / "colmap_cloud.ply"))
except ImportError:
    print("pycolmap is not installed -> skipped (pip install pycolmap). The two-view demo above shows the same steps.")
except FileNotFoundError as e:
    print("Skipped:", e)


##############################################################################
# LAB 8 — OBJECT DETECTION WITH THE R-CNN FAMILY
##############################################################################
# Object detection = find where objects are (bounding boxes) and what they are (class +
# confidence).
#
# ============================================================================
# 8.1 Theory: R-CNN → Fast R-CNN → Faster R-CNN
# ============================================================================
#   Model | How it works | Speed (per image) | Main problem
#   Plain CNN (sliding regions) | cut the image into many regions, classify each | very slow | huge computation
#   R-CNN | selective search → ~2000 region proposals → warp each to a fixed size → CNN features for each region → SVM classifier + box regressor | ~40–50 s | CNN runs 2000 times, 3 separate models
#   Fast R-CNN | CNN runs once on the whole image → feature map → RoI pooling cuts a fixed-size feature for each proposal → one network with 2 heads (softmax class + box regressor) | ~2 s | still uses slow selective search
#   Faster R-CNN | replaces selective search with a Region Proposal Network (RPN) that shares the same feature map and proposes boxes from anchors; trained end-to-end | ~0.2 s | —
#
# Faster R-CNN flow: image → conv layers → feature map → RPN → proposals → RoI pooling →
# classifier + box regressor.
#
# The next cells show each building block on the sample image.
#
# ============================================================================
# 8.2 Selective search (R-CNN's region proposals)
# ============================================================================
# Concept: Start from many small segments and keep merging similar neighbours (color, texture,
# size, fill). Every merged group's box becomes a proposal ("an object might be here").
#
# Why: Gives the detector a few thousand candidate boxes instead of every possible box.
if hasattr(cv2, "ximgproc"):
    small_ss = cv2.resize(img, (256, int(256 * H / W)))
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(small_ss)
    ss.switchToSelectiveSearchFast()
    proposals = ss.process()                                   # (x, y, w, h) boxes
    print("Number of region proposals:", len(proposals))
    ss_vis = small_ss.copy()
    for x, y, w, h in proposals[:80]:
        cv2.rectangle(ss_vis, (x, y), (x + w, y + h), tuple(int(v) for v in np.random.randint(0, 255, 3)), 1)
    # R-CNN step 2: warp every proposal to a fixed size (e.g. 64x64) before the CNN
    warped_regions = [cv2.resize(small_ss[y:y + h, x:x + w], (64, 64)) for x, y, w, h in proposals[:6]]
    show([ss_vis] + warped_regions, ["First 80 proposals"] + [f"warped proposal {i+1}" for i in range(6)], cols=7, size=2.6)
else:
    print("cv2.ximgproc not available -> pip install opencv-contrib-python")


# ============================================================================
# 8.3 Feature map and RoI pooling (Fast R-CNN's key idea)
# ============================================================================
# Concept: The CNN makes a smaller feature map (here stride 16: each feature cell covers 16×16
# pixels). A proposal box is divided by 16 to find its place on the map, split into a 7×7 grid,
# and each grid cell keeps its max value. Every box — big or small — becomes the same 7×7 size, so
# one classifier can handle all.
#
# Why: The expensive CNN runs once per image, not once per region.
#
# We use the Sobel edge strength, max-pooled to stride 16, as a stand-in "feature map".
stride = 16
fmap = cv2.resize(mag.astype(np.float32), (W // stride, H // stride), interpolation=cv2.INTER_AREA)   # pretend CNN feature map

def roi_pool(feature_map, box, out=7, stride=16):
    x1, y1, x2, y2 = [int(round(v / stride)) for v in box]           # image coords -> feature-map coords
    region = feature_map[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)]
    hs = np.linspace(0, region.shape[0], out + 1).astype(int)
    ws = np.linspace(0, region.shape[1], out + 1).astype(int)
    pooled = np.zeros((out, out), np.float32)
    for i in range(out):
        for j in range(out):
            cell = region[hs[i]:max(hs[i + 1], hs[i] + 1), ws[j]:max(ws[j + 1], ws[j] + 1)]
            pooled[i, j] = cell.max()
    return pooled

boxes_img = [(150, 30, 400, 300), (20, 300, 200, 500)]        # two proposals of different sizes
fig, ax = plt.subplots(1, 4, figsize=(17, 4))
vis = img.copy()
for b in boxes_img: cv2.rectangle(vis, b[:2], b[2:], (0, 255, 0), 3)
ax[0].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)); ax[0].set_title("2 proposals (different sizes)")
ax[1].imshow(fmap, cmap="viridis"); ax[1].set_title(f"Feature map {fmap.shape} (stride {stride})")
for k, b in enumerate(boxes_img):
    ax[2 + k].imshow(roi_pool(fmap, b), cmap="viridis"); ax[2 + k].set_title(f"RoI pooled -> 7x7 (box {k+1})")
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()


# ============================================================================
# 8.4 Anchors (how the RPN proposes boxes)
# ============================================================================
# Concept: At every feature-map cell the RPN places anchors: boxes of several scales and aspect
# ratios (here 3 × 3 = 9). For each anchor it predicts (1) an *objectness* score and (2) small
# offsets to fit the object better.
#
# Why: Anchors let one small network propose boxes of all shapes very fast — replacing selective
# search.
scales, ratios = [64, 128, 256], [0.5, 1.0, 2.0]
def anchors_at(cx, cy):
    out = []
    for s_ in scales:
        for r_ in ratios:
            w_, h_ = s_ * np.sqrt(r_), s_ / np.sqrt(r_)
            out.append((int(cx - w_ / 2), int(cy - h_ / 2), int(cx + w_ / 2), int(cy + h_ / 2)))
    return out
anc_vis = img.copy()
for (x1, y1, x2, y2), col in zip(anchors_at(W // 2, H // 2), [(255, 0, 0)] * 3 + [(0, 255, 0)] * 3 + [(0, 0, 255)] * 3):
    cv2.rectangle(anc_vis, (x1, y1), (x2, y2), col, 2)
fh_, fw_ = fmap.shape
print(f"Anchors per location: {len(scales) * len(ratios)} | feature map {fw_}x{fh_} -> total anchors: {fw_ * fh_ * 9}")
show(anc_vis, "9 anchors at one location (blue/green/red = 3 scales)")


# ============================================================================
# 8.5 Preparing a detection dataset (mask → boxes, CSV exploration, format conversion)
# ============================================================================
# Concept:
# * Penn-Fudan style: each object has its own ID in a mask image; min/max of its pixel coordinates
#   gives its bounding box.
# * BCCD style: annotations live in a CSV (filename, cell_type, xmin, xmax, ymin, ymax); one image
#   can have many rows (one per object). We explore it with pandas and draw the ground-truth boxes
#   with matplotlib patches.
# * keras-frcnn wants a text file with one line per box: filepath,x1,y1,x2,y2,class_name
#   (annotate.txt).
#
# Why: Every detector needs boxes + labels in the format its training script expects. (The lab
# task asked for a dataset other than BCCD; here our "objects" are the connected bright blobs of
# the sample image.)
import matplotlib.patches as patches
_, blob_mask = cv2.threshold(cv2.GaussianBlur(gray, (7, 7), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
blob_mask = cv2.morphologyEx(blob_mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
num_ids, instance_mask = cv2.connectedComponents(blob_mask)          # each object gets its own ID (like Penn-Fudan masks)
rows_csv = []
for obj_id in range(1, num_ids):
    ys_, xs_ = np.where(instance_mask == obj_id)
    if len(xs_) < 400 or len(xs_) > 0.4 * H * W: continue            # skip tiny bits and the background
    area = len(xs_)
    rows_csv.append({"filename": "sample.jpg", "cell_type": "large" if area > 5000 else "small",
                     "xmin": xs_.min(), "xmax": xs_.max(), "ymin": ys_.min(), "ymax": ys_.max()})
train_df = pd.DataFrame(rows_csv)
train_df.to_csv("outputs/train.csv", index=False)
print(train_df.head())
print("\nRows (objects):", len(train_df), "| unique images:", train_df.filename.nunique())
print("Objects per class:\n", train_df.cell_type.value_counts())

# keras-frcnn format: filepath,x1,y1,x2,y2,class_name
ann = train_df[["filename", "xmin", "ymin", "xmax", "ymax", "cell_type"]]
ann.to_csv("outputs/annotate.txt", header=False, index=False)
print("\nannotate.txt:\n", open("outputs/annotate.txt").read()[:200])

fig, ax = plt.subplots(1, 2, figsize=(11, 5))
ax[0].imshow(instance_mask, cmap="nipy_spectral"); ax[0].set_title("Instance mask (one ID per object)")
ax[1].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); ax[1].set_title("Ground-truth boxes from the CSV")
for _, r in train_df.iterrows():
    col = "lime" if r.cell_type == "large" else "yellow"
    ax[1].add_patch(patches.Rectangle((r.xmin, r.ymin), r.xmax - r.xmin, r.ymax - r.ymin, fill=False, edgecolor=col, lw=2))
    ax[1].text(r.xmin, r.ymin - 3, r.cell_type, color=col, fontsize=8)
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()


# keras-frcnn commands from the manual (run in a terminal after cloning the repository and copying
# train_images/, test_images/ and annotate.txt into it):
#   git clone https://github.com/kbardool/keras-frcnn.git
#   cd keras-frcnn
#   python train_frcnn.py -o simple -p annotate.txt     # training
#   python test_frcnn.py -p test_images                # testing (edit the script: comment out
#   cv2.imshow / cv2.waitKey, uncomment cv2.imwrite)
#
# ============================================================================
# 8.6 IoU and evaluation: precision, recall, F1
# ============================================================================
# Concept: IoU (Intersection over Union) = overlap area ÷ combined area (0 = no overlap, 1 =
# perfect). A prediction is correct (true positive) when its confidence ≥ 0.5 and IoU ≥ 0.5 with a
# not-yet-used ground-truth box.
# * Precision = TP / (TP + FP) — how many detections are right.
# * Recall = TP / (TP + FN) — how many real objects were found.
# * F1 = their harmonic mean.
#
# Why: These are the standard numbers to judge a detector. Below, the "predictions" are made-up
# test boxes (ground truth shifted a little, one missed, one false alarm) just to show the
# calculation.
def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]); ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0

gt_boxes = train_df[["xmin", "ymin", "xmax", "ymax"]].values.tolist()
rng = np.random.default_rng(5)
preds = [(np.array(b) + rng.integers(-8, 9, 4)).tolist() + [round(rng.uniform(0.6, 0.99), 2)] for b in gt_boxes[1:]]  # first object missed
preds.append([10, 10, 80, 80, 0.7])                                   # a false alarm
preds.append([30, 400, 90, 470, 0.3])                                 # low confidence -> ignored

def evaluate(preds, gts, conf_t=0.5, iou_t=0.5):
    used, tp, fp = set(), 0, 0
    for p in sorted(preds, key=lambda p: -p[4]):
        if p[4] < conf_t: continue
        ious = [box_iou(p[:4], g) if i not in used else 0 for i, g in enumerate(gts)]
        best = int(np.argmax(ious)) if ious else -1
        if best >= 0 and ious[best] >= iou_t: tp += 1; used.add(best)
        else: fp += 1
    fn = len(gts) - tp
    prec = tp / (tp + fp) if tp + fp else 0; rec = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    return tp, fp, fn, prec, rec, f1

tp, fp, fn, prec, rec, f1 = evaluate(preds, gt_boxes)
print("Example IoU of first prediction:", round(box_iou(preds[0][:4], gt_boxes[1]), 3))
print(f"TP={tp} FP={fp} FN={fn} | precision={prec:.2f} recall={rec:.2f} F1={f1:.2f}")


# ============================================================================
# 8.7 Non-Maximum Suppression (NMS)
# ============================================================================
# Concept: Detectors often output several overlapping boxes for one object. NMS keeps the highest-
# confidence box and deletes others that overlap it with IoU above a limit (e.g. 0.5).
# cv2.dnn.NMSBoxes does the same.
#
# Why: One object → one box. (YOLOv10 and RT-DETR are designed to not need NMS.)
def nms(boxes, scores, iou_t=0.5):
    order, keep = list(np.argsort(scores)[::-1]), []
    while order:
        i = order.pop(0); keep.append(i)
        order = [j for j in order if box_iou(boxes[i], boxes[j]) < iou_t]
    return keep

base = gt_boxes[1]
dup_boxes = [base, [base[0] + 6, base[1] + 4, base[2] + 5, base[3] + 6], [base[0] - 5, base[1] - 3, base[2] - 2, base[3]], [20, 20, 90, 90]]
dup_scores = [0.92, 0.85, 0.80, 0.60]
keep = nms(dup_boxes, dup_scores)
keep_cv = cv2.dnn.NMSBoxes([[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in dup_boxes], dup_scores, 0.5, 0.5)
print("Kept by our NMS:", [int(i) for i in keep], "| kept by cv2.dnn.NMSBoxes:", [int(i) for i in np.array(keep_cv).ravel()])
before, after = img.copy(), img.copy()
for b in dup_boxes: cv2.rectangle(before, tuple(b[:2]), tuple(b[2:]), (0, 0, 255), 2)
for i in keep: cv2.rectangle(after, tuple(dup_boxes[i][:2]), tuple(dup_boxes[i][2:]), (0, 255, 0), 2)
show([before, after], ["Before NMS (4 boxes)", f"After NMS ({len(keep)} boxes)"], cols=2)


# ============================================================================
# 8.8 Faster R-CNN with PyTorch (pretrained + fine-tuning code)
# ============================================================================
# Concept:
# * Load a COCO-pretrained Faster R-CNN (ResNet-50 + FPN backbone) and run it on the sample →
#   boxes, labels, scores.
# * Transfer learning: replace the last classifier with a new FastRCNNPredictor for our classes
#   (background + pedestrian), then fine-tune with SGD and a StepLR learning-rate schedule.
# * A Dataset class turns each mask into boxes (as in 8.5); random horizontal flip is the
#   augmentation; collate_fn keeps a list of images of different sizes.
#
# Why: Training from scratch needs huge data; fine-tuning a pretrained detector works with a few
# hundred images. (Needs torch + torchvision; use a GPU runtime in Colab for training. The
# training part runs only if you set RUN_TRAINING = True and the Penn-Fudan dataset is in
# PennFudanPed/.)
try:
    import torch, torchvision
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.transforms import functional as TF
    from torchvision.utils import draw_bounding_boxes
    TORCH_OK = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("torch", torch.__version__, "| device:", device)
except ImportError:
    TORCH_OK = False
    print("torch / torchvision not installed -> Faster R-CNN cells skipped (pip install torch torchvision, or use Colab)")

if TORCH_OK:
    detector = fasterrcnn_resnet50_fpn(weights="DEFAULT").to(device).eval()
    coco_names = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT.meta["categories"]
    x = TF.to_tensor(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).to(device)
    with torch.no_grad():
        pred = detector([x])[0]
    keep_ = pred["scores"] > 0.5
    labels_ = [f"{coco_names[l]} {s:.2f}" for l, s in zip(pred["labels"][keep_], pred["scores"][keep_])]
    print("Detections:", labels_)
    drawn = draw_bounding_boxes((x * 255).byte().cpu(), pred["boxes"][keep_].cpu(), labels_, colors="lime", width=3)
    plt.figure(figsize=(6, 6)); plt.imshow(drawn.permute(1, 2, 0)); plt.axis("off"); plt.title("Faster R-CNN (COCO pretrained)"); plt.show()

RUN_TRAINING = False          # set True in Colab after downloading Penn-Fudan into PennFudanPed/

if TORCH_OK:
    from PIL import Image
    class PennFudan(torch.utils.data.Dataset):
        def __init__(self, root, train=True):
            self.root, self.train = root, train
            self.imgs = sorted(os.listdir(os.path.join(root, "PNGImages")))
            self.masks = sorted(os.listdir(os.path.join(root, "PedMasks")))
        def __len__(self): return len(self.imgs)
        def __getitem__(self, i):
            image = TF.pil_to_tensor(Image.open(os.path.join(self.root, "PNGImages", self.imgs[i])).convert("RGB")).float() / 255
            mask = np.array(Image.open(os.path.join(self.root, "PedMasks", self.masks[i])))
            ids = np.unique(mask)[1:]                                   # 0 = background
            boxes = []
            for oid in ids:
                ys_, xs_ = np.where(mask == oid)
                boxes.append([xs_.min(), ys_.min(), xs_.max(), ys_.max()])
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            target = {"boxes": boxes, "labels": torch.ones(len(ids), dtype=torch.int64)}   # 1 = pedestrian
            if self.train and np.random.rand() < 0.5:                  # augmentation: horizontal flip
                image = image.flip(-1); w_ = image.shape[-1]
                target["boxes"][:, [0, 2]] = w_ - target["boxes"][:, [2, 0]]
            return image, target

    def build_model(num_classes=2):
        m = fasterrcnn_resnet50_fpn(weights="DEFAULT")
        in_features = m.roi_heads.box_predictor.cls_score.in_features
        m.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)   # new head: background + pedestrian
        return m

    if RUN_TRAINING and os.path.isdir("PennFudanPed"):
        ds = PennFudan("PennFudanPed")
        idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0)).tolist()
        train_ds = torch.utils.data.Subset(ds, idx[:-20])
        loader = torch.utils.data.DataLoader(train_ds, batch_size=2, shuffle=True, collate_fn=lambda b: tuple(zip(*b)))
        model = build_model().to(device)
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.005, momentum=0.9, weight_decay=0.0005)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)
        for epoch in range(5):
            model.train(); total_loss = 0
            for images, targets in loader:
                images = [im.to(device) for im in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                loss = sum(model(images, targets).values())        # RPN + classifier + box losses
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                total_loss += loss.item()
            scheduler.step()
            print(f"epoch {epoch + 1}: loss {total_loss / len(loader):.3f}")
        torch.save(model.state_dict(), "outputs/faster_rcnn_pennfudan.pth")
    else:
        print("Training skipped (RUN_TRAINING=False or PennFudanPed/ missing). New head:", build_model().roi_heads.box_predictor)


##############################################################################
# LAB 9 — YOLO, OTHER DETECTORS, LEARNING FROM FEW EXAMPLES, AND POSE ESTIMATION
##############################################################################
#
# ============================================================================
# 9.1 YOLO theory and versions
# ============================================================================
# Concept: YOLO (You Only Look Once), by Joseph Redmon et al., is a one-stage detector: one pass
# over the whole image predicts all boxes and classes at once (no separate proposal step like
# R-CNN). Originally written in Darknet. Very fast → real-time uses (self-driving, security).
#
#   Version | Year | Framework / backbone | Key improvement
#   YOLOv1 | 2016 | Darknet, custom CNN | first one-stage detector; fast, lower accuracy
#   YOLOv2 (YOLO9000) | 2017 | Darknet-19 | BatchNorm, anchor boxes, multi-scale training, 9000+ classes
#   YOLOv3 | 2018 | Darknet-53 | residual connections, predictions at 3 scales
#   YOLOv4 | 2020 | CSPDarknet-53 | Mish, SPP, Mosaic augmentation, CIoU loss
#   YOLOv5 | 2020 | PyTorch (Ultralytics), CSPNet | auto-anchors, easy export (ONNX, CoreML)
#   YOLOv6 | 2022 | EfficientRep | efficiency, quantization for edge devices
#   YOLOv7 | 2022 | E-ELAN | re-parameterization, dynamic label assignment
#   YOLOv8 | 2023 | Ultralytics | anchor-free; detection + segmentation + pose in one easy API
#   YOLOv9 | 2024 | GELAN | better small objects, new loss
#   YOLOv10 | 2024 | decoupled head | no NMS, end-to-end
#   YOLOv11 | 2024–25 | GELAN + attention | transformer attention, unified pipeline
#
# v1–v3: foundations (Darknet) · v4–v7: accuracy & augmentation (PyTorch era) · v8–v11: multi-
# task, attention, hardware-friendly.
#
# ============================================================================
# 9.2 COCO class names and a drawing helper
# ============================================================================
# Concept: Pretrained YOLO/SSD/RetinaNet models know the 80 COCO classes; a class id is turned
# into a name with this list. Labels are drawn with a filled background sized by getTextSize.
classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat", "traffic light",
              "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
              "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
              "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
              "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
              "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa",
              "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard",
              "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"]
print("Number of COCO classes:", len(classNames))

def draw_detections(image, dets, color=(255, 0, 255)):
    """dets: list of (x1, y1, x2, y2, class_name, confidence)"""
    out = image.copy()
    for x1, y1, x2, y2, name, conf in dets:
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
        cv2.putText(out, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out


# ============================================================================
# 9.3 YOLOv8 on a (simulated) webcam feed + FPS
# ============================================================================
# Concept: The lab loop: cv2.VideoCapture(0) → set 640×480 → read a frame → results = model(img,
# stream=True) → for each box: coordinates box.xyxy[0], confidence math.ceil(box.conf[0] * 100) /
# 100, class classNames[int(box.cls[0])] → draw → press q to quit. yolov8n.pt is the nano model
# (smallest, fastest).
#
# Why: Real-time detection of people, cars, lab assets. In a notebook there is no camera, so
# SimulatedCamera (from 7.9) feeds a few frames made from the sample. Needs pip install
# ultralytics (weights download automatically).
try:
    from ultralytics import YOLO, RTDETR
    ULTRA_OK = True
except ImportError:
    ULTRA_OK = False
    print("ultralytics not installed -> YOLO cells skipped (pip install ultralytics, or use Colab)")

def run_webcam_detection(model, cap, max_frames=50, show_window=False):
    times, last = [], None
    while cap.isOpened() and len(times) < max_frames:
        ok, frame = cap.read()
        if not ok: break
        t0 = time.time()
        results = model(frame, stream=True, verbose=False)
        dets = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                confidence = math.ceil(box.conf[0].item() * 100) / 100
                cls = int(box.cls[0])
                dets.append((x1, y1, x2, y2, r.names[cls], confidence))
        times.append(time.time() - t0)
        last = draw_detections(frame, dets)
        if show_window:                                   # only on your own PC
            cv2.imshow("Webcam", last)
            if cv2.waitKey(1) & 0xFF == ord("q"): break
    cap.release()
    if show_window: cv2.destroyAllWindows()
    return last, dets, (len(times) / sum(times) if times else 0)

if ULTRA_OK:
    yolo = YOLO("yolov8n.pt")
    # Real webcam:  cap = cv2.VideoCapture(0); cap.set(3, 640); cap.set(4, 480); run_webcam_detection(yolo, cap, show_window=True)
    sim_frames = [img, cv2.flip(img, 1), cv2.convertScaleAbs(img, alpha=1.2, beta=10)]
    annotated, dets, fps = run_webcam_detection(yolo, SimulatedCamera(sim_frames))
    print(f"Detections in last frame: {[(d[4], d[5]) for d in dets]} | FPS: {fps:.1f}")
    show(annotated, "YOLOv8n detections")


# ============================================================================
# 9.4 Lab tasks as logic: car counting and a helmet-compliance safety monitor
# ============================================================================
# Concept: After detection, simple rules on the boxes answer real questions:
# * *Car detection task:* count boxes whose class is car.
# * *Safety monitor:* detect person, bike and helmet. A rider is compliant if a helmet box
#   overlaps the top 30 % (head area) of their person box.
#
# Why: Detection is usually one step in a bigger decision system. The boxes below are typed by
# hand to test the rule (a custom-trained model would give helmet boxes).
def count_class(dets, name):
    return sum(1 for d in dets if d[4] == name)

def helmet_compliance(dets, overlap_t=0.3):
    persons = [d for d in dets if d[4] == "person"]
    helmets = [d for d in dets if d[4] == "helmet"]
    report = []
    for i, p in enumerate(persons):
        head = (p[0], p[1], p[2], p[1] + 0.3 * (p[3] - p[1]))           # top 30% of the person box
        ok = any(box_iou(head, h[:4]) > overlap_t or
                 (h[0] < head[2] and h[2] > head[0] and h[1] < head[3] and h[3] > head[1] and
                  (min(h[2], head[2]) - max(h[0], head[0])) * (min(h[3], head[3]) - max(h[1], head[1])) > 0.5 * (h[2] - h[0]) * (h[3] - h[1]))
                 for h in helmets)
        report.append((f"person {i + 1}", "COMPLIANT" if ok else "NO HELMET - ALERT"))
    return report

test_dets = [(50, 100, 150, 400, "person", 0.91), (70, 95, 130, 150, "helmet", 0.80), (40, 250, 170, 420, "bike", 0.77),
             (300, 120, 400, 420, "person", 0.88), (290, 260, 420, 430, "bike", 0.70),
             (430, 300, 500, 350, "car", 0.66), (5, 400, 60, 440, "car", 0.55)]
print("Cars counted:", count_class(test_dets, "car"))
for who, status in helmet_compliance(test_dets): print(who, "->", status)
canvas2 = np.full((450, 512, 3), 240, np.uint8)
show(draw_detections(canvas2, test_dets), "Hand-typed test boxes for the rule")


# ============================================================================
# 9.5 Other one-stage detectors: SSD and RetinaNet (+ YOLOv3 and RT-DETR)
# ============================================================================
# Concept:
# * SSD (Single Shot MultiBox Detector): predicts boxes + classes from several feature maps of
#   different sizes in one pass, using default boxes (anchors) at each location. Backbone: VGG16
#   or MobileNet. Fast.
# * RetinaNet (FAIR, 2017): ResNet + FPN (feature pyramid) and the Focal Loss, which fixes the
#   huge imbalance between background and objects. Accuracy close to two-stage detectors, but
#   faster.
# * YOLOv3 (anchor-based, 3 scales) and RT-DETR (transformer, no NMS) are used in the repository's
#   comparison.
#
# Why: The lab task compares detectors on the same images (boxes, labels, confidence). Each model
# is loaded only if its library is installed.
detectors = {}
if ULTRA_OK:
    detectors["YOLOv3u"] = YOLO("yolov3u.pt")
    detectors["YOLOv8n"] = yolo
    detectors["RT-DETR-L"] = RTDETR("rtdetr-l.pt")
if TORCH_OK:
    retina = torchvision.models.detection.retinanet_resnet50_fpn(weights="DEFAULT").eval()
    ssd = torchvision.models.detection.ssdlite320_mobilenet_v3_large(weights="DEFAULT").eval()
try:
    import tensorflow_hub as hub, tensorflow as tf
    ssd_tf = hub.load("https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2")      # SSD MobileNet V2 from TF Hub (as in the manual)
except ImportError:
    ssd_tf = None

def run_any(name, image):
    """Return a list of (x1, y1, x2, y2, class_name, conf) for any of the detectors."""
    if name in detectors:
        r = detectors[name](image, verbose=False)[0]
        return [(*b.xyxy[0].tolist(), r.names[int(b.cls[0])], float(b.conf[0])) for b in r.boxes]
    if name in ("RetinaNet", "SSD") and TORCH_OK:
        m = retina if name == "RetinaNet" else ssd
        with torch.no_grad():
            p = m([TF.to_tensor(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))])[0]
        return [(*b.tolist(), coco_names[l], float(s)) for b, l, s in zip(p["boxes"], p["labels"], p["scores"]) if s > 0.4]
    if name == "SSD-TF" and ssd_tf is not None:
        out = ssd_tf(tf.convert_to_tensor(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))[tf.newaxis])
        h_, w_ = image.shape[:2]
        return [(b[1] * w_, b[0] * h_, b[3] * w_, b[2] * h_, classNames[int(c) - 1] if int(c) - 1 < 80 else str(int(c)), float(s))
                for b, c, s in zip(out["detection_boxes"][0].numpy(), out["detection_classes"][0].numpy(), out["detection_scores"][0].numpy()) if s > 0.4]
    return None

available = [n for n in ["YOLOv3u", "YOLOv8n", "RT-DETR-L", "RetinaNet", "SSD", "SSD-TF"] if run_any(n, img[:64, :64]) is not None]
print("Detectors available here:", available if available else "none (install ultralytics / torch / tensorflow-hub)")
if available:
    panels, rows_cmp = [], []
    for name in available:
        d = run_any(name, img)
        panels.append(draw_detections(img, d))
        rows_cmp.append({"model": name, "detections": len(d), "mean confidence": np.mean([x[5] for x in d]) if d else 0})
    print(pd.DataFrame(rows_cmp).round(3).to_string(index=False))
    show(panels, available, cols=3)


# ============================================================================
# 9.6 Focal loss (RetinaNet's key idea)
# ============================================================================
# Concept: Normal cross-entropy CE = −log(p) still gives a noticeable loss to the thousands of
# easy background boxes. Focal loss multiplies by (1 − p)^γ: FL = −α (1 − p)^γ log(p). When the
# model is already confident (p close to 1) the loss almost disappears, so training focuses on
# hard, misclassified examples.
#
# Why: Solves the background-vs-object class imbalance in one-stage detectors.
p_true = np.linspace(0.01, 1, 200)
def focal_loss(p, gamma, alpha=1.0): return -alpha * (1 - p) ** gamma * np.log(p)
plt.figure(figsize=(7, 4))
for g_ in [0, 0.5, 1, 2, 5]:
    plt.plot(p_true, focal_loss(p_true, g_), label=f"γ={g_}" + (" (cross-entropy)" if g_ == 0 else ""))
plt.xlabel("probability of the correct class"); plt.ylabel("loss"); plt.legend(); plt.title("Focal loss down-weights easy examples"); plt.show()
easy, hard = 0.95, 0.2
print(f"Easy example (p={easy}): CE={focal_loss(easy, 0):.4f}  FL(γ=2)={focal_loss(easy, 2):.6f}  -> {focal_loss(easy, 0) / focal_loss(easy, 2):.0f}x smaller")
print(f"Hard example (p={hard}): CE={focal_loss(hard, 0):.4f}  FL(γ=2)={focal_loss(hard, 2):.4f}  -> only {focal_loss(hard, 0) / focal_loss(hard, 2):.1f}x smaller")


# ============================================================================
# 9.7 Measure & record: speed (FPS), latency per frame, model size, confidence per class
# ============================================================================
# Concept: Do one warm-up run (first run is slow: memory, loading), then time N runs and report
# mean ± std latency (ms) and FPS = 1 / mean latency. Model size = number of parameters and file
# size (MB). Confidence is grouped by object class.
#
# Why: The lab task asks which model is fastest and lightest. The same benchmark function is first
# used on classical OpenCV detectors (always runs), then on the deep models if installed.
def benchmark(fn, n_runs=10):
    fn()                                                # warm-up
    t = []
    for _ in range(n_runs):
        t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    t = np.array(t) * 1000
    return {"mean ms": t.mean(), "std ms": t.std(), "min ms": t.min(), "max ms": t.max(), "FPS": 1000 / t.mean()}

bench = {"Canny": lambda: cv2.Canny(gray, 50, 150),
         "HoughCircles": lambda: cv2.HoughCircles(mblur, cv2.HOUGH_GRADIENT, 1.2, 40, param1=120, param2=40, minRadius=15, maxRadius=80),
         "ORB": lambda: orb.detectAndCompute(gray, None),
         "SIFT": lambda: sift.detectAndCompute(gray, None)}
for name in available:
    bench[name] = (lambda n=name: run_any(n, img))
bench_df = pd.DataFrame({k: benchmark(f) for k, f in bench.items()}).T.round(2)
print(bench_df)
bench_df["FPS"].plot.bar(figsize=(8, 3.5), title="Speed on this machine (higher = faster)"); plt.ylabel("FPS"); plt.show()

if ULTRA_OK:
    size_rows = []
    for name, m in detectors.items():
        n_params = sum(p.numel() for p in m.model.parameters())
        f = m.ckpt_path if getattr(m, "ckpt_path", None) else None
        size_rows.append({"model": name, "parameters (M)": n_params / 1e6, "file MB": os.path.getsize(f) / 1e6 if f and os.path.exists(f) else np.nan})
    print(pd.DataFrame(size_rows).round(2).to_string(index=False))
    conf_rows = [{"model": n, "class": d[4], "conf": d[5]} for n in detectors for d in run_any(n, img)]
    if conf_rows:
        print(pd.DataFrame(conf_rows).groupby(["model", "class"]).conf.agg(["count", "mean"]).round(2))


# ============================================================================
# 9.8 Discussion: which detector is best for what?
# ============================================================================
#   Use case | Best choice | Why
#   Real-time (webcam, high FPS) | YOLOv8n | one pass, tiny (~3 M parameters), anchor-free, little post-processing
#   Small objects | RT-DETR / RetinaNet | global attention (RT-DETR) or FPN + focal loss (RetinaNet) keep small, rare objects
#   CPU-only / edge devices | YOLOv8n (or SSD-MobileNet) | smallest and fastest; can be quantised/exported (ONNX)
#   Accuracy first, speed not important | Faster R-CNN / RT-DETR | two-stage or transformer = more accurate, slower
#   Older systems | YOLOv3 | mature, widely supported, but large (~62 M parameters)
#
# Why: There is always a speed vs accuracy trade-off. The radar chart shows the lab's conclusions
# as rough 1–5 ratings (a summary of the discussion, not measurements from this notebook).
criteria_names = ["Speed", "Small objects", "Low memory", "Accuracy", "Easy to use"]
ratings = {"YOLOv8n": [5, 3, 5, 3, 5], "YOLOv3": [3, 3, 2, 3, 4], "SSD-MobileNet": [4, 2, 5, 2, 3],
           "RetinaNet": [2, 4, 2, 4, 3], "RT-DETR": [2, 5, 2, 5, 4]}
ang = np.linspace(0, 2 * np.pi, len(criteria_names), endpoint=False).tolist(); ang += ang[:1]
fig = plt.figure(figsize=(6, 6)); ax = fig.add_subplot(111, polar=True)
for name, r in ratings.items():
    ax.plot(ang, r + r[:1], label=name); ax.fill(ang, r + r[:1], alpha=0.07)
ax.set_xticks(ang[:-1]); ax.set_xticklabels(criteria_names); ax.set_yticks([1, 2, 3, 4, 5])
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1)); ax.set_title("Rough ratings from the lab discussion")
plt.show()


# ============================================================================
# 9.9 Zero-shot learning (ZSL)
# ============================================================================
# Concept: Recognise a class the model never saw in training, using a description (attributes or
# text). Example from the manual: trained on dog, cat, horse; tested on zebra — recognised because
# we describe zebra as *"stripes + four legs + hooves"*.
#
# Toy version: a test animal's predicted attributes are compared with every class description
# (including unseen zebra); the closest description wins.
# Real version: an open-vocabulary YOLO (YOLO-World) takes custom class names as text with
# model.set_classes([...]) — no retraining.
#
# Why: You can't collect training images for every possible object.
attributes = ["stripes", "four legs", "hooves", "mane", "barks", "meows", "domestic"]
class_desc = {"dog":   [0, 1, 0, 0, 1, 0, 1], "cat": [0, 1, 0, 0, 0, 1, 1], "horse": [0, 1, 1, 1, 0, 0, 1],
              "zebra": [1, 1, 1, 1, 0, 0, 0]}                     # zebra: described, never trained on
seen = ["dog", "cat", "horse"]
predicted_attrs = np.array([0.9, 0.95, 0.8, 0.7, 0.05, 0.02, 0.1])   # what an attribute model outputs for a test photo
def cos_sim(a, b): a, b = np.asarray(a, float), np.asarray(b, float); return a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
scores = {c: round(float(cos_sim(predicted_attrs, v)), 3) for c, v in class_desc.items()}
print("Similarity to each class description:", scores)
print("Seen-classes-only answer:", max(seen, key=scores.get), "| zero-shot answer:", max(scores, key=scores.get))

if ULTRA_OK:
    try:
        world = YOLO("yolov8s-world.pt")
        world.set_classes(["astronaut", "flag", "helmet", "rocket", "space suit"])     # any words you like
        r = world(img, verbose=False)[0]
        show(draw_detections(img, [(*b.xyxy[0].tolist(), r.names[int(b.cls[0])], float(b.conf[0])) for b in r.boxes]), "YOLO-World zero-shot")
    except Exception as e:
        print("YOLO-World not available:", e)


# ============================================================================
# 9.10 One-shot learning: Siamese network idea + contrastive loss
# ============================================================================
# Concept: Learn from one example per class. A Siamese network passes two images through the same
# network to get two embeddings, then measures their distance. Contrastive loss: for a *same*
# pair, loss = d² (pull together); for a *different* pair, loss = max(0, margin − d)² (push apart
# until at least margin).
#
# Here: a simple hand-made embedding (color histogram + HOG of a patch) stands in for the trained
# network. One support patch per class; new augmented patches are classified by the nearest
# embedding.
#
# Why: Face verification, signature checking, recognising a new product from a single photo.
REGIONS = {"A": (40, 150, 200, 310), "B": (300, 20, 460, 180), "C": (330, 300, 490, 460)}   # x1, y1, x2, y2 in the sample

def augment(patch, rng):
    h_, w_ = patch.shape[:2]
    s_ = rng.uniform(0.75, 1.0); ch, cw = int(h_ * s_), int(w_ * s_)
    y0, x0 = rng.integers(0, h_ - ch + 1), rng.integers(0, w_ - cw + 1)
    p_ = cv2.resize(patch[y0:y0 + ch, x0:x0 + cw], (w_, h_))
    p_ = cv2.convertScaleAbs(p_, alpha=rng.uniform(0.8, 1.2), beta=rng.uniform(-20, 20))
    return cv2.flip(p_, 1) if rng.random() < 0.5 else p_

def embed(patch):
    p_ = cv2.resize(patch, (64, 64))
    ch_ = cv2.calcHist([p_], [0, 1, 2], None, [4, 4, 4], [0, 256] * 3).ravel()
    hg = hog(cv2.cvtColor(p_, cv2.COLOR_BGR2GRAY), pixels_per_cell=(16, 16), cells_per_block=(1, 1))
    v = np.concatenate([ch_ / (ch_.sum() + 1e-9), hg / (np.linalg.norm(hg) + 1e-9)])
    return v / np.linalg.norm(v)

def contrastive_loss(e1, e2, same, margin=0.8):
    d = np.linalg.norm(e1 - e2)
    return d ** 2 if same else max(0, margin - d) ** 2

rng = np.random.default_rng(7)
patches = {k: img[y1:y2, x1:x2] for k, (x1, y1, x2, y2) in REGIONS.items()}
e_A, e_A2, e_B = embed(patches["A"]), embed(augment(patches["A"], rng)), embed(patches["B"])
print(f"Same pair  (A, augmented A): distance={np.linalg.norm(e_A - e_A2):.3f}  loss={contrastive_loss(e_A, e_A2, True):.4f}")
print(f"Different pair (A, B):       distance={np.linalg.norm(e_A - e_B):.3f}  loss={contrastive_loss(e_A, e_B, False):.4f}")

support_1shot = {k: embed(p_) for k, p_ in patches.items()}              # ONE example per class
queries = [(k, augment(p_, rng)) for k, p_ in patches.items() for _ in range(10)]
correct = sum(min(support_1shot, key=lambda c: np.linalg.norm(support_1shot[c] - embed(q))) == k for k, q in queries)
print(f"One-shot accuracy on {len(queries)} new augmented patches: {correct / len(queries):.0%}")
boxed = img.copy()
for k, (x1, y1, x2, y2) in REGIONS.items():
    cv2.rectangle(boxed, (x1, y1), (x2, y2), (0, 255, 255), 2); cv2.putText(boxed, k, (x1 + 5, y1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
show([boxed] + [augment(patches["A"], rng) for _ in range(3)], ["Classes A, B, C", "augmented A", "augmented A", "augmented A"])

if TORCH_OK:
    import torch.nn as nn
    class SiameseNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                     nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                     nn.Flatten(), nn.Linear(32 * 16 * 16, 64))
        def forward(self, a, b):                     # the SAME weights process both inputs
            return self.cnn(a), self.cnn(b)
    def contrastive_loss_t(o1, o2, label, margin=1.0):   # label 1 = same, 0 = different
        d = torch.nn.functional.pairwise_distance(o1, o2)
        return torch.mean(label * d ** 2 + (1 - label) * torch.clamp(margin - d, min=0) ** 2)
    net = SiameseNet()
    t1 = torch.stack([TF.to_tensor(cv2.resize(patches["A"], (64, 64)))]); t2 = torch.stack([TF.to_tensor(cv2.resize(patches["B"], (64, 64)))])
    o1, o2 = net(t1, t2)
    print("PyTorch Siamese (untrained) loss for a different pair:", contrastive_loss_t(o1, o2, torch.tensor([0.0])).item())


# ============================================================================
# 9.11 Few-shot learning with prototypes (Prototypical Network idea)
# ============================================================================
# Concept: Learn from a few examples per class (2–50). For each class, average the support
# embeddings into a prototype. A query belongs to the class whose prototype has the highest cosine
# similarity. (MAML / meta-learning and transfer learning are other few-shot methods.)
#
# Why: More stable than one-shot because the prototype averages out odd examples.
for k_shot in [1, 3, 5]:
    prototypes = {c: np.mean([embed(augment(p_, rng)) for _ in range(k_shot)], axis=0) for c, p_ in patches.items()}
    acc = np.mean([max(prototypes, key=lambda c: cos_sim(prototypes[c], embed(q))) == k for k, q in queries])
    print(f"{k_shot}-shot prototype accuracy: {acc:.0%}")
q_label, q_patch = queries[25]
print("Example query (true class", q_label, ") similarities:", {c: round(float(cos_sim(v, embed(q_patch))), 3) for c, v in prototypes.items()})


# ============================================================================
# 9.12 Pose estimation: keypoints, skeleton and joint angles
# ============================================================================
# Concept: Pose estimation finds body keypoints (joints) — 2D (image) or 3D (space). The COCO
# format has 17 keypoints (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles), each
# with *(x, y, confidence)*. Lines between connected joints form the skeleton. A joint angle at B
# between points A–B–C uses the dot product / law of cosines:
# angle = arccos( (BA · BC) / (|BA| |BC|) ) → elbow ≈ 180° straight arm, ≈ 90° bent.
# Tools: OpenPose, MediaPipe, HRNet, YOLOv8-Pose.
#
# Why: Fitness rep counting, gesture control, sports analysis. First we test the drawing and angle
# code on a hand-made stick figure (always runs).
KP_NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
            "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16)]
ANGLES = {"L elbow": (5, 7, 9), "R elbow": (6, 8, 10), "L knee": (11, 13, 15), "R knee": (12, 14, 16),
          "L shoulder": (11, 5, 7), "R shoulder": (12, 6, 8)}

def joint_angle(a, b, c):
    ba, bc = np.array(a) - np.array(b), np.array(c) - np.array(b)
    cosv = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return np.degrees(np.arccos(np.clip(cosv, -1, 1)))

def draw_pose(image, kps, conf_t=0.5):
    out = image.copy()
    for i, j in SKELETON:
        if kps[i][2] > conf_t and kps[j][2] > conf_t:
            cv2.line(out, tuple(map(int, kps[i][:2])), tuple(map(int, kps[j][:2])), (0, 255, 0), 3, cv2.LINE_AA)
    for x, y, c in kps:
        if c > conf_t: cv2.circle(out, (int(x), int(y)), 5, (0, 0, 255) if c > 0.8 else (0, 165, 255), -1)
    angles = {}
    for name, (a, b, c) in ANGLES.items():
        if min(kps[a][2], kps[b][2], kps[c][2]) > conf_t:
            angles[name] = joint_angle(kps[a][:2], kps[b][:2], kps[c][:2])
            cv2.putText(out, f"{angles[name]:.0f}", tuple(map(int, kps[b][:2])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
    return out, angles

stick = [(250, 60, .9), (240, 50, .9), (260, 50, .9), (230, 55, .9), (270, 55, .9), (210, 110, .9), (290, 110, .9),
         (160, 160, .9), (330, 60, .9), (200, 210, .9), (370, 20, .9), (220, 240, .9), (280, 240, .9),
         (215, 320, .9), (300, 310, .9), (215, 400, .9), (340, 380, .9)]
pose_img, pose_angles = draw_pose(np.full((440, 500, 3), 255, np.uint8), stick)
print("Joint angles:", {k: round(float(v), 1) for k, v in pose_angles.items()})
show(pose_img, "Skeleton + joint angles (hand-made test pose)")


# Pose on the sample image and the real-time webcam loop. YOLOv8n-Pose (Ultralytics) outputs the
# same 17 COCO keypoints. MediaPipe (as in the manual) is also tried: old versions have
# mp.solutions.pose; newer ones (0.10.x+) need the Tasks API with a downloaded .task model, so the
# cell skips if the old API is missing.
def pose_on_frame(model, frame):
    r = model(frame, verbose=False)[0]
    out, all_angles = frame.copy(), []
    if r.keypoints is not None:
        for person in r.keypoints.data.cpu().numpy():          # (17, 3): x, y, conf
            out, ang_ = draw_pose(out, person.tolist())
            all_angles.append(ang_)
    return out, all_angles

if ULTRA_OK:
    pose_model = YOLO("yolov8n-pose.pt")
    pose_out, pose_ang = pose_on_frame(pose_model, img)
    print("Joint angles per person:", [{k: round(float(v)) for k, v in a.items()} for a in pose_ang])
    show(pose_out, "YOLOv8n-Pose on the sample")
    # Real-time webcam (run on your PC):
    # cap = cv2.VideoCapture(0)
    # while cap.isOpened():
    #     ok, frame = cap.read()
    #     if not ok: break
    #     frame, _ = pose_on_frame(pose_model, frame)
    #     cv2.imshow("Pose", frame)
    #     if cv2.waitKey(1) & 0xFF == ord("q"): break
    # cap.release(); cv2.destroyAllWindows()

try:
    import mediapipe as mp
    if not hasattr(mp, "solutions"):
        raise AttributeError("this mediapipe version has no mp.solutions (use the Tasks API or YOLOv8-Pose)")
    with mp.solutions.pose.Pose(static_image_mode=True) as mp_pose:
        res = mp_pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if res.pose_landmarks:
        mp_img = img.copy()
        mp.solutions.drawing_utils.draw_landmarks(mp_img, res.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)
        show(mp_img, "MediaPipe Pose (33 landmarks)")
    else:
        print("MediaPipe found no person.")
except (ImportError, AttributeError) as e:
    print("MediaPipe pose skipped:", e)


##############################################################################
# SUMMARY — WHICH CONCEPT TO USE WHEN
##############################################################################
#   Problem | Technique (lab)
#   Load / show / convert | imread + None check, BGR→RGB, grayscale (1)
#   Dull or dark image | equalization, CLAHE, log, gamma, contrast stretching, LUT (2, 4, 5)
#   Move / rotate / resize / skew | matrices + warpAffine / warpPerspective (1, 3, 7)
#   Flatten a tilted page | 4 corners + homography (3, 7)
#   Noise | Gaussian, median, bilateral (1, 4)
#   Edges, corners, features | Sobel, Scharr, LoG, Canny, Harris, HOG, LBP, ORB, SIFT (4, 5, 6)
#   Separate regions | threshold, adaptive, Otsu, HSV, region growing, watershed, K-Means (5)
#   Lines / circles | Hough lines / circles (6)
#   Find a known object | SIFT + FLANN + ratio test + RANSAC homography (6)
#   Signals / compression | wavelets (6)
#   Motion / intrusion | MOG2 background subtraction + contours (6)
#   Accurate measurement | camera calibration + undistortion (7)
#   3D from photos | SfM / COLMAP (7)
#   Detect objects | R-CNN family (8), YOLO / SSD / RetinaNet / RT-DETR (9)
#   Few training images | zero / one / few-shot learning (9)
#   Human body | pose estimation + joint angles (9)
