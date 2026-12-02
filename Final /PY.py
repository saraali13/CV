# Core (Labs 1–7)
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd
import math, time, os
from collections import deque
from pathlib import Path
from PIL import Image
from skimage import data
from skimage.feature import hog, local_binary_pattern
from skimage.filters import gaussian
from skimage.segmentation import active_contour

# Deep learning (Labs 8–9)
import torch, torchvision
import torch.nn as nn
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF
from torchvision.utils import draw_bounding_boxes
from ultralytics import YOLO, RTDETR

# Optional
import tensorflow as tf, tensorflow_hub as hub
import mediapipe as mp
import pycolmap






pip install opencv-contrib-python numpy matplotlib pandas scikit-image pillow
pip install torch torchvision ultralytics
pip install tensorflow tensorflow-hub   # SSD MobileNet from TF Hub (Lab 9)
pip install mediapipe                   # MediaPipe pose (Lab 9)
pip install pycolmap                    # full COLMAP reconstruction (Lab 7)
pip install opencv-contrib-python numpy matplotlib pandas scikit-image pillow torch torchvision ultralytics tensorflow tensorflow-hub mediapipe pycolmap
