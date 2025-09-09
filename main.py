#!/usr/bin/env python3
"""
Production-oriented fast video vehicle number plate scanner.

Design:
- VideoCapture thread -> detector worker(s) -> ocr worker(s) -> result sink
- Batch detection supported for speed
- Uses ultralytics (YOLOv8) and easyocr
- Works with webcam, video file, RTSP stream, or folder of images

Requirements:
    pip install ultralytics==8.0.150 opencv-python-headless easyocr numpy tqdm

Run:
    python plate_scanner.py --source 0
    python plate_scanner.py --source video.mp4 --out results.mp4
    python plate_scanner.py --source rtsp://user:pass@ip:port/stream
"""

import argparse
import logging
import signal
import sys
import time
from collections import deque
from dataclasses import dataclass
from threading import Event, Thread
from queue import Queue, Empty
from typing import List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO
import easyocr

# -----------------------
# Config dataclass
# -----------------------
@dataclass
class Config:
    source: str = "0"  # webcam, video file, or rtsp
    model: str = "yolov8n.pt"  # or path to a trained license-plate model
    device: str = "cuda"  # 'cpu' or 'cuda:0'
    conf_thres: float = 0.35
    iou_thres: float = 0.45
    batch_size: int = 4  # detection batch size for speed
    capture_queue_size: int = 64
    detect_queue_size: int = 64
    ocr_workers: int = 2
    show: bool = True
    out: str = None  # output video path
    max_frames: int = 0  # 0 means unlimited
    warmup_frames: int = 4


# -----------------------
# Utils
# -----------------------
def make_logger(level=logging.INFO):
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(message)s", level=level, stream=sys.stdout
    )
    return logging.getLogger("plate_scanner")


log = make_logger()


# -----------------------
# Capture Thread
# -----------------------
class VideoCaptureThread(Thread):
    def __init__(self, source: str, capture_queue: Queue, stop_event: Event, cfg: Config):
        super().__init__(daemon=True)
        self.source = int(source) if str(source).isdigit() else source
        self.capture_queue = capture_queue
        self.stop_event = stop_event
        self.cfg = cfg

    def run(self):
        log.info(f"Opening source: {self.source}")
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            log.error(f"Failed to open video source: {self.source}")
            self.stop_event.set()
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        log.info(f"Source opened (fps={fps}, size={width}x{height})")

        frame_id = 0
