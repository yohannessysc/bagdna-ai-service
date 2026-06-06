"""Utility functions for image processing and feature extraction"""
import cv2
import numpy as np
from typing import Tuple

def load_image(image_path: str) -> np.ndarray:
    """Load image from file"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    return img

def resize_image(image: np.ndarray, width: int = 256) -> np.ndarray:
    """Resize image maintaining aspect ratio"""
    h, w = image.shape[:2]
    aspect = w / h
    new_h = int(width / aspect)
    return cv2.resize(image, (width, new_h))

def detect_bag_region(image: np.ndarray) -> Tuple[int, int, int, int]:
    """
    Detect the main bag region using edge detection.
    Returns bounding box: (x, y, w, h)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        return x, y, w, h
    else:
        return 0, 0, image.shape[1], image.shape[0]

def extract_color_descriptors(image: np.ndarray) -> dict:
    """Extract color statistics"""
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Lab color space for better color analysis
    img_lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    
    return {
        "mean_rgb": img_rgb.mean(axis=(0, 1)).tolist(),
        "std_rgb": img_rgb.std(axis=(0, 1)).tolist(),
        "mean_lab": img_lab.mean(axis=(0, 1)).tolist(),
        "dominant_colors": extract_dominant_colors(img_rgb, k=5)
    }

def extract_dominant_colors(image: np.ndarray, k: int = 5) -> list:
    """Extract k dominant colors using k-means"""
    pixels = image.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, _, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    return centers.astype(int).tolist()

def extract_texture_descriptors(image: np.ndarray) -> dict:
    """Extract texture features using LBP and other methods"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Edge density
    edges = cv2.Canny(gray, 100, 200)
    edge_density = edges.sum() / (gray.shape[0] * gray.shape[1])
    
    # Gradient magnitude
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobelx**2 + sobely**2)
    
    return {
        "edge_density": float(edge_density),
        "mean_gradient": float(magnitude.mean()),
        "std_gradient": float(magnitude.std())
    }
