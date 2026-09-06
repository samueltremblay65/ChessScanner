import cv2
import numpy as np


def recognize_piece(square):
    color = determine_piece_color(square)
    piece_type = determine_piece_type(square)

    return color, piece_type


def determine_piece_color(square):
    height, width = square.shape[:2]

    center_size = int(min(height, width) * 0.25)

    x1 = (width - center_size) // 2
    y1 = (height - center_size) // 2
    x2 = x1 + center_size
    y2 = y1 + center_size

    center = square[y1:y2, x1:x2]

    brightness = np.mean(center)

    if brightness > 75:
        return "white"

    return "black"


def determine_piece_type(square):
    return "unknown"