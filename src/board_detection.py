import cv2
import numpy as np

def find_board_corners(image):
    # Image preprocessing
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)

    edges = cv2.Canny(blurred, 50, 150)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    image_area = image.shape[0] * image.shape[1]
    candidates = []

    # Isolate potential board contours
    for contour in contours:
        area = cv2.contourArea(contour)

        if area < image_area * 0.05:
            continue

        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

        # Quadrilateral
        if len(approx) != 4:
            continue

        if not cv2.isContourConvex(approx):
            continue

        points = approx.reshape(4, 2).astype(np.float32)
        points = order_points(points)

        # Ranks the likelihood of being the outside board contour
        score = border_score(gray, points)

        # Make our list of candidates
        candidates.append((score, area, points))

    if not candidates:
        raise RuntimeError("Could not detect chessboard")

    candidates.sort(key=lambda x: x[0], reverse=True)

    score, area, corners = candidates[0]

    # In case of double borders
    inner_candidates = []

    for inner_score, inner_area, inner_corners in candidates[1:]:
        if inner_area >= area * 0.95:
            continue

        if inner_area <= area * 0.4:
            continue

        if not is_inside(inner_corners, corners):
            continue

        inner_candidates.append(
            (inner_score, inner_area, inner_corners)
        )

    if inner_candidates:
        inner_candidates.sort(key=lambda x: x[0], reverse=True)

        inner_score, inner_area, inner_corners = inner_candidates[0]

        if inner_score > score * 0.7:
            corners = inner_corners
            score = inner_score
            area = inner_area

    return corners, draw_debug(image, corners)


# Scores the likelyhood of a border being the board border based on contrast
def border_score(gray, corners):
    scores = []

    for i in range(4):
        start = corners[i]
        end = corners[(i + 1) % 4]

        length = np.linalg.norm(end - start)

        if length == 0:
            return 0

        direction = (end - start) / length
        normal = np.array([-direction[1], direction[0]])

        for j in range(int(length)):
            point = start + direction * j

            distance = 4

            inside = point - normal * distance
            outside = point + normal * distance

            ix = int(round(inside[0]))
            iy = int(round(inside[1]))
            ox = int(round(outside[0]))
            oy = int(round(outside[1]))

            if (
                0 <= ix < gray.shape[1] and
                0 <= iy < gray.shape[0] and
                0 <= ox < gray.shape[1] and
                0 <= oy < gray.shape[0]
            ):
                difference = abs(
                    int(gray[iy, ix]) - int(gray[oy, ox])
                )

                scores.append(difference)

    if not scores:
        return 0

    return np.mean(scores) / 255


def is_inside(inner, outer):
    polygon = outer.astype(np.float32)

    for point in inner:
        if cv2.pointPolygonTest(polygon, tuple(point), False) < 0:
            return False

    return True


def order_points(points):
    ordered = np.zeros((4, 2), dtype=np.float32)

    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).flatten()

    ordered[0] = points[np.argmin(sums)]
    ordered[1] = points[np.argmin(differences)]
    ordered[2] = points[np.argmax(sums)]
    ordered[3] = points[np.argmax(differences)]

    return ordered

def transform_board(image, corners, size=800):
    destination = np.array([
        [0, 0],
        [size - 1, 0],
        [size - 1, size - 1],
        [0, size - 1]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(
        corners,
        destination
    )

    board = cv2.warpPerspective(
        image,
        matrix,
        (size, size)
    )

    return board

def extract_squares(board):
    squares = []

    square_size = board.shape[0] // 8

    for row in range(8):
        for col in range(8):
            x1 = col * square_size
            y1 = row * square_size
            x2 = x1 + square_size
            y2 = y1 + square_size

            square = board[y1:y2, x1:x2]
            squares.append(square)

    return squares

def draw_debug(image, corners):
    debug = image.copy()

    for i, (x, y) in enumerate(corners):
        cv2.circle(
            debug,
            (int(x), int(y)),
            10,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            debug,
            str(i + 1),
            (int(x) + 10, int(y) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    cv2.polylines(
        debug,
        [corners.astype(np.int32)],
        True,
        (0, 255, 0),
        3
    )

    return debug

def square_occupancy(square):
    gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
    gray = gray[8:92, 8:92]

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, 50, 120)

    h_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (15, 1)
    )

    v_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, 15)
    )

    horizontal = cv2.morphologyEx(
        edges,
        cv2.MORPH_OPEN,
        h_kernel
    )

    vertical = cv2.morphologyEx(
        edges,
        cv2.MORPH_OPEN,
        v_kernel
    )

    board_lines = cv2.bitwise_or(horizontal, vertical)

    piece_edges = cv2.bitwise_and(
        edges,
        cv2.bitwise_not(board_lines)
    )

    brightness = np.mean(gray)

    h, w = gray.shape

    center_gray = gray[
        int(h * 0.15):int(h * 0.85),
        int(w * 0.15):int(w * 0.85)
    ]

    outer_mask = np.ones((h, w), dtype=np.uint8)
    outer_mask[
        int(h * 0.15):int(h * 0.85),
        int(w * 0.15):int(w * 0.85)
    ] = 0

    outer_gray = gray[outer_mask > 0]

    center_mean = np.mean(center_gray)
    outer_mean = np.mean(outer_gray)

    center_difference = abs(center_mean - outer_mean)

    center_edges = piece_edges[
        int(h * 0.15):int(h * 0.85),
        int(w * 0.15):int(w * 0.85)
    ]

    center_edge_score = np.mean(center_edges > 0)

    binary = (piece_edges > 0).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8
    )

    compact_score = 0

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]

        if area < 5:
            continue

        width = stats[i, cv2.CC_STAT_WIDTH]
        height = stats[i, cv2.CC_STAT_HEIGHT]

        bbox_area = width * height
        fill_ratio = area / max(bbox_area, 1)

        if fill_ratio > 0.15:
            compact_score += area

    compact_score /= (w * h)

    return {
        "brightness": brightness,
        "compact_score": compact_score,
        "center_edge_score": center_edge_score,
        "center_difference": center_difference
    }

def is_occupied(score, parity, light_brightness=254, dark_brightness=176):
    expected_brightness = light_brightness if parity == 0 else dark_brightness
    brightness_difference = abs(score["brightness"] - expected_brightness)

    if brightness_difference > 35:
        return True

    if parity == 1:
        if score["compact_score"] > 0.04 and score["center_edge_score"] > 0.15:
            return True

        if score["compact_score"] > 0.07:
            return True

    else:
        if score["compact_score"] > 0.02 and score["center_difference"] > 8:
            return True

    return False
    
def find_occupied_squares(squares, light_brightness=254, dark_brightness=176):
    scores = [square_occupancy(square) for square in squares]

    occupancy = []

    files = "abcdefgh"
    ranks = "87654321"

    for i, score in enumerate(scores):
        row = i // 8
        col = i % 8
        parity = (row + col) % 2

        name = files[col] + ranks[row]

        occupied = is_occupied(
            score,
            parity,
            light_brightness,
            dark_brightness
        )

        occupancy.append(occupied)

        brightness_difference = abs(
            score["brightness"] -
            (light_brightness if parity == 0 else dark_brightness)
        )

        # Used for tuning the piece detection
        # print("Name:", name)
        # print("Brightness Difference:", brightness_difference)
        # print("Compact:", score["compact_score"])
        # print("Center Edge:", score["center_edge_score"])
        # print("Center Difference:", score["center_difference"])
        # print("Occupied:", occupied)
        # print("--------------------------")

    return occupancy