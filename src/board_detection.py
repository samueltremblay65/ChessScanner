import cv2
import numpy as np

def order_corners(points):
    points = np.array(points, dtype=np.float32)

    ordered = np.zeros((4, 2), dtype=np.float32)

    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).flatten()

    ordered[0] = points[np.argmin(sums)]
    ordered[1] = points[np.argmin(differences)]
    ordered[2] = points[np.argmax(sums)]
    ordered[3] = points[np.argmax(differences)]

    return ordered


def detect_board_auto(image):
    height, width = image.shape[:2]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    image_area = width * height
    candidates = []

    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        approximation = cv2.approxPolyDP(
            contour,
            0.02 * perimeter,
            True
        )

        if len(approximation) != 4:
            continue

        if not cv2.isContourConvex(approximation):
            continue

        area = cv2.contourArea(approximation)

        if area < image_area * 0.01:
            continue

        corners = order_corners(approximation.reshape(4, 2))

        top = np.linalg.norm(corners[1] - corners[0])
        bottom = np.linalg.norm(corners[2] - corners[3])
        left = np.linalg.norm(corners[3] - corners[0])
        right = np.linalg.norm(corners[2] - corners[1])

        horizontal_ratio = min(top, bottom) / max(top, bottom)
        vertical_ratio = min(left, right) / max(left, right)

        shape_score = horizontal_ratio * vertical_ratio
        score = area * shape_score

        candidates.append((score, corners))

    if not candidates:
        return None, edges

    candidates.sort(key=lambda candidate: candidate[0], reverse=True)

    return candidates[0][1], edges


def detect_board_manual(image):
    height, width = image.shape[:2]

    square_size = min(width, height) * 0.6

    center_x = width / 2
    center_y = height / 2

    half = square_size / 2

    points = np.array([
        [center_x - half, center_y - half],
        [center_x + half, center_y - half],
        [center_x + half, center_y + half],
        [center_x - half, center_y + half]
    ], dtype=np.float32)

    max_width = 1100
    max_height = 750

    scale = min(
        max_width / width,
        max_height / height,
        1.0
    )

    display_width = int(width * scale)
    display_height = int(height * scale)

    selected_point = None

    def mouse_callback(event, x, y, flags, parameter):
        nonlocal selected_point, points

        original_x = x / scale
        original_y = y / scale

        if event == cv2.EVENT_LBUTTONDOWN:
            distances = np.linalg.norm(
                points - [original_x, original_y],
                axis=1
            )

            nearest = np.argmin(distances)

            if distances[nearest] < 40:
                selected_point = nearest

        elif event == cv2.EVENT_MOUSEMOVE:
            if selected_point is not None:
                points[selected_point] = [original_x, original_y]

        elif event == cv2.EVENT_LBUTTONUP:
            selected_point = None

    window_name = "Select Board"

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    while True:
        display = image.copy()

        polygon = points.astype(np.int32)

        cv2.polylines(
            display,
            [polygon],
            True,
            (0, 255, 0),
            3
        )

        for point in points:
            cv2.circle(
                display,
                tuple(point.astype(int)),
                10,
                (0, 0, 255),
                -1
            )

        display = cv2.resize(
            display,
            (display_width, display_height)
        )

        cv2.imshow(window_name, display)

        key = cv2.waitKey(20) & 0xFF

        if key == 13:
            break

        if key == 27:
            cv2.destroyWindow(window_name)
            return None

        if key == ord("r"):
            points = np.array([
                [center_x - half, center_y - half],
                [center_x + half, center_y - half],
                [center_x + half, center_y + half],
                [center_x - half, center_y + half]
            ], dtype=np.float32)

    cv2.destroyWindow(window_name)

    return order_corners(points)


def display_results(image, corners, edges):
    height, width = image.shape[:2]

    board_display = image.copy()
    polygon = corners.astype(np.int32)

    cv2.polylines(
        board_display,
        [polygon],
        True,
        (0, 255, 0),
        4
    )

    for point in polygon:
        cv2.circle(
            board_display,
            tuple(point),
            8,
            (0, 0, 255),
            -1
        )

    corrected_board = apply_perspective_correction(image, corners)

    corrected_display = cv2.resize(
        corrected_board,
        (600, 600),
        interpolation=cv2.INTER_AREA
    )

    max_width = 1100
    max_height = 750

    scale = min(
        max_width / width,
        max_height / height,
        1.0
    )

    display_width = int(width * scale)
    display_height = int(height * scale)

    board_display = cv2.resize(
        board_display,
        (display_width, display_height)
    )

    edge_display = cv2.resize(
        edges,
        (display_width, display_height)
    )

    cv2.imshow("Board Detection", board_display)
    cv2.imshow("Edge Detection", edge_display)
    cv2.imshow("Perspective Correction", corrected_display)

    key = cv2.waitKey(0) & 0xFF
    cv2.destroyAllWindows()

    return key


def apply_perspective_correction(image, corners):
    square_size = 80
    margin = square_size // 2
    top_margin = square_size * 2.5

    board_size = square_size * 8
    output_width = board_size + 2 * margin
    output_height = board_size + top_margin

    destination_points = np.array([
        [margin, top_margin],
        [margin + board_size - 1, top_margin],
        [margin + board_size - 1, top_margin + board_size - 1],
        [margin, top_margin + board_size - 1]
    ], dtype=np.float32)

    transform_matrix = cv2.getPerspectiveTransform(
        corners.astype(np.float32),
        destination_points
    )

    corrected_board = cv2.warpPerspective(
        image,
        transform_matrix,
        (output_width, output_height)
    )

    cv2.rectangle(
        corrected_board,
        (margin, top_margin),
        (margin + board_size - 1, top_margin + board_size - 1),
        (0, 0, 255),
        2
    )

    return corrected_board