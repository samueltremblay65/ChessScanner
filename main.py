import cv2
import os
import numpy as np

from src.board_detection import (
    find_board_corners,
    transform_board,
    extract_squares,
    find_occupied_squares
)

from src.piece_recognizer import (
    recognize_piece
)

def draw_square_edges(board, squares, border_percent=5, min_line_length=5):
    result = board.copy()

    for i, square in enumerate(squares):
        gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)

        pixels = int(square.shape[0] * border_percent / 100)
        center = gray[pixels:-pixels, pixels:-pixels]

        blurred = cv2.GaussianBlur(center, (11, 11), 0)
        edges = cv2.Canny(blurred, 50, 150)

        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            threshold=8,
            minLineLength=min_line_length,
            maxLineGap=3
        )

        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]

                angle = np.degrees(
                    np.arctan2(y2 - y1, x2 - x1)
                )

                if 40 <= abs(angle) <= 50:
                    cv2.line(
                        edges,
                        (x1, y1),
                        (x2, y2),
                        0,
                        7
                    )

        row = i // 8
        col = i % 8

        x = col * square.shape[1]
        y = row * square.shape[0]

        region = result[
            y + pixels:y + square.shape[0] - pixels,
            x + pixels:x + square.shape[1] - pixels
        ]

        region[edges > 0] = (0, 255, 0)

    return result

def draw_grid(board):
    for i in range(1, 8):
        position = i * 100

        cv2.line(
            board,
            (position, 0),
            (position, 799),
            (0, 255, 0),
            2
        )

        cv2.line(
            board,
            (0, position),
            (799, position),
            (0, 255, 0),
            2
        )

    cv2.rectangle(
        board,
        (0, 0),
        (799, 799),
        (0, 255, 0),
        4
    )

    return board

def draw_occupancy(board, occupancy):
    for i in range(1, 8):
        position = i * 100

        cv2.line(
            board,
            (position, 0),
            (position, 799),
            (0, 255, 0),
            2
        )

        cv2.line(
            board,
            (0, position),
            (799, position),
            (0, 255, 0),
            2
        )

    cv2.rectangle(
        board,
        (0, 0),
        (799, 799),
        (0, 255, 0),
        4
    )

    for i, occupied in enumerate(occupancy):
        row = i // 8
        col = i % 8

        x = col * 100
        y = row * 100

        text = "OCCUPIED" if occupied else "EMPTY"

        cv2.putText(
            board,
            text,
            (x + 8, y + 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (119, 125, 189),
            2
        )

    return board

folder = "img"

for filename in os.listdir(folder):
    path = os.path.join(folder, filename)

    image = cv2.imread(path)

    if image is None:
        continue

    try:
        corners, _ = find_board_corners(image)
        board = transform_board(image, corners)
        squares = extract_squares(board)
        occupied_squares = find_occupied_squares(squares)

        board = draw_square_edges(board, squares)
        board = draw_occupancy(board, occupied_squares)

        files = "abcdefgh"
        ranks = "87654321"

        for i in range(0, len(squares)):
            if(occupied_squares[i]):
                row = i // 8
                col = i % 8

                name = files[col] + ranks[row]

                color, piece_type = recognize_piece(squares[i])
                print(name, ": ", color, piece_type)

        cv2.imshow(filename, board)

        key = cv2.waitKey(0)

        if key == 27:
            break

    except RuntimeError as e:
        print(filename, "-", e)

cv2.destroyAllWindows()