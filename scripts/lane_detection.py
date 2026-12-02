import cv2
import numpy as np


def make_smooth_line(line_list, height):
    if not line_list:
        return None

    slopes = []
    intercepts = []

    for x1, y1, x2, y2 in line_list:
        if x2 == x1:
            continue

        slope = (y2 - y1) / (x2 - x1)

        if abs(slope) < 0.5:
            continue

        slopes.append(slope)
        intercepts.append(y1 - slope * x1)

    if not slopes:
        return None

    avg_slope = np.mean(slopes)
    avg_intercept = np.mean(intercepts)

    y_bottom = height
    y_top = int(height * 0.55)

    x_bottom = int((y_bottom - avg_intercept) / avg_slope)
    x_top = int((y_top - avg_intercept) / avg_slope)

    return x_bottom, y_bottom, x_top, y_top


def detect_lanes(frame):
    if frame is None or frame.size == 0:
        return frame, "Invalid frame"

    height, width = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    mask = np.zeros_like(edges)

    polygon = np.array([[
        (0, height),
        (width, height),
        (int(width * 0.68), int(height * 0.50)),
        (int(width * 0.32), int(height * 0.50))
    ]], dtype=np.int32)

    cv2.fillPoly(mask, polygon, 255)
    roi_edges = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(
        roi_edges,
        rho=1,
        theta=np.pi / 180,
        threshold=40,
        minLineLength=40,
        maxLineGap=120
    )

    left_lines = []
    right_lines = []

    if lines is not None:
        for line in lines.reshape(-1, 4):
            x1, y1, x2, y2 = map(int, line)

            if x2 == x1:
                continue

            slope = (y2 - y1) / (x2 - x1)

            if abs(slope) < 0.5:
                continue

            if slope < 0:
                left_lines.append((x1, y1, x2, y2))
            else:
                right_lines.append((x1, y1, x2, y2))

    output = frame.copy()

    left_lane = make_smooth_line(left_lines, height)
    right_lane = make_smooth_line(right_lines, height)

    detected = 0

    for lane in (left_lane, right_lane):
        if lane is not None:
            x1, y1, x2, y2 = lane
            cv2.line(
                output,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                6
            )
            detected += 1

    cv2.polylines(output, polygon, True, (255, 0, 0), 2)

    status = f"{detected} lane line(s) detected"

    return output, status
