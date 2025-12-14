import cv2
import time
import numpy as np
from HiwonderSDK import Board
from HiwonderSDK.PID import PID

# ----------------- 配置与初始化 -----------------
cap = cv2.VideoCapture(0)
Board.setPWMServoPulse(1, 1070)
time.sleep(1)

# 颜色HSV范围
GREEN_LOWER = np.array([35, 50, 50])
GREEN_UPPER = np.array([85, 255, 255])
RED_LOWER1 = np.array([0, 100, 100])
RED_UPPER1 = np.array([10, 255, 255])
RED_LOWER2 = np.array([160, 100, 100])
RED_UPPER2 = np.array([180, 255, 255])

# 状态机定义
STATE_WAIT_GREEN = 0
STATE_RUNNING = 1
STATE_RED_STOP = 2
STATE_CROSS_DELAY = 3
STATE_FINISHED = 4

current_state = STATE_WAIT_GREEN
base_speed = 60
pid = PID(P=0.5, I=0.01, D=0.03)

# 控制变量
red_detected = False
start_time = 0
stop_start_time = 0
cross_start_time = 0
lost_count = 0
lost_threshold = 5
kernel = np.ones((5, 5), np.uint8)

# 终点线检测
CROSS_DETECT_THRESHOLD = 0.12

# ----------------- 功能函数 -----------------

def detect_color_object(frame, lower1, upper1, lower2=None, upper2=None):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, lower1, upper1)
    if lower2 is not None and upper2 is not None:
        mask2 = cv2.inRange(hsv, lower2, upper2)
        mask = cv2.bitwise_or(mask1, mask2)
    else:
        mask = mask1
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        M = cv2.moments(c)
        if M["m00"] > 0:
            center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
            radius = int(cv2.minEnclosingCircle(c)[1])
            return center, radius, area
    return None, 0, 0

def preprocess_frame(frame):
    resized = cv2.resize(frame, (160, 120))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)
    return binary, resized

def find_dual_line_center(binary_img):
    offsets = []
    cxs = []
    weights = [0.6, 0.4]
    regions = [(100, 120), (80, 100)]  # 底部两个区域

    for (y1, y2) in regions:
        roi = binary_img[y1:y2, :]
        m = cv2.moments(roi)
        if m['m00'] != 0:
            cx = int(m['m10'] / m['m00'])
            offset = cx - binary_img.shape[1] // 2
            offsets.append(offset)
            cxs.append(cx)
        else:
            offsets.append(0)
            cxs.append(None)

    if all(cx is None for cx in cxs):
        return None, None
    avg_offset = int(sum([o * w for o, w in zip(offsets, weights)]))
    avg_cx = next((cx for cx in cxs if cx is not None), 80)
    return avg_offset, avg_cx

def update_motor(center_offset):
    pid.SetPoint = 0
    pid.update(center_offset)
    correction = pid.output * (1 + abs(center_offset) / 40)
    left_speed = base_speed - correction
    right_speed = base_speed + correction
    left_speed = max(min(int(left_speed), 100), -100)
    right_speed = max(min(int(right_speed), 100), -100)
    Board.setMotor(1, left_speed)
    Board.setMotor(2, right_speed)

def detect_cross_line(mask):
    white_pixels = cv2.countNonZero(mask)
    total_pixels = mask.size
    white_ratio = white_pixels / total_pixels
    return white_ratio > CROSS_DETECT_THRESHOLD

# ----------------- 主循环 -----------------
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        display = cv2.resize(frame, (320, 240))
        status_text = ""

        if current_state == STATE_WAIT_GREEN:
            Board.setMotor(1, 0)
            Board.setMotor(2, 0)
            center, radius, area = detect_color_object(frame, GREEN_LOWER, GREEN_UPPER)
            if area > 500:
                current_state = STATE_RUNNING
                start_time = time.time()
                status_text = "STARTED"
            else:
                status_text = "WAITING FOR GREEN"

        elif current_state == STATE_RUNNING:
            binary, resized = preprocess_frame(frame)

            if detect_cross_line(binary):
                cross_start_time = time.time()
                current_state = STATE_CROSS_DELAY
                status_text = "CROSS LINE DETECTED"
                continue

            if not red_detected:
                center, radius, area = detect_color_object(
                    frame, RED_LOWER1, RED_UPPER1, RED_LOWER2, RED_UPPER2)
                if area > 300:
                    current_state = STATE_RED_STOP
                    stop_start_time = time.time()
                    red_detected = True
                    Board.setMotor(1, 0)
                    Board.setMotor(2, 0)
                    status_text = "RED DETECTED → STOP"
                    continue

            offset, cx = find_dual_line_center(binary)
            if offset is not None:
                lost_count = 0
                update_motor(offset)
                status_text = "LINE FOLLOWING"
            else:
                lost_count += 1
                if lost_count >= lost_threshold:
                    Board.setMotor(1, 0)
                    Board.setMotor(2, 0)
                    status_text = "LINE LOST"

        elif current_state == STATE_CROSS_DELAY:
            binary, resized = preprocess_frame(frame)
            offset, cx = find_dual_line_center(binary)
            if offset is not None:
                update_motor(offset)
            else:
                Board.setMotor(1, 0)
                Board.setMotor(2, 0)

            elapsed = time.time() - cross_start_time
            status_text = f"CROSSING... {elapsed:.1f}s"
            if elapsed >= 0.8:
                Board.setMotor(1, 0)
                Board.setMotor(2, 0)
                current_state = STATE_FINISHED
                status_text = "FINISHED"

        elif current_state == STATE_RED_STOP:
            elapsed = time.time() - stop_start_time
            if elapsed < 3:
                status_text = f"STOPPED ({3 - int(elapsed)}s)"
            else:
                current_state = STATE_RUNNING
                status_text = "RESUME AFTER RED"

        elif current_state == STATE_FINISHED:
            status_text = "LAP COMPLETE"

        # 显示状态信息
        cv2.putText(display, f"State: {['WAIT_GREEN','RUNNING','RED_STOP','CROSS_DELAY','FINISHED'][current_state]}", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(display, f"Status: {status_text}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        if current_state != STATE_WAIT_GREEN:
            elapsed = time.time() - start_time
            cv2.putText(display, f"Time: {elapsed:.1f}s", (200, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        cv2.imshow("Object Detection", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    pass

# ----------------- 清理资源 -----------------
cap.release()
cv2.destroyAllWindows()
Board.setMotor(1, 0)
Board.setMotor(2, 0)
