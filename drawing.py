import turtle
from tkinter import Tk, filedialog, simpledialog
from PIL import Image
from collections import deque
import cv2
import math
import time
import threading
import queue

# ======================================
# FILE SELECT
# ======================================
root = Tk()
root.withdraw()

path = filedialog.askopenfilename(
    title="Select image or video",
    filetypes=[("Media Files", "*.png *.jpg *.jpeg *.bmp *.gif *.mp4 *.avi *.mov *.mkv")]
)

if not path:
    exit()

is_video = path.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))

pixel_scale = 3
preview_rate = 20

# ======================================
# TURTLE SETUP (MAIN THREAD ONLY)
# ======================================
screen = turtle.Screen()
screen.colormode(255)
screen.tracer(0, 0)

t = turtle.Turtle()
t.hideturtle()
t.speed(0)
t.penup()

def move_to_origin(w, h):
    t.home()
    t.penup()
    t.backward((w * pixel_scale) / 2)
    t.left(90)
    t.forward((h * pixel_scale) / 2)
    t.right(90)

def move_to_point(px, py, w, h):
    move_to_origin(w, h)
    t.setheading(0)
    t.forward(px)
    t.setheading(-90)
    t.forward(py)
    t.setheading(0)

def draw_polygon(points, color, w, h):
    if len(points) < 3:
        return

    scaled = [(x * pixel_scale, y * pixel_scale) for x, y in points]
    scaled.append(scaled[0])

    move_to_point(scaled[0][0], scaled[0][1], w, h)

    t.pencolor(color)
    t.fillcolor(color)
    t.pendown()
    t.begin_fill()

    prevx, prevy = scaled[0]
    for x, y in scaled[1:]:
        dx = x - prevx
        dy = y - prevy
        angle = math.degrees(math.atan2(-dy, dx))
        dist = math.hypot(dx, dy)
        t.setheading(angle)
        t.forward(dist)
        prevx, prevy = x, y

    t.end_fill()
    t.penup()

# ======================================
# CONTOUR EXTRACTION (PARALLEL SAFE)
# ======================================
def extract_contours(img):
    img = img.convert("RGB")
    w, h = img.size
    pix = img.load()
    visited = [[False]*w for _ in range(h)]

    contours_all = []

    def flood_fill(sx, sy):
        color = pix[sx, sy]
        q = deque([(sx, sy)])
        region = set()

        while q:
            x,y = q.popleft()
            if x<0 or x>=w or y<0 or y>=h:
                continue
            if visited[y][x]:
                continue
            if pix[x,y] != color:
                continue

            visited[y][x] = True
            region.add((x,y))

            q.append((x+1,y))
            q.append((x-1,y))
            q.append((x,y+1))
            q.append((x,y-1))

        return region, color

    def build_contour(region):
        edges = {}

        def add_edge(a,b):
            edges.setdefault(a, []).append(b)

        for x,y in region:
            if (x,y-1) not in region:
                add_edge((x,y),(x+1,y))
            if (x+1,y) not in region:
                add_edge((x+1,y),(x+1,y+1))
            if (x,y+1) not in region:
                add_edge((x+1,y+1),(x,y+1))
            if (x-1,y) not in region:
                add_edge((x,y+1),(x,y))

        loops = []
        used = set()

        for start in edges:
            for nxt in edges[start]:
                if (start,nxt) in used:
                    continue

                loop = [start]
                a,b = start,nxt
                used.add((a,b))

                while True:
                    loop.append(b)
                    if b not in edges:
                        break
                    found=False
                    for c in edges[b]:
                        if (b,c) not in used:
                            used.add((b,c))
                            a,b = b,c
                            found=True
                            break
                    if not found or b==start:
                        break

                if len(loop)>3:
                    loops.append(loop)

        return loops

    for y in range(h):
        for x in range(w):
            if not visited[y][x]:
                region, color = flood_fill(x,y)
                loops = build_contour(region)
                for loop in loops:
                    contours_all.append((loop, color))

    return contours_all, w, h

# ======================================
# VIDEO MODE WITH PARALLEL PREPROCESSING
# ======================================
if is_video:

    target_fps = simpledialog.askinteger("FPS", "Target drawing FPS:", initialvalue=5)
    resize_width = simpledialog.askinteger("Resize width", "Resize video width:", initialvalue=120)

    cap = cv2.VideoCapture(path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_skip = max(1, int(video_fps / target_fps))

    frame_queue = queue.Queue(maxsize=5)
    stop_flag = False

    def producer():
        frame_index = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_index % frame_skip != 0:
                frame_index += 1
                continue

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = Image.fromarray(frame)

            ratio = resize_width / frame.width
            frame = frame.resize((resize_width, int(frame.height*ratio)))

            contours = extract_contours(frame)
            frame_queue.put(contours)

            frame_index += 1

        frame_queue.put(None)

    threading.Thread(target=producer, daemon=True).start()

    while True:
        item = frame_queue.get()
        if item is None:
            break

        contours_all, w, h = item

        screen.setup(w*pixel_scale+80, h*pixel_scale+80)
        t.clear()

        start_time = time.time()

        for loop, color in contours_all:
            draw_polygon(loop, color, w, h)

        screen.update()

        elapsed = time.time() - start_time
        sleep_time = max(0, (1/target_fps) - elapsed)
        time.sleep(sleep_time)

    cap.release()
    turtle.done()

# ======================================
# IMAGE MODE
# ======================================
else:
    img = Image.open(path)
    contours_all, w, h = extract_contours(img)
    screen.setup(w*pixel_scale+80, h*pixel_scale+80)

    for loop, color in contours_all:
        draw_polygon(loop, color, w, h)

    screen.update()
    turtle.done()
