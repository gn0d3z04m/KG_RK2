from PIL import Image, ImageFilter, ImageDraw
import math
import numpy as np
from collections import defaultdict


def color_mask(img, color=(0, 0, 255), tol=60):
    a = np.array(img.convert("RGB")).astype(int)
    c = np.array(color).astype(int)
    return np.all(np.abs(a - c) <= tol, axis=2)


def dilate(mask, k=3):
    H, W = mask.shape
    pad = k // 2
    padded = np.pad(mask, pad, mode="constant", constant_values=False)
    out = np.zeros_like(mask, dtype=bool)
    for dy in range(k):
        for dx in range(k):
            out |= padded[dy:dy + H, dx:dx + W]
    return out


def erode(mask, k=3):
    H, W = mask.shape
    pad = k // 2
    padded = np.pad(mask, pad, mode="constant", constant_values=True)
    out = np.ones_like(mask, dtype=bool)
    for dy in range(k):
        for dx in range(k):
            out &= padded[dy:dy + H, dx:dx + W]
    return out


def morph_close(mask, k=3):
    return erode(dilate(mask, k), k)


def extract_h_segments(mask, min_len=12, thickness=8, gap=8):
    H, W = mask.shape
    runs = []

    for y in range(H):
        x = 0
        while x < W:
            if mask[y, x]:
                x0 = x
                while x < W and mask[y, x]:
                    x += 1
                if x - x0 >= min_len:
                    runs.append([x0, x - 1, y])
            else:
                x += 1

    changed = True
    while changed:
        changed = False
        segs = []
        for x0, x1, y in runs:
            merged = False
            for s in segs:
                if abs(y - s[2]) <= thickness and max(x0, s[0]) <= min(x1, s[1]) + gap:
                    s[0] = min(s[0], x0)
                    s[1] = max(s[1], x1)
                    s[2] = (s[2] + y) // 2
                    merged = True
                    changed = True
                    break
            if not merged:
                segs.append([x0, x1, y])
        runs = segs

    return [(s[2], s[0], s[1]) for s in runs if s[1] - s[0] >= min_len]


def extract_v_segments(mask, min_len=12, thickness=8, gap=8):
    H, W = mask.shape
    runs = []

    for x in range(W):
        y = 0
        while y < H:
            if mask[y, x]:
                y0 = y
                while y < H and mask[y, x]:
                    y += 1
                if y - y0 >= min_len:
                    runs.append([y0, y - 1, x])
            else:
                y += 1

    changed = True
    while changed:
        changed = False
        segs = []
        for y0, y1, x in runs:
            merged = False
            for s in segs:
                if abs(x - s[2]) <= thickness and max(y0, s[0]) <= min(y1, s[1]) + gap:
                    s[0] = min(s[0], y0)
                    s[1] = max(s[1], y1)
                    s[2] = (s[2] + x) // 2
                    merged = True
                    changed = True
                    break
            if not merged:
                segs.append([y0, y1, x])
        runs = segs

    return [(s[2], s[0], s[1]) for s in runs if s[1] - s[0] >= min_len]


def build_graph(h_segs, v_segs, snap=10, join_tol=6, min_edge=3):
    nodes = []

    def get_node(x, y):
        for i, (nx, ny) in enumerate(nodes):
            if (x - nx) ** 2 + (y - ny) ** 2 <= snap * snap:
                return i
        nodes.append((x, y))
        return len(nodes) - 1

    h_pts = [[] for _ in h_segs]
    v_pts = [[] for _ in v_segs]

    for hi, (y, x0, x1) in enumerate(h_segs):
        for vi, (x, y0, y1) in enumerate(v_segs):
            if (x0 - join_tol) <= x <= (x1 + join_tol) and (y0 - join_tol) <= y <= (y1 + join_tol):
                h_pts[hi].append((x, y))
                v_pts[vi].append((x, y))

    adj = defaultdict(list)
    edges = set()

    def add_edge(u, v):
        if u == v:
            return
        if u > v:
            u, v = v, u
        if (u, v) in edges:
            return
        edges.add((u, v))

        x1, y1 = nodes[u]
        x2, y2 = nodes[v]
        dx, dy = x2 - x1, y2 - y1

        if abs(dx) >= abs(dy):
            d_uv = 1 if dx > 0 else 3
            d_vu = 3 if dx > 0 else 1
        else:
            d_uv = 2 if dy > 0 else 4
            d_vu = 4 if dy > 0 else 2

        adj[u].append((v, d_uv))
        adj[v].append((u, d_vu))

    def process_segment(pts, axis):
        pts = sorted(set(pts), key=lambda p: (p[axis], p[1 - axis]))
        ids = [(get_node(x, y), x, y) for x, y in pts]

        last = None
        for nid, x, y in ids:
            if last is None:
                last = nid
                continue
            if nid == last:
                continue

            x1, y1 = nodes[last]
            x2, y2 = nodes[nid]
            if math.hypot(x2 - x1, y2 - y1) >= min_edge:
                add_edge(last, nid)
            last = nid

    for hi, (y, x0, x1) in enumerate(h_segs):
        process_segment([(x0, y), (x1, y)] + h_pts[hi], 0)

    for vi, (x, y0, y1) in enumerate(v_segs):
        process_segment([(x, y0), (x, y1)] + v_pts[vi], 1)

    return adj, nodes


def cyclic_compress(runs):
    if not runs:
        return []

    res = []
    for d in runs:
        if not res or res[-1] != d:
            res.append(d)

    if len(res) > 1 and res[0] == res[-1]:
        res.pop()

    return res


def is_rect_runs(runs):
    if len(runs) != 4:
        return False

    base = [1, 2, 3, 4]
    for b in (base, base[::-1]):
        for k in range(4):
            if runs == b[k:] + b[:k]:
                return True
    return False


def next_cw(d):
    return d % 4 + 1


def next_ccw(d):
    return 4 if d == 1 else d - 1


def opposite(d):
    return ((d + 1) % 4) + 1


def allowed_turn(last_dir, orient, new_dir):
    if new_dir == last_dir:
        return True, orient
    if new_dir == opposite(last_dir):
        return False, orient

    if orient == 0:
        if new_dir == next_cw(last_dir):
            return True, 1
        if new_dir == next_ccw(last_dir):
            return True, -1
        return False, orient

    expected = next_cw(last_dir) if orient == 1 else next_ccw(last_dir)
    return new_dir == expected, orient


def find_rectangles_dfs(image_path, color=(0, 0, 255), tol=80,
                        min_len=12, min_area=400, max_edges=100):
    img = image_path
    mask = color_mask(img, color, tol)
    mask = morph_close(mask, 3)

    h_segs = extract_h_segments(mask, min_len=min_len)
    v_segs = extract_v_segments(mask, min_len=min_len)

    adj, nodes = build_graph(h_segs, v_segs)
    rects = []
    seen = set()

    def dfs(start, cur, prev, path, runs, orient, visited):
        if len(path) > max_edges:
            return

        for nxt, d in adj[cur]:
            if nxt == prev:
                continue

            if nxt == start:
                if len(path) >= 4:
                    nr = runs[:]
                    if not nr or nr[-1] != d:
                        nr.append(d)

                    cr = cyclic_compress(nr)
                    if is_rect_runs(cr):
                        coords = [nodes[i] for i in path]
                        xs = [p[0] for p in coords]
                        ys = [p[1] for p in coords]

                        x0, x1 = min(xs), max(xs)
                        y0, y1 = min(ys), max(ys)

                        if (x1 - x0) * (y1 - y0) >= min_area:
                            key = (x0, y0, x1, y1)
                            if key not in seen:
                                seen.add(key)
                                rects.append({
                                    "bbox": (x0, y0, x1, y1),
                                    "corners": (x0, y0, x1, y0, x1, y1, x0, y1),
                                    "path": coords + [nodes[start]],
                                    "directions": cr,
                                })
                continue

            if nxt in visited:
                continue

            nr = runs[:]
            new_orient = orient

            if not nr:
                nr = [d]
            elif d == nr[-1]:
                pass
            else:
                ok, new_orient = allowed_turn(nr[-1], orient, d)
                if not ok:
                    continue
                if len(nr) >= 4:
                    continue
                nr.append(d)

            if len(nr) > 4:
                continue

            visited.add(nxt)
            path.append(nxt)

            dfs(start, nxt, cur, path, nr, new_orient, visited)

            path.pop()
            visited.remove(nxt)

    for start in range(len(nodes)):
        if len(adj[start]) < 2:
            continue
        for nxt, d in adj[start]:
            visited = {start, nxt}
            path = [start, nxt]
            runs = [d]
            dfs(start, nxt, start, path, runs, 0, visited)

    return rects


def draw_rectangles(image, rects, color=(255, 0, 0)):
    draw = ImageDraw.Draw(image)
    for r in rects:
        x0, y0, x1, y1 = r["bbox"]
        draw.rectangle([x0, y0, x1, y1], outline=color, width=2)


def kmeans_color_quantization(image_input, k=5, max_iters=100, sample_size=10000):
    if isinstance(image_input, str):
        img = image_input.convert('RGB')
    else:
        img = image_input.convert('RGB')

    img_arr = np.array(img)
    H, W, C = img_arr.shape
    flat_pixels = img_arr.reshape(-1, 3).astype(np.float32)

    actual_sample_size = min(sample_size, flat_pixels.shape[0])
    indices = np.random.choice(flat_pixels.shape[0], actual_sample_size, replace=False)
    pixels_to_train = flat_pixels[indices]

    centroids = pixels_to_train[np.random.choice(actual_sample_size, k, replace=False)]

    for _ in range(max_iters):
        dists = np.linalg.norm(pixels_to_train[:, np.newaxis] - centroids, axis=2)
        labels = np.argmin(dists, axis=1)

        new_centroids = np.array([
            pixels_to_train[labels == j].mean(axis=0) if np.any(labels == j)
            else centroids[j]
            for j in range(k)
        ])

        if np.allclose(centroids, new_centroids, atol=1.0):
            break

        centroids = new_centroids

    quantized_pixels = np.zeros_like(flat_pixels)
    batch_size = 500000

    for i in range(0, flat_pixels.shape[0], batch_size):
        batch = flat_pixels[i:i + batch_size]
        dists_full = np.linalg.norm(batch[:, np.newaxis] - centroids, axis=2)
        full_labels = np.argmin(dists_full, axis=1)
        quantized_pixels[i:i + batch_size] = centroids[full_labels]

    quantized_img = quantized_pixels.reshape(H, W, C).astype(np.uint8)
    return Image.fromarray(quantized_img)


def load_binary(path, threshold=128):
    img = path.convert('L')
    img = img.filter(ImageFilter.MedianFilter(size=3))
    arr = np.array(img)
    return arr > 180


def hough_lines(binary, angles_deg=(0, 45, 90, 135), threshold=50, nms=3):
    H, W = binary.shape
    ys, xs = np.nonzero(binary)
    diag = int(math.ceil(math.hypot(H, W)))
    n_rho = 2 * diag + 1

    found = []
    for adeg in angles_deg:
        th = math.radians(adeg)
        ct, st = math.cos(th), math.sin(th)

        rho = np.round(xs * ct + ys * st).astype(int) + diag
        hist = np.bincount(rho, minlength=n_rho)

        for i in range(n_rho):
            if hist[i] < threshold:
                continue
            lo, hi = max(0, i - nms), min(n_rho, i + nms + 1)
            if hist[i] == hist[lo:hi].max():
                found.append((adeg, i - diag, int(hist[i])))

    found.sort(key=lambda t: -t[2])
    return found


def get_line_points(rho, angle_deg, H, W):
    th = math.radians(angle_deg)
    ct, st = math.cos(th), math.sin(th)

    x0 = rho * ct
    y0 = rho * st

    t = math.hypot(H, W)

    x1 = int(round(x0 - t * st))
    y1 = int(round(y0 + t * ct))
    x2 = int(round(x0 + t * st))
    y2 = int(round(y0 - t * ct))

    return (x1, y1), (x2, y2)


def clip_line(x1, y1, x2, y2, W, H):
    dx = x2 - x1
    dy = y2 - y1
    p = [-dx, dx, -dy, dy]
    q = [x1, W - 1 - x1, y1, H - 1 - y1]
    u1, u2 = 0.0, 1.0

    for pi, qi in zip(p, q):
        if pi == 0:
            if qi < 0:
                return None
        else:
            t = qi / pi
            if pi < 0:
                u1 = max(u1, t)
            else:
                u2 = min(u2, t)
            if u1 > u2:
                return None

    nx1 = int(round(x1 + u1 * dx))
    ny1 = int(round(y1 + u1 * dy))
    nx2 = int(round(x1 + u2 * dx))
    ny2 = int(round(y1 + u2 * dy))
    return nx1, ny1, nx2, ny2


def hough_circles(binary, grid_step=10, r_min=10, r_max=60,
                  abs_threshold=30, ratio_threshold=0.3, nms_dist=15):
    H, W = binary.shape
    ys, xs = np.nonzero(binary)
    found = []

    for cy in range(0, H, grid_step):
        for cx in range(0, W, grid_step):
            d = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
            d = np.round(d).astype(int)

            m = (d >= r_min) & (d <= r_max)
            d = d[m]
            if d.size == 0:
                continue

            hist = np.bincount(d, minlength=r_max + 1)

            for r in range(r_min, r_max + 1):
                dynamic_threshold = max(abs_threshold, int(2 * math.pi * r * ratio_threshold))

                if hist[r] < dynamic_threshold:
                    continue

                lo, hi = max(r_min, r - 2), min(r_max, r + 2)
                if hist[r] == hist[lo:hi + 1].max():
                    found.append((cx, cy, r, int(hist[r])))

    found.sort(key=lambda t: -t[3])
    final_circles = []

    for c in found:
        cx, cy, r, votes = c
        is_duplicate = False

        for fc in final_circles:
            fcx, fcy, fr, _ = fc
            dist = math.hypot(cx - fcx, cy - fcy)

            if dist < nms_dist:
                is_duplicate = True
                break

        if not is_duplicate:
            final_circles.append(c)

    return final_circles


def bresenham_line_mod(image, binary, x0, y0, x1, y1, color=(255, 255, 255)):
    pixels = image.load()
    pixels1 = binary.load()
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    while True:
        if pixels1[x0, y0] != (0, 0, 0):
            pixels[x0, y0] = color
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy


def bresenham_circle(image, xc, yc, r, color=(255, 255, 255)):
    pixels = image.load()
    W, H = image.size

    if r < 0:
        return

    if xc + r < 0 or xc - r >= W or yc + r < 0 or yc - r >= H:
        return

    def put_symmetry(x, y):
        coords = (
            (xc + x, yc + y),
            (xc - x, yc + y),
            (xc + x, yc - y),
            (xc - x, yc - y),
            (xc + y, yc + x),
            (xc - y, yc + x),
            (xc + y, yc - x),
            (xc - y, yc - x),
        )
        for px, py in coords:
            if 0 <= px < W and 0 <= py < H:
                pixels[px, py] = color

    x = 0
    y = r
    d = 3 - 2 * r

    while x <= y:
        put_symmetry(x, y)
        if d < 0:
            d += 4 * x + 6
        else:
            d += 4 * (x - y) + 10
            y -= 1
        x += 1


def bresenham_circle_mod(image, binary, xc, yc, r, color=(255, 255, 255)):
    pixels = image.load()
    pixels1 = binary.load()
    W, H = image.size

    if r < 0:
        return

    if xc + r < 0 or xc - r >= W or yc + r < 0 or yc - r >= H:
        return

    def put_symmetry(x, y):
        coords = (
            (xc + x, yc + y),
            (xc - x, yc + y),
            (xc + x, yc - y),
            (xc - x, yc - y),
            (xc + y, yc + x),
            (xc - y, yc + x),
            (xc + y, yc - x),
            (xc - y, yc - x),
        )
        for px, py in coords:
            if 0 <= px < W and 0 <= py < H and pixels1[px, py] != (0, 0, 0):
                pixels[px, py] = color

    x = 0
    y = r
    d = 3 - 2 * r

    while x <= y:
        put_symmetry(x, y)
        if d < 0:
            d += 4 * x + 6
        else:
            d += 4 * (x - y) + 10
            y -= 1
        x += 1

def harris_dectect(image, porog):
    pixels = image.convert("L").load()
    width, height = image.size
    mins = []
    for x in range(1, width - 4):
        for y in range(1, height - 4):
            sums = []
            for u in range(-1, 2):
                for v in range(-1, 2):
                    sum = 0
                    if (u == 0 and v == 0):
                        continue
                    for i in range(-1, 2):
                        for j in range(-1, 2):
                            sum += math.pow((pixels[i + u + x, j + v + y] - pixels[i + x, j + y]), 2)
                    sums.append(sum)
            if min(sums) > porog:
                mins.append((x, y, min(sums)))
    return mins

def filter_sobel(image):
    pixels = image.load()
    width, height = image.size
    pixels1 = {}
    g_x = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    g_y = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
    weight_sum = 0.0
    # for x in range(-1, 2):  # (-2, 4) для 9на9
    #     for y in range(-1, 2):  # (-2, 4) для 9на9
    #         weight = math.exp(-(math.pow(x, 2) + math.pow(y, 2)) / (2 * pow(sigma, 2)))
    #         kernel_weights.append((x, y, weight))
    #         weight_sum += weight
    for i in range(width):
        for j in range(height):
            pixels1[i, j] = pixels[i, j]
    for i in range(3, width-5):
        for j in range(3, height-5):
            sum_0_gx = 0
            sum_1_gx = 0
            sum_2_gx = 0
            sum_0_gy = 0
            sum_1_gy = 0
            sum_2_gy = 0
            for x in range(-1, 2):
                for y in range(-1, 2):
                    sum_0_gx += pixels1[i + x, j + y][0] * g_x[x][y]
                    sum_1_gx += pixels1[i + x, j + y][1] * g_x[x][y]
                    sum_2_gx += pixels1[i + x, j + y][2] * g_x[x][y]
                    sum_0_gy += pixels1[i + x, j + y][0] * g_y[x][y]
                    sum_1_gy += pixels1[i + x, j + y][1] * g_y[x][y]
                    sum_2_gy += pixels1[i + x, j + y][2] * g_y[x][y]
            pixels[i, j] = (int(math.sqrt(math.pow(sum_0_gx, 2) + math.pow(sum_0_gy, 2))), int(math.sqrt(math.pow(sum_1_gx, 2) + math.pow(sum_1_gy, 2))), int(math.sqrt(math.pow(sum_2_gx, 2) + math.pow(sum_2_gy, 2))))


def filter_binary(image, t):
    pixels = image.load()
    pixels1 = {}
    width, height = image.size
    for i in range(width):
        for j in range(height):
            pixels1[i, j] = pixels[i, j]
    for i in range(width):
        for j in range(height):
            r = pixels[i, j][0]
            g = pixels[i, j][1]
            b = pixels[i, j][2]
            flag = 0
            if pixels[i, j][0] < t:
                r = 0
            else:
                flag = 1
                r = 255
            if pixels[i, j][1] < t:
                g = 0
            else:
                flag = 1
                g = 255
            if pixels[i, j][2] < t:
                b = 0
            else:
                flag = 1
                b = 255
            if flag == 1:
                pixels[i, j] = (255, 255, 255)
            else:
                pixels[i, j] = (0, 0, 0)


def filter_gauss(image):
    sigma = 0.5
    pixels = image.load()
    pixels1 = {}
    kernel_weights = []
    width, height = image.size
    weight_sum = 0.0
    for x in range(-1, 2):
        for y in range(-1, 2):
            weight = math.exp(-(math.pow(x, 2) + math.pow(y, 2)) / (2 * pow(sigma, 2)))
            kernel_weights.append((x, y, weight))
            weight_sum += weight
    for i in range(width):
        for j in range(height):
            pixels1[i, j] = pixels[i, j]
    for i in range(3, width - 5):
        for j in range(3, height - 5):
            sum_0 = 0
            sum_1 = 0
            sum_2 = 0
            for x, y, weight in kernel_weights:
                sum_0 += pixels1[i + x, j + y][0] * weight
                sum_1 += pixels1[i + x, j + y][1] * weight
                sum_2 += pixels1[i + x, j + y][2] * weight
            pixels[i, j] = (int(sum_0 / weight_sum), int(sum_1 / weight_sum), int(sum_2 / weight_sum))


def bresenham_line_t(image, x0, y0, x1, y1, color=(255, 0, 0), thickness=3):
    pixels = image.load()
    W, H = image.size
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    r = thickness // 2

    while True:
        for oy in range(-r, r + 1):
            for ox in range(-r, r + 1):
                px, py = x0 + ox, y0 + oy
                if 0 <= px < W and 0 <= py < H:
                    pixels[px, py] = color

        if x0 == x1 and y0 == y1:
            break

        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy


def draw_rectangles_t(image, rects, color=(255, 0, 0), thickness=3):
    for r in rects:
        if isinstance(r, dict):
            if "corners" in r and len(r["corners"]) == 8:
                c = r["corners"]
                pts = [(c[0], c[1]), (c[2], c[3]), (c[4], c[5]), (c[6], c[7])]
            elif "bbox" in r:
                x0, y0, x1, y1 = r["bbox"]
                pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            else:
                continue
        else:
            r = list(r)
            if len(r) == 4 and all(isinstance(v, (int, float)) for v in r):
                x0, y0, x1, y1 = r
                pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            elif len(r) == 4:
                pts = [(int(p[0]), int(p[1])) for p in r]
            else:
                continue

        for i in range(4):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % 4]
            bresenham_line_t(image, x0, y0, x1, y1, color, thickness)

def bresenham_circle_t(image, xc, yc, r, color=(255, 255, 255), thickness=7):
    if thickness < 1:
        thickness = 1

    half = thickness // 2
    start = -half
    end = thickness - half - 1

    for dr in range(start, end + 1):
        rr = r + dr
        if rr >= 0:
            bresenham_circle(image, xc, yc, rr, color)

def main():
    src = "pole.jpeg"
    img = Image.open(src)
    img.load()

    img = kmeans_color_quantization(img, k=3)
    filter_binary(img, 230)
    filter_gauss(img)
    filter_gauss(img)
    img_b = img
    img = Image.open(src)
    img.load()
    rects = find_rectangles_dfs(
        img_b,
        color=(255, 255, 255),
        tol=80,
        min_len=12,
        min_area=400,
        max_edges=100
    )
    img_n = img_b.copy()
    draw_rectangles_t(img_n, rects, (0, 0, 0), thickness=3)
    binary = load_binary(img_n, threshold=128)
    circles = hough_circles(
        binary,
        grid_step=5,
        r_min=5,
        r_max=50,
        abs_threshold=5,
        ratio_threshold=0.1,
        nms_dist=100
    )
    img_l = img_n.copy()
    draw_rectangles_t(img_l, rects, (0, 0, 0), thickness=7)
    for l in circles:
        bresenham_circle_t(img_n, l[0], l[1], l[2], (0, 0, 0), thickness=15)
    binary = load_binary(img_n, threshold=128)
    circles1 = hough_circles(
        binary,
        grid_step=1,
        r_min=1,
        r_max=5,
        abs_threshold=5,
        ratio_threshold=0.1,
        nms_dist=100
    )
    print("Окружности (cx, cy, r, голоса):")
    for c in circles:
        print(" ", c)
    print("Маленькие окружности (cx, cy, r, голоса):")
    for c in circles1:
        print(" ", c)
    for l in circles:
        bresenham_circle_mod(img, img_l, l[0], l[1], l[2], (250, 0, 0))
    for l in circles1:
        bresenham_circle_mod(img, img_n, l[0], l[1], l[2], (250, 0, 0))
    print("Прямоугольники:")
    for r in rects:
        print(" ", r["bbox"], "dirs =", r["directions"])
    draw_rectangles(img, rects, (0, 0, 255))
    img.save("output.jpeg")
    img.show()


if __name__ == "__main__":
    main()