"""
test_step03_sliding_window.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Kiểm tra bước Sliding Window:
  - Window trượt đúng, bao phủ toàn bộ ảnh
  - Không bỏ sót 4 góc
  - Tổng số window đúng công thức
  - Không window nào vượt ra ngoài biên ảnh
  - Visualize: vẽ tất cả window lên ảnh

Thuần numpy — không dùng hàm xử lý của thư viện
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import numpy as np
import cv2
import sys
import os
import math

WINDOW_SIZE = 64    # kích thước cửa sổ (px)
STRIDE      = 16    # bước trượt (px)
SCALES      = [1.0, 0.75, 0.5, 0.25]


# ══════════════════════════════════════════════
#  RESIZE (dùng lại từ step01)
# ══════════════════════════════════════════════

def resize_bilinear(image, new_h, new_w):
    old_h, old_w = image.shape[:2]
    is_color = (image.ndim == 3)

    row_src = np.clip(
        (np.arange(new_h) + 0.5) * (old_h / new_h) - 0.5, 0, old_h - 1)
    col_src = np.clip(
        (np.arange(new_w) + 0.5) * (old_w / new_w) - 0.5, 0, old_w - 1)

    r0 = np.floor(row_src).astype(np.int32)
    c0 = np.floor(col_src).astype(np.int32)
    r1 = np.minimum(r0 + 1, old_h - 1)
    c1 = np.minimum(c0 + 1, old_w - 1)

    dr = (row_src - r0).reshape(-1, 1)
    dc = (col_src - c0).reshape(1, -1)
    img = image.astype(np.float64)

    if is_color:
        dr = dr[:, :, np.newaxis]
        dc = dc[:, :, np.newaxis]

    Q11 = img[r0[:, None], c0[None, :]]
    Q21 = img[r1[:, None], c0[None, :]]
    Q12 = img[r0[:, None], c1[None, :]]
    Q22 = img[r1[:, None], c1[None, :]]

    result = (1-dr)*(1-dc)*Q11 + dr*(1-dc)*Q21 + \
             (1-dr)*dc*Q12    + dr*dc*Q22
    return np.clip(result, 0, 255).astype(np.uint8)


def smart_resize(image, max_size=800):
    h, w = image.shape[:2]
    long_side = max(h, w)
    if long_side <= max_size:
        return image
    scale = max_size / long_side
    return resize_bilinear(image,
                           int(round(h * scale)),
                           int(round(w * scale)))


def build_pyramid(image, scales=SCALES):
    pyramid = []
    base_h, base_w = image.shape[:2]
    for s in scales:
        new_h = max(1, int(round(base_h * s)))
        new_w = max(1, int(round(base_w * s)))
        layer = resize_bilinear(image, new_h, new_w)
        pyramid.append((s, layer))
    return pyramid


# ══════════════════════════════════════════════
#  SLIDING WINDOW — thuật toán chính
# ══════════════════════════════════════════════

def sliding_window(image, win_size=WINDOW_SIZE, stride=STRIDE):
    """
    Trượt cửa sổ kích thước win_size × win_size
    qua toàn bộ ảnh với bước nhảy stride.

    TẠI SAO dùng Sliding Window?
    ──────────────────────────────
    HOG+KNN chỉ classify được 1 patch ảnh kích thước cố định (64×64).
    Để tìm vật thể ở VỊ TRÍ BẤT KỲ trong ảnh lớn hơn, ta phải
    "quét" ảnh bằng cách dịch chuyển cửa sổ từ trái→phải, trên→dưới.

    TẠI SAO stride = 16 (không phải 1 hay 64)?
    ────────────────────────────────────────────
    stride=1  : chính xác nhất nhưng cực chậm (64² lần nhiều hơn)
    stride=64 : nhanh nhưng dễ bỏ sót vật thể ở giữa 2 bước nhảy
    stride=16 : cân bằng — cửa sổ liền kề chồng lên nhau 75%,
                vật thể nằm ở đâu cũng bị bắt bởi ít nhất 1 window

    Trả về:
        generator của (x, y, patch)
        x, y : tọa độ góc trên-trái của window trong ảnh
        patch: ảnh crop win_size × win_size
    """
    h, w = image.shape[:2]

    # Sinh tất cả tọa độ y (hàng) rồi x (cột)
    y_positions = list(range(0, h - win_size + 1, stride))
    x_positions = list(range(0, w - win_size + 1, stride))

    # Đảm bảo cạnh phải và cạnh dưới luôn được bao phủ
    if len(y_positions) == 0 or y_positions[-1] != h - win_size:
        if h >= win_size:
            y_positions.append(h - win_size)

    if len(x_positions) == 0 or x_positions[-1] != w - win_size:
        if w >= win_size:
            x_positions.append(w - win_size)

    for y in y_positions:
        for x in x_positions:
            patch = image[y:y + win_size, x:x + win_size]
            yield x, y, patch


def count_windows_formula(h, w, win_size=WINDOW_SIZE, stride=STRIDE):
    """
    Tính số window theo công thức lý thuyết:
        cols = floor((W - win) / stride) + 1
        rows = floor((H - win) / stride) + 1
        total = cols * rows

    Sau đó +1 nếu cạnh cuối chưa được bao phủ đúng,
    nhưng hàm sliding_window() đã xử lý việc này.
    """
    if h < win_size or w < win_size:
        return 0, 0, 0
    cols = (w - win_size) // stride + 1
    rows = (h - win_size) // stride + 1
    return cols, rows, cols * rows


# ══════════════════════════════════════════════
#  KIỂM TRA
# ══════════════════════════════════════════════

def check_sliding_window(image, scale_label="1.0×"):
    """
    Kiểm tra đầy đủ tiêu chí của Sliding Window trên 1 scale.
    Trả về (windows_list, all_pass)
    """
    h, w = image.shape[:2]
    windows = list(sliding_window(image, WINDOW_SIZE, STRIDE))

    cols_formula, rows_formula, total_formula = \
        count_windows_formula(h, w, WINDOW_SIZE, STRIDE)

    print(f"\n  Scale {scale_label}  —  ảnh {w}×{h}")
    print(f"  {'─'*50}")

    all_pass = True

    # ── Tiêu chí 1: Số window đúng công thức ──────────────────
    # cho phép lệch 1 vì cạnh cuối được xử lý thêm
    actual_count = len(windows)
    t1 = abs(actual_count - total_formula) <= (cols_formula + rows_formula + 1)
    print(f"  [{'✓' if t1 else '✗'}] Số window : "
          f"thực tế={actual_count}  "
          f"công thức≈{total_formula}  "
          f"(cols={cols_formula}, rows={rows_formula})")
    if not t1:
        all_pass = False

    # ── Tiêu chí 2: Không window nào vượt biên ─────────────────
    out_of_bound = [(x, y) for x, y, _ in windows
                   if x < 0 or y < 0
                   or x + WINDOW_SIZE > w
                   or y + WINDOW_SIZE > h]
    t2 = len(out_of_bound) == 0
    print(f"  [{'✓' if t2 else '✗'}] Vượt biên : "
          f"{len(out_of_bound)} window  ({'OK' if t2 else 'CÓ LỖI!'})")
    if not t2:
        all_pass = False
        for x, y in out_of_bound[:3]:
            print(f"       ← ({x},{y}) vượt khỏi {w}×{h}")

    # ── Tiêu chí 3: 4 góc được bao phủ ────────────────────────
    all_xy = {(x, y) for x, y, _ in windows}

    corners = {
        "Trên-Trái" : (0,          0          ),
        "Trên-Phải" : (w-WINDOW_SIZE, 0          ),
        "Dưới-Trái" : (0,          h-WINDOW_SIZE),
        "Dưới-Phải" : (w-WINDOW_SIZE, h-WINDOW_SIZE),
    }
    t3 = True
    for name, (cx, cy) in corners.items():
        covered = any(
            cx >= x and cx < x + STRIDE and
            cy >= y and cy < y + STRIDE
            for x, y in all_xy
        ) or (cx, cy) in all_xy

        # Cách đơn giản hơn: góc có nằm trong ít nhất 1 window không?
        covered = any(
            x <= cx < x + WINDOW_SIZE and y <= cy < y + WINDOW_SIZE
            for x, y in all_xy
        )
        icon = "✓" if covered else "✗"
        print(f"  [{icon}] Góc {name} ({cx},{cy}) : "
              f"{'bao phủ ✓' if covered else 'BỎ SÓT ✗'}")
        if not covered:
            t3 = False
            all_pass = False

    # ── Tiêu chí 4: Patch đúng kích thước ─────────────────────
    wrong_size = [(x, y) for x, y, p in windows
                 if p.shape[0] != WINDOW_SIZE or p.shape[1] != WINDOW_SIZE]
    t4 = len(wrong_size) == 0
    print(f"  [{'✓' if t4 else '✗'}] Kích thước patch : "
          f"{'tất cả {WINDOW_SIZE}×{WINDOW_SIZE} ✓' if t4 else f'{len(wrong_size)} patch sai kích thước!'}")
    if not t4:
        all_pass = False

    print(f"  KẾT QUẢ scale {scale_label}: {'✅ PASS' if all_pass else '❌ FAIL'}")
    return windows, all_pass


# ══════════════════════════════════════════════
#  VISUALIZE
# ══════════════════════════════════════════════

def draw_all_windows(image, windows, title="All Windows"):
    """
    Vẽ TẤT CẢ window lên ảnh.
    - Đường kẻ xanh mờ cho window bình thường
    - Đường kẻ đỏ đậm cho 4 window ở 4 góc
    """
    vis = image.copy()
    h, w = image.shape[:2]

    # Xác định 4 window đặc biệt ở góc
    corner_windows = {
        (0,            0           ),
        (w - WINDOW_SIZE, 0           ),
        (0,            h - WINDOW_SIZE),
        (w - WINDOW_SIZE, h - WINDOW_SIZE),
    }

    for x, y, _ in windows:
        is_corner = (x, y) in corner_windows
        color     = (0, 0, 255)  if is_corner else (0, 180, 0)
        thickness = 2            if is_corner else 1
        alpha     = 1.0          if is_corner else 0.25

        if is_corner:
            cv2.rectangle(vis, (x, y), (x+WINDOW_SIZE, y+WINDOW_SIZE),
                          color, thickness)
        else:
            # Vẽ mờ bằng cách blend
            overlay = vis.copy()
            cv2.rectangle(overlay, (x, y),
                          (x+WINDOW_SIZE, y+WINDOW_SIZE), color, 1)
            cv2.addWeighted(overlay, 0.15, vis, 0.85, 0, vis)

    # Vẽ lại 4 góc rõ hơn
    for x, y in corner_windows:
        if 0 <= x <= w - WINDOW_SIZE and 0 <= y <= h - WINDOW_SIZE:
            cv2.rectangle(vis, (x, y), (x+WINDOW_SIZE, y+WINDOW_SIZE),
                          (0, 0, 255), 2)
            cv2.putText(vis, "CORNER",
                        (x + 2, y + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

    # Số lượng window
    cv2.putText(vis, f"{len(windows)} windows  |  win={WINDOW_SIZE}px stride={STRIDE}px",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(vis, title,
                (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    return vis


def draw_4scale_grid(pyramid_windows):
    """
    Tạo grid 2×2: mỗi ô là 1 scale với tất cả window được vẽ.
    pyramid_windows: list of (scale, image, windows_list)
    """
    CELL_W, CELL_H = 440, 360
    PAD = 4

    BORDER_COLORS = [
        (200, 200, 200),
        (0,   200, 255),
        (0,   200, 80 ),
        (80,  80,  255),
    ]

    def make_cell(scale, image, windows, color):
        vis = draw_all_windows(image, windows, title=f"Scale {scale:.2f}×")

        # Fit vào ô
        ih, iw = vis.shape[:2]
        fit_s = min((CELL_W - 2*PAD) / iw, (CELL_H - 2*PAD) / ih)
        fw = max(1, int(iw * fit_s))
        fh = max(1, int(ih * fit_s))
        vis_small = resize_bilinear(vis, fh, fw)

        cell = np.zeros((CELL_H, CELL_W, 3), dtype=np.uint8)
        y_off = (CELL_H - fh) // 2
        x_off = (CELL_W - fw) // 2
        cell[y_off:y_off+fh, x_off:x_off+fw] = vis_small
        cv2.rectangle(cell, (0, 0), (CELL_W-1, CELL_H-1), color, 3)

        lh, lw = image.shape[:2]
        cv2.putText(cell,
                    f"Scale {scale:.2f}x  |  {lw}x{lh}  |  {len(windows)} windows",
                    (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
        return cell

    cells = [make_cell(s, img, wins, BORDER_COLORS[i])
             for i, (s, img, wins) in enumerate(pyramid_windows)]

    top = np.hstack([cells[0], cells[1]])
    bot = np.hstack([cells[2], cells[3]])
    grid = np.vstack([top, bot])

    title_bar = np.zeros((44, grid.shape[1], 3), dtype=np.uint8)
    cv2.putText(title_bar,
                "SLIDING WINDOW — 4 SCALES  |  Xanh=window thường  |  Đỏ=4 góc",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 80), 2)
    return np.vstack([title_bar, grid])


def draw_stride_detail(image):
    """
    Vẽ chi tiết 1 vùng nhỏ (top-left 200×200) để thấy rõ
    stride và sự chồng chéo giữa các window liền kề.
    """
    CROP = min(200, image.shape[0], image.shape[1])
    region = image[:CROP, :CROP].copy()

    # Phóng to vùng này lên để nhìn rõ
    zoom = resize_bilinear(region, CROP * 3, CROP * 3)
    zoom_scale = (CROP * 3) / CROP

    # Vẽ vài window đầu
    count = 0
    COLORS_CYCLE = [(0, 200, 0), (0, 150, 255), (255, 100, 0), (200, 0, 200)]
    for x, y, _ in sliding_window(region, WINDOW_SIZE, STRIDE):
        if count >= 6:
            break
        zx = int(x * zoom_scale)
        zy = int(y * zoom_scale)
        zw = int(WINDOW_SIZE * zoom_scale)
        color = COLORS_CYCLE[count % len(COLORS_CYCLE)]
        cv2.rectangle(zoom, (zx, zy), (zx+zw, zy+zw), color, 2)
        cv2.putText(zoom, f"W{count+1}",
                    (zx + 4, zy + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        count += 1

    cv2.putText(zoom,
                f"stride={STRIDE}px — zoom 3x (6 windows dau)",
                (4, zoom.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

    return zoom


# ══════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════

def main():
    if len(sys.argv) < 2:
        print("\nCách dùng:")
        print("  python test_step03_sliding_window.py <ảnh>")
        print("\nVí dụ:")
        print("  python test_step03_sliding_window.py test_images/2cats.png")
        sys.exit(0)

    img_path = sys.argv[1]
    original = cv2.imread(img_path)
    if original is None:
        print(f"[ERROR] Không đọc được: {img_path}")
        sys.exit(1)

    os.makedirs("debug_output", exist_ok=True)

    base    = smart_resize(original, max_size=800)
    pyramid = build_pyramid(base, SCALES)

    print(f"\n{'═'*55}")
    print(f"  TEST BƯỚC 3 — SLIDING WINDOW")
    print(f"  Ảnh base: {base.shape[1]}×{base.shape[0]}")
    print(f"  Win={WINDOW_SIZE}px | Stride={STRIDE}px | Scales={SCALES}")
    print(f"{'═'*55}")

    # ── Kiểm tra từng scale ───────────────────────────────────
    pyramid_windows = []
    all_ok = True
    total_windows = 0

    for s, layer in pyramid:
        lh, lw = layer.shape[:2]
        if lh < WINDOW_SIZE or lw < WINDOW_SIZE:
            print(f"\n  Scale {s:.2f}× ({lw}×{lh}) — QUÁ NHỎ, bỏ qua")
            pyramid_windows.append((s, layer, []))
            continue

        windows, ok = check_sliding_window(layer, scale_label=f"{s:.2f}×")
        pyramid_windows.append((s, layer, windows))
        total_windows += len(windows)
        if not ok:
            all_ok = False

    print(f"\n  {'─'*55}")
    print(f"  Tổng số windows toàn bộ pyramid: {total_windows}")
    if total_windows > 5000:
        print(f"  ⚠️  Nhiều hơn 5000 → cân nhắc tăng stride lên 32px")
    else:
        print(f"  ✓  Khối lượng hợp lý")

    # ── Lưu ảnh visualize ─────────────────────────────────────
    # 1. Scale 1.0× toàn bộ window
    s1_img, s1_wins = pyramid_windows[0][1], pyramid_windows[0][2]
    vis_full = draw_all_windows(s1_img, s1_wins, title="Scale 1.0x — TẤT CẢ WINDOWS")
    cv2.imwrite("debug_output/test_step03_scale1_all_windows.jpg", vis_full)

    # 2. Zoom góc trên-trái để thấy stride rõ
    zoom_detail = draw_stride_detail(s1_img)
    cv2.imwrite("debug_output/test_step03_stride_detail.jpg", zoom_detail)

    # 3. Grid 2×2 cả 4 scale
    grid = draw_4scale_grid(pyramid_windows)
    cv2.imwrite("debug_output/test_step03_all_scales_grid.jpg", grid)

    # ── Kết quả ───────────────────────────────────────────────
    print(f"\n{'═'*55}")
    print(f"  KẾT QUẢ: {'✅ TẤT CẢ PASS' if all_ok else '❌ CÓ SCALE FAIL'}")
    print(f"{'─'*55}")
    print(f"  📁 debug_output/test_step03_scale1_all_windows.jpg")
    print(f"     → Toàn bộ window scale 1.0x  (xanh=thường, đỏ=góc)")
    print(f"  📁 debug_output/test_step03_stride_detail.jpg")
    print(f"     → Zoom 3x góc trên-trái, thấy rõ stride & chồng chéo")
    print(f"  📁 debug_output/test_step03_all_scales_grid.jpg")
    print(f"     → Grid 2x2 cả 4 scale")
    print(f"{'═'*55}\n")


if __name__ == "__main__":
    main()