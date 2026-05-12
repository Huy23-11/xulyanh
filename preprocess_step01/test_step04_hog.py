"""
test_step04_hog.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Kiểm tra bước HOG Feature Extraction:
  - Shape vector đúng và nhất quán
  - Không có giá trị NaN / Inf
  - Visualize gradient và HOG cell để hiểu thuật toán
  - So sánh HOG của vùng có vật thể vs vùng nền trống

Thuần numpy — tự cài HOG từ đầu, không dùng skimage/cv2
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import numpy as np
import cv2
import sys
import os

# ── Cấu hình HOG ──────────────────────────────────────────────────────
WIN_SIZE        = 64      # kích thước patch đầu vào
N_BINS          = 9       # số bin góc (0°–180°, mỗi bin = 20°)
CELL_SIZE       = 8       # mỗi cell = 8×8 pixel
CELLS_PER_BLOCK = 2       # mỗi block = 2×2 cells
BLOCK_STRIDE    = 1       # block trượt 1 cell mỗi bước (overlap 50%)

# Số cell theo mỗi chiều trong 1 patch 64×64
N_CELLS = WIN_SIZE // CELL_SIZE                        # = 8
# Số block theo mỗi chiều
N_BLOCKS = N_CELLS - CELLS_PER_BLOCK + 1              # = 7  (với block_stride=1)
# Độ dài vector HOG = n_blocks × n_blocks × cpb × cpb × n_bins
HOG_DIM = N_BLOCKS * N_BLOCKS * CELLS_PER_BLOCK * CELLS_PER_BLOCK * N_BINS
# = 7 × 7 × 2 × 2 × 9 = 1764


# ══════════════════════════════════════════════
#  RESIZE (dùng lại)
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


# ══════════════════════════════════════════════
#  HOG — TỰ CÀI TỪNG BƯỚC
# ══════════════════════════════════════════════

def rgb_to_gray(image):
    """
    Chuyển BGR → Grayscale (BT.601).
    HOG làm việc trên ảnh xám vì nó quan tâm đến gradient cường độ,
    không phải màu sắc.
    """
    if image.ndim == 2:
        return image.astype(np.float64)
    B = image[:, :, 0].astype(np.float64)
    G = image[:, :, 1].astype(np.float64)
    R = image[:, :, 2].astype(np.float64)
    return 0.299 * R + 0.587 * G + 0.114 * B


def compute_gradients(gray):
    """
    BƯỚC 1 của HOG: Tính gradient theo chiều ngang (Gx) và dọc (Gy).

    Dùng bộ lọc Sobel [-1, 0, 1]:
        Gx[r,c] = gray[r, c+1] - gray[r, c-1]   (đạo hàm theo x)
        Gy[r,c] = gray[r+1, c] - gray[r-1, c]   (đạo hàm theo y)

    Từ Gx, Gy tính:
        Magnitude (độ lớn) : M  = sqrt(Gx² + Gy²)
        Angle    (góc hướng): θ  = arctan(Gy / Gx)  (0°–180°, không phân biệt dấu)

    Tại sao dùng unsigned angle (0–180) không dùng (0–360)?
    Vì cạnh nằm ngang nhìn từ trên-xuống hay dưới-lên đều là "cạnh ngang"
    → HOG không quan tâm chiều, chỉ quan tâm hướng.
    """
    h, w = gray.shape

    # Pad biên để không mất pixel ở rìa
    padded = np.pad(gray, 1, mode='reflect')

    Gx = padded[1:h+1, 2:w+2] - padded[1:h+1, 0:w]   # phải - trái
    Gy = padded[2:h+2, 1:w+1] - padded[0:h,   1:w+1]  # dưới  - trên

    magnitude = np.sqrt(Gx**2 + Gy**2)
    angle     = np.degrees(np.arctan2(np.abs(Gy), np.abs(Gx)))  # 0–90°
    # Đưa về 0–180° đầy đủ
    angle = np.where(Gx < 0, 180.0 - angle, angle)
    angle = np.clip(angle, 0.0, 179.9)

    return magnitude, angle


def build_cell_histograms(magnitude, angle,
                           cell_size=CELL_SIZE, n_bins=N_BINS):
    """
    BƯỚC 2 của HOG: Chia ảnh thành các cell (8×8px),
    mỗi cell tạo 1 histogram 9 bin về hướng gradient.

    Mỗi pixel bỏ phiếu vào 2 bin gần nhất (soft binning)
    với trọng số tỉ lệ với magnitude:

        bin_low  = floor(θ / bin_width)
        bin_high = bin_low + 1
        weight_high = (θ - bin_low * bin_width) / bin_width
        weight_low  = 1 - weight_high

    Soft binning giúp HOG ít nhạy cảm với thay đổi nhỏ của góc.

    Trả về: mảng (n_cells_y, n_cells_x, n_bins)
    """
    h, w = magnitude.shape
    n_cells_y = h // cell_size
    n_cells_x = w // cell_size
    bin_width = 180.0 / n_bins   # = 20° mỗi bin

    cell_hists = np.zeros((n_cells_y, n_cells_x, n_bins))

    for cy in range(n_cells_y):
        for cx in range(n_cells_x):
            r0 = cy * cell_size
            c0 = cx * cell_size
            cell_mag = magnitude[r0:r0+cell_size, c0:c0+cell_size]
            cell_ang = angle[r0:r0+cell_size, c0:c0+cell_size]

            # Soft binning
            bin_idx_low  = (cell_ang / bin_width).astype(np.int32) % n_bins
            bin_idx_high = (bin_idx_low + 1) % n_bins
            weight_high  = (cell_ang / bin_width) - np.floor(cell_ang / bin_width)
            weight_low   = 1.0 - weight_high

            # Tích lũy vào histogram của cell này
            for b in range(n_bins):
                cell_hists[cy, cx, b] += np.sum(
                    cell_mag * (bin_idx_low == b) * weight_low)
                cell_hists[cy, cx, b] += np.sum(
                    cell_mag * (bin_idx_high == b) * weight_high)

    return cell_hists


def normalize_blocks(cell_hists,
                      cells_per_block=CELLS_PER_BLOCK,
                      block_stride=BLOCK_STRIDE):
    """
    BƯỚC 3 của HOG: Chuẩn hóa theo block (L2-Hys).

    Vấn đề: histogram của cell thay đổi khi ánh sáng thay đổi.
    Giải pháp: nhóm 2×2 cells thành 1 block, chuẩn hóa vector block
    → HOG bất biến với thay đổi ánh sáng cục bộ.

    L2-Hys:
        1. v = vector block (2×2×9 = 36 phần tử)
        2. v = v / sqrt(||v||² + ε²)   (chuẩn hóa L2 lần 1)
        3. clip v về [0, 0.2]           (giảm ảnh hưởng gradient lớn)
        4. v = v / sqrt(||v||² + ε²)   (chuẩn hóa L2 lần 2)

    Block trượt qua từng cell (stride=1 → overlap 50%).
    Trả về: vector 1D (n_blocks_y × n_blocks_x × cpb × cpb × n_bins)
    """
    n_cells_y, n_cells_x, n_bins = cell_hists.shape
    n_blocks_y = n_cells_y - cells_per_block + 1  # = 7
    n_blocks_x = n_cells_x - cells_per_block + 1  # = 7

    eps = 1e-6
    features = []

    for by in range(n_blocks_y):
        for bx in range(n_blocks_x):
            # Lấy block 2×2 cells
            block = cell_hists[by:by+cells_per_block,
                               bx:bx+cells_per_block, :].flatten()

            # L2-Hys
            norm1 = np.sqrt(np.dot(block, block) + eps**2)
            block = block / norm1
            block = np.clip(block, 0, 0.2)
            norm2 = np.sqrt(np.dot(block, block) + eps**2)
            block = block / norm2

            features.append(block)

    return np.concatenate(features)


def extract_hog(patch_bgr):
    """
    Hàm HOG hoàn chỉnh: patch 64×64 BGR → vector 1764 chiều.

    Pipeline:
        BGR patch
          ↓ rgb_to_gray
        Gray (64×64)
          ↓ compute_gradients
        Magnitude (64×64) + Angle (64×64)
          ↓ build_cell_histograms
        Cell hists (8×8×9)
          ↓ normalize_blocks
        Feature vector (1764,)
    """
    assert patch_bgr.shape[0] == WIN_SIZE and patch_bgr.shape[1] == WIN_SIZE, \
        f"Patch phải là {WIN_SIZE}×{WIN_SIZE}, nhận được {patch_bgr.shape}"

    gray       = rgb_to_gray(patch_bgr)
    mag, ang   = compute_gradients(gray)
    cell_hists = build_cell_histograms(mag, ang)
    features   = normalize_blocks(cell_hists)

    return features


# ══════════════════════════════════════════════
#  KIỂM TRA
# ══════════════════════════════════════════════

def check_hog_vector(feat, label=""):
    """Kiểm tra 4 tiêu chí của 1 vector HOG."""
    t1 = (feat.shape == (HOG_DIM,))
    t2 = not np.any(np.isnan(feat))
    t3 = not np.any(np.isinf(feat))
    t4 = feat.min() >= 0 and feat.max() <= 1.0 + 1e-6   # sau normalize

    all_pass = t1 and t2 and t3 and t4
    status   = "✅ PASS" if all_pass else "❌ FAIL"

    print(f"  {status}  {label}")
    print(f"         Shape : {feat.shape}  (cần {(HOG_DIM,)})  {'✓' if t1 else '✗'}")
    print(f"         NaN   : {'không có ✓' if t2 else 'CÓ NaN! ✗'}")
    print(f"         Inf   : {'không có ✓' if t3 else 'CÓ Inf! ✗'}")
    print(f"         Range : [{feat.min():.4f}, {feat.max():.4f}]  "
          f"(cần [0,1])  {'✓' if t4 else '✗'}")
    print(f"         Mean  : {feat.mean():.4f}  |  Std: {feat.std():.4f}")
    return all_pass


# ══════════════════════════════════════════════
#  VISUALIZE
# ══════════════════════════════════════════════

def visualize_gradients(patch_bgr):
    """
    Trả về 3 ảnh: patch gốc, magnitude map, angle map (màu HSV).
    """
    gray     = rgb_to_gray(patch_bgr)
    mag, ang = compute_gradients(gray)

    # Normalize magnitude về 0–255 để hiển thị
    mag_vis = (mag / (mag.max() + 1e-6) * 255).astype(np.uint8)

    # Góc → màu HSV: hue = angle / 180 * 179
    hue   = (ang / 180.0 * 179).astype(np.uint8)
    sat   = np.ones_like(hue) * 255
    val   = (mag / (mag.max() + 1e-6) * 255).astype(np.uint8)
    hsv   = np.stack([hue, sat, val], axis=-1)
    ang_vis = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    return patch_bgr, mag_vis, ang_vis


def visualize_cell_histograms(patch_bgr, max_cells=4):
    """
    Vẽ histogram của max_cells ô cell góc trên-trái lên ảnh.
    Giúp hiểu HOG đang "thấy" gì bên trong patch.
    """
    gray       = rgb_to_gray(patch_bgr)
    mag, ang   = compute_gradients(gray)
    cell_hists = build_cell_histograms(mag, ang)

    HIST_W, HIST_H = 160, 80
    BAR_MAX        = HIST_H - 20
    BIN_W          = HIST_W // N_BINS
    BIN_COLORS     = [(int(i/N_BINS*200), 100, 255-int(i/N_BINS*200))
                      for i in range(N_BINS)]

    n = min(max_cells, N_CELLS * N_CELLS)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols

    canvas = np.ones((rows * (HIST_H + 8) + 30,
                      cols * (HIST_W + 8),
                      3), dtype=np.uint8) * 30

    idx = 0
    for cy in range(N_CELLS):
        for cx in range(N_CELLS):
            if idx >= n:
                break
            hist = cell_hists[cy, cx]
            if hist.max() > 0:
                hist_norm = hist / hist.max()
            else:
                hist_norm = hist

            row_i = idx // cols
            col_i = idx  % cols
            x_off = col_i * (HIST_W + 8) + 4
            y_off = row_i * (HIST_H + 8) + 4

            # Vẽ từng bin
            for b in range(N_BINS):
                bar_h = int(hist_norm[b] * BAR_MAX)
                bx    = x_off + b * BIN_W
                by    = y_off + HIST_H - bar_h
                cv2.rectangle(canvas,
                              (bx, by), (bx + BIN_W - 2, y_off + HIST_H),
                              BIN_COLORS[b], -1)

            # Nhãn
            cv2.putText(canvas, f"cell({cy},{cx})",
                        (x_off, y_off + HIST_H + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)
            idx += 1
        if idx >= n:
            break

    title = np.zeros((28, canvas.shape[1], 3), dtype=np.uint8)
    cv2.putText(title, f"Cell histograms (9 bins, 0-180 deg) — {n} cells dau",
                (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 80), 1)
    return np.vstack([title, canvas])


def make_comparison_panel(patch_obj, patch_bg, feat_obj, feat_bg):
    """
    So sánh HOG của vùng có vật thể vs vùng nền.
    Vẽ gradient magnitude và vẽ top-10 bin nổi bật nhất.
    """
    def draw_top_bins(feat, label, w=320, h=100):
        panel = np.ones((h, w, 3), dtype=np.uint8) * 25
        top10_idx = np.argsort(feat)[-10:][::-1]
        bar_w = w // 10
        for i, idx in enumerate(top10_idx):
            bar_h = int(feat[idx] * (h - 30))
            bx = i * bar_w
            by = h - bar_h - 15
            cv2.rectangle(panel, (bx+2, by), (bx+bar_w-2, h-15),
                          (0, 180, 255), -1)
            cv2.putText(panel, str(idx),
                        (bx + 2, h - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (180, 180, 180), 1)
        cv2.putText(panel, f"{label}  (top-10 bins)",
                    (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 220, 80), 1)
        return panel

    TARGET = 128
    def zoom(img):
        return resize_bilinear(img, TARGET, TARGET)

    _, mag_obj, ang_obj = visualize_gradients(patch_obj)
    _, mag_bg,  ang_bg  = visualize_gradients(patch_bg)

    # mag_vis là 2D grayscale → chuyển sang BGR để hstack với ảnh 3 kênh
    if mag_obj.ndim == 2:
        mag_obj = np.stack([mag_obj, mag_obj, mag_obj], axis=-1)
    if mag_bg.ndim == 2:
        mag_bg  = np.stack([mag_bg,  mag_bg,  mag_bg],  axis=-1)

    row1 = np.hstack([zoom(patch_obj), zoom(mag_obj), zoom(ang_obj),
                      np.ones((TARGET, 20, 3), dtype=np.uint8) * 20,
                      zoom(patch_bg),  zoom(mag_bg),  zoom(ang_bg)])

    panel_obj = draw_top_bins(feat_obj, "Vung co vat the")
    panel_bg  = draw_top_bins(feat_bg,  "Vung nen trong")

    # Pad về cùng chiều rộng
    w_max = max(row1.shape[1], panel_obj.shape[1] + 20 + panel_bg.shape[1])
    def pad_w(img, target_w):
        d = target_w - img.shape[1]
        if d <= 0:
            return img
        return np.pad(img, ((0,0),(0,d),(0,0)), constant_values=20)

    row1     = pad_w(row1, w_max)
    row2     = pad_w(np.hstack([panel_obj,
                                np.ones((100, 20, 3), dtype=np.uint8)*20,
                                panel_bg]), w_max)

    title = np.zeros((30, w_max, 3), dtype=np.uint8)
    cv2.putText(title,
                "TRAI: patch goc / gradient magnitude / angle (mau sac)  |"
                "  PHAI: tuong tu vung nen",
                (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    return np.vstack([title, row1,
                      np.ones((6, w_max, 3), dtype=np.uint8)*40,
                      row2])


# ══════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════

def main():
    if len(sys.argv) < 2:
        print("\nCách dùng:")
        print("  python test_step04_hog.py <ảnh>")
        print("\nVí dụ:")
        print("  python test_step04_hog.py test_images/2cats.png")
        sys.exit(0)

    img_path = sys.argv[1]
    original = cv2.imread(img_path)
    if original is None:
        print(f"[ERROR] Không đọc được: {img_path}")
        sys.exit(1)

    os.makedirs("debug_output", exist_ok=True)

    # Resize về max 800px
    h0, w0   = original.shape[:2]
    long_side = max(h0, w0)
    if long_side > 800:
        s     = 800 / long_side
        base  = resize_bilinear(original, int(h0*s), int(w0*s))
    else:
        base  = original
    bh, bw = base.shape[:2]

    print(f"\n{'═'*55}")
    print(f"  TEST BƯỚC 4 — HOG FEATURE EXTRACTION")
    print(f"  Ảnh base : {bw}×{bh}")
    print(f"  Config   : win={WIN_SIZE}px | cell={CELL_SIZE}px | "
          f"bins={N_BINS} | cpb={CELLS_PER_BLOCK}")
    print(f"  HOG dim  : {N_BLOCKS}×{N_BLOCKS}×{CELLS_PER_BLOCK}×"
          f"{CELLS_PER_BLOCK}×{N_BINS} = {HOG_DIM}")
    print(f"{'═'*55}")

    # ── Lấy 3 patch để test ──────────────────────────────────
    # Patch 1: góc trên-trái (thường là nền)
    # Patch 2: giữa ảnh (thường có vật thể)
    # Patch 3: góc dưới-phải
    patches = []
    positions = [
        (0,           0,            "Goc tren-trai (nen)"),
        ((bh-WIN_SIZE)//2, (bw-WIN_SIZE)//2, "Giua anh (co the co vat the)"),
        (max(0,bh-WIN_SIZE), max(0,bw-WIN_SIZE), "Goc duoi-phai"),
    ]
    for (y, x, label) in positions:
        y = min(y, bh - WIN_SIZE)
        x = min(x, bw - WIN_SIZE)
        patch = base[y:y+WIN_SIZE, x:x+WIN_SIZE]
        patch = resize_bilinear(patch, WIN_SIZE, WIN_SIZE)
        patches.append((patch, label, x, y))

    # ── Chạy HOG và kiểm tra ──────────────────────────────────
    print(f"\n  KIỂM TRA VECTOR HOG:")
    print(f"  {'─'*50}")
    all_ok  = True
    feats   = []
    for patch, label, x, y in patches:
        print(f"\n  Patch: {label}  tại ({x},{y})")
        feat = extract_hog(patch)
        ok   = check_hog_vector(feat, label)
        feats.append(feat)
        if not ok:
            all_ok = False

    # ── Kiểm tra nhất quán shape ──────────────────────────────
    print(f"\n  KIỂM TRA NHẤT QUÁN SHAPE (10 patch ngẫu nhiên):")
    print(f"  {'─'*50}")
    rng       = np.random.default_rng(42)
    shapes_ok = True
    for i in range(10):
        ry = int(rng.integers(0, bh - WIN_SIZE + 1))
        rx = int(rng.integers(0, bw - WIN_SIZE + 1))
        p  = base[ry:ry+WIN_SIZE, rx:rx+WIN_SIZE]
        p  = resize_bilinear(p, WIN_SIZE, WIN_SIZE)
        f  = extract_hog(p)
        ok = (f.shape == (HOG_DIM,))
        if not ok:
            shapes_ok = False
            print(f"  ✗  Patch #{i} shape={f.shape} KHÁC {HOG_DIM}!")
    if shapes_ok:
        print(f"  ✓  10/10 patch ngẫu nhiên đều ra shape ({HOG_DIM},) — nhất quán")
    all_ok = all_ok and shapes_ok

    # ── So sánh vật thể vs nền ────────────────────────────────
    feat_obj = feats[1]   # giữa ảnh
    feat_bg  = feats[0]   # góc trên-trái

    diff = np.linalg.norm(feat_obj - feat_bg)
    print(f"\n  SO SÁNH HOG: vật thể vs nền")
    print(f"  {'─'*50}")
    print(f"  Khoảng cách Euclidean : {diff:.4f}")
    if diff > 0.5:
        print(f"  ✓  2 vùng khác nhau rõ rệt — HOG phân biệt tốt")
    else:
        print(f"  ⚠️  2 vùng khá giống nhau — có thể cả 2 đều là nền?")

    # ── Lưu ảnh visualize ─────────────────────────────────────
    # 1. Patch + gradient magnitude + angle map cho 3 patch
    VIS_SIZE = 128
    rows_vis = []
    for patch, label, x, y in patches:
        p_vis, mag_vis, ang_vis = visualize_gradients(patch)
        row = np.hstack([
            resize_bilinear(p_vis,   VIS_SIZE, VIS_SIZE),
            resize_bilinear(cv2.cvtColor(mag_vis, cv2.COLOR_GRAY2BGR) if mag_vis.ndim==2 else mag_vis,
                           VIS_SIZE, VIS_SIZE),
            resize_bilinear(ang_vis, VIS_SIZE, VIS_SIZE),
        ])
        bar = np.zeros((22, row.shape[1], 3), dtype=np.uint8)
        cv2.putText(bar, f"{label}  @ ({x},{y})",
                    (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 80), 1)
        rows_vis.append(np.vstack([bar, row]))

    col_title = np.zeros((22, VIS_SIZE*3, 3), dtype=np.uint8)
    for i, t in enumerate(["Patch goc", "Gradient Magnitude", "Angle (mau)"]):
        cv2.putText(col_title, t,
                    (i*VIS_SIZE + 4, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150,150,150), 1)
    header = np.vstack([col_title])
    sep    = np.ones((4, VIS_SIZE*3, 3), dtype=np.uint8) * 60
    vis_stacked = np.vstack(
        [header] + [item for r in rows_vis for item in [r, sep]]
    )
    cv2.imwrite("debug_output/test_step04_gradients.jpg", vis_stacked)

    # 2. Cell histograms của patch giữa ảnh
    cell_vis = visualize_cell_histograms(patches[1][0], max_cells=8)
    cv2.imwrite("debug_output/test_step04_cell_histograms.jpg", cell_vis)

    # 3. So sánh vật thể vs nền
    cmp_panel = make_comparison_panel(
        patches[1][0], patches[0][0], feat_obj, feat_bg)
    cv2.imwrite("debug_output/test_step04_object_vs_bg.jpg", cmp_panel)

    # ── Kết quả ───────────────────────────────────────────────
    print(f"\n{'═'*55}")
    print(f"  KẾT QUẢ: {'✅ TẤT CẢ PASS' if all_ok else '❌ CÓ LỖI'}")
    print(f"{'─'*55}")
    print(f"  📁 test_step04_gradients.jpg")
    print(f"     → Patch gốc | Gradient magnitude | Angle map (3 vị trí)")
    print(f"  📁 test_step04_cell_histograms.jpg")
    print(f"     → Histogram 9 bin của 8 cell đầu (vùng giữa ảnh)")
    print(f"  📁 test_step04_object_vs_bg.jpg")
    print(f"     → So sánh HOG vùng có vật thể vs nền trống")
    print(f"{'═'*55}\n")

    print(f"  ⚠️  GHI NHỚ: HOG_DIM = {HOG_DIM}")
    print(f"  Khi train KNN, X.shape phải là (N_samples, {HOG_DIM})")
    print(f"  Nếu config HOG thay đổi → phải train lại KNN!\n")


if __name__ == "__main__":
    main()