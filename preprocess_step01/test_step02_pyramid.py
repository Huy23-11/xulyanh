"""
test_step02_pyramid.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Kiểm tra bước Image Pyramid:
  - 4 scale đúng kích thước: 1.0× 0.75× 0.5× 0.25×
  - Scale nhỏ nhất vẫn ≥ 64px (đủ để trượt 1 window)
  - Không crash, không ra ảnh trắng
  - Hiển thị grid 2×2 để xem bằng mắt

Thuần numpy — không dùng cv2.resize() hay cv2.pyrDown()
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import numpy as np
import cv2
import sys
import os

WINDOW_SIZE = 64                        # kích thước sliding window
SCALES      = [1.0, 0.75, 0.5, 0.25]   # 4 mức của pyramid


# ══════════════════════════════════════════════
#  RESIZE (dùng lại từ step01)
# ══════════════════════════════════════════════

def resize_bilinear(image, new_h, new_w):
    """
    Nội suy song tuyến (xem step01 để biết công thức chi tiết).
    """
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
    return resize_bilinear(image, int(round(h * scale)), int(round(w * scale)))


# ══════════════════════════════════════════════
#  IMAGE PYRAMID
# ══════════════════════════════════════════════

def build_pyramid(image, scales=SCALES):
    """
    Image Pyramid là tập hợp các bản thu nhỏ của cùng 1 ảnh
    ở nhiều tỉ lệ khác nhau.

    TẠI SAO cần pyramid?
    ─────────────────────
    Sliding window chỉ tìm vật thể ở đúng 1 kích thước (64×64).
    Nhưng con chó/mèo trong ảnh thực tế có thể to hoặc nhỏ tùy
    khoảng cách chụp.

    Giải pháp: thay vì thay đổi kích thước window → thu nhỏ ẢNH,
    rồi trượt window 64×64 cố định trên mỗi phiên bản ảnh.
    Hiệu ứng giống như window "to ra" ở ảnh gốc.

    Scale 1.0 × → tìm vật thể nhỏ (gần với 64×64 trong ảnh gốc)
    Scale 0.5 × → window 64×64 tương đương 128×128 trong ảnh gốc
    Scale 0.25× → window 64×64 tương đương 256×256 trong ảnh gốc

    Tham số:
        scales: list tỉ lệ, 1.0 = giữ nguyên sau smart_resize
    Trả về:
        list of (scale_factor, ảnh_đã_scale)
    """
    pyramid = []
    base_h, base_w = image.shape[:2]

    for s in scales:
        new_h = max(1, int(round(base_h * s)))
        new_w = max(1, int(round(base_w * s)))
        layer = resize_bilinear(image, new_h, new_w)
        pyramid.append((s, layer))

    return pyramid


# ══════════════════════════════════════════════
#  KIỂM TRA
# ══════════════════════════════════════════════

def check_pyramid(base_image, pyramid):
    """
    Kiểm tra tất cả tiêu chí của Image Pyramid.
    Trả về True nếu tất cả pass.
    """
    base_h, base_w = base_image.shape[:2]
    all_pass = True

    print(f"\n  {'─'*52}")
    print(f"  {'Scale':<10} {'Kích thước':^20} {'Min side':^10} {'≥64px':^8} {'Tỉ lệ đúng':^12}")
    print(f"  {'─'*52}")

    for s, layer in pyramid:
        lh, lw = layer.shape[:2]
        min_side   = min(lh, lw)

        # Tiêu chí 1: scale nhỏ nhất vẫn đủ để chạy ít nhất 1 window
        t1 = min_side >= WINDOW_SIZE

        # Tiêu chí 2: kích thước thực tế sai lệch < 2px so với tính toán
        expected_h = int(round(base_h * s))
        expected_w = int(round(base_w * s))
        t2 = abs(lh - expected_h) <= 2 and abs(lw - expected_w) <= 2

        # Tiêu chí 3: ảnh không trắng / đen toàn bộ (không bị lỗi render)
        t3 = (layer.std() > 1.0)

        row_ok = t1 and t2 and t3
        if not row_ok:
            all_pass = False

        status = "✓" if row_ok else "✗"
        warn   = "" if t1 else " ← QUÁ NHỎ!"
        print(f"  [{status}] {s:.2f}×      {lw}×{lh:<15} {min_side:<10} "
              f"{'OK' if t1 else 'FAIL':<8} {'OK' if t2 else 'FAIL':<12}{warn}")

        if not t3:
            print(f"       ⚠️  Scale {s} → ảnh có vẻ trắng/đen hoàn toàn (std={layer.std():.2f})")

    print(f"  {'─'*52}")

    # Tiêu chí 4: số layer đúng bằng số scale
    t4 = len(pyramid) == len(SCALES)
    print(f"  [{'✓' if t4 else '✗'}] Số layer: {len(pyramid)} / {len(SCALES)}")

    print(f"\n  KẾT QUẢ: {'✅ PASS' if all_pass else '❌ FAIL'}")
    return all_pass


# ══════════════════════════════════════════════
#  VISUALIZE — Grid 2×2
# ══════════════════════════════════════════════

def draw_pyramid_grid(pyramid, base_size=(800, 600)):
    """
    Tạo ảnh grid 2×2 hiển thị 4 scale của pyramid.
    Mỗi ô: ảnh đã scale + nhãn kích thước + border màu.

    Layout:
        ┌─────────┬─────────┐
        │ 1.0×    │ 0.75×   │
        ├─────────┼─────────┤
        │ 0.5×    │ 0.25×   │
        └─────────┴─────────┘
    """
    CELL_W, CELL_H = 420, 340   # kích thước mỗi ô trong grid
    PAD    = 8
    BAR_H  = 36

    # Màu border cho từng scale
    BORDER_COLORS = [
        (200, 200, 200),   # 1.0× — trắng
        (0,   200, 255),   # 0.75×— vàng
        (0,   255, 100),   # 0.5× — xanh
        (80,  80,  255),   # 0.25×— đỏ
    ]

    def make_cell(scale, layer, color):
        lh, lw = layer.shape[:2]
        # Fit ảnh vào ô CELL_W × CELL_H giữ tỉ lệ
        max_w = CELL_W - 2 * PAD
        max_h = CELL_H - 2 * PAD - BAR_H
        fit_s = min(max_w / lw, max_h / lh)
        fw    = max(1, int(lw * fit_s))
        fh    = max(1, int(lh * fit_s))
        small = resize_bilinear(layer, fh, fw)

        # Nền đen
        cell = np.zeros((CELL_H, CELL_W, 3), dtype=np.uint8)

        # Dán ảnh vào giữa ô (theo chiều ngang), cách top = BAR_H + PAD
        y_off = BAR_H + PAD
        x_off = (CELL_W - fw) // 2
        cell[y_off:y_off+fh, x_off:x_off+fw] = small

        # Border màu
        cv2.rectangle(cell, (0,0), (CELL_W-1, CELL_H-1), color, 3)

        # Thanh nhãn
        cv2.rectangle(cell, (0, 0), (CELL_W, BAR_H), color, -1)
        cv2.putText(cell, f"Scale {scale:.2f}x  ({lw} x {lh}px)",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (20, 20, 20), 1, cv2.LINE_AA)

        # Đánh dấu nếu scale này đủ lớn để chạy sliding window
        can_slide = min(lh, lw) >= WINDOW_SIZE
        note = "OK cho sliding window" if can_slide else f"QUÁ NHO! min<{WINDOW_SIZE}"
        note_color = (0, 200, 0) if can_slide else (0, 0, 255)
        cv2.putText(cell, note,
                    (8, CELL_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    note_color, 1)

        return cell

    cells = [make_cell(s, layer, BORDER_COLORS[i])
             for i, (s, layer) in enumerate(pyramid)]

    # Ghép 2×2
    top = np.hstack([cells[0], cells[1]])
    bot = np.hstack([cells[2], cells[3]])
    grid = np.vstack([top, bot])

    # Tiêu đề toàn bộ grid
    title_bar = np.zeros((44, grid.shape[1], 3), dtype=np.uint8)
    cv2.putText(title_bar, "IMAGE PYRAMID — 4 SCALES (1.0x / 0.75x / 0.5x / 0.25x)",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 220, 80), 2)

    return np.vstack([title_bar, grid])


# ══════════════════════════════════════════════
#  BONUS: ĐẾM SLIDING WINDOW DỰ KIẾN
# ══════════════════════════════════════════════

def count_windows_per_scale(pyramid, window=WINDOW_SIZE, stride=16):
    """
    Tính số lượng sliding window sẽ được tạo ở mỗi scale.
    Công thức: ceil((W-win)/stride + 1) × ceil((H-win)/stride + 1)
    In bảng tổng hợp để bạn biết trước tổng khối lượng tính toán.
    """
    import math
    print(f"\n  {'─'*52}")
    print(f"  Dự báo số Sliding Window  (win={window}px, stride={stride}px)")
    print(f"  {'─'*52}")
    print(f"  {'Scale':<8} {'Kích thước':^16} {'Cols':^8} {'Rows':^8} {'Tổng':^10}")
    print(f"  {'─'*52}")

    total = 0
    for s, layer in pyramid:
        lh, lw = layer.shape[:2]
        if lh < window or lw < window:
            print(f"  {s:.2f}×   {lw}×{lh:<10}    — scale quá nhỏ, bỏ qua —")
            continue
        cols = math.ceil((lw - window) / stride) + 1
        rows = math.ceil((lh - window) / stride) + 1
        n    = cols * rows
        total += n
        print(f"  {s:.2f}×   {lw}×{lh:<10}    {cols:<8} {rows:<8} {n:<10}")

    print(f"  {'─'*52}")
    print(f"  {'TỔNG CỘNG':>36} {total}")
    print(f"\n  ⚠️  Đây là số lần chạy HOG+KNN trong 1 ảnh.")
    print(f"      Nếu con số này > 5000 → tăng stride lên 32px.")


# ══════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════

def main():
    if len(sys.argv) < 2:
        print("\nCách dùng:")
        print("  python test_step02_pyramid.py <ảnh>")
        print("\nVí dụ:")
        print("  python test_step02_pyramid.py test_images/2cats.png")
        sys.exit(0)

    img_path = sys.argv[1]
    original = cv2.imread(img_path)
    if original is None:
        print(f"[ERROR] Không đọc được: {img_path}")
        sys.exit(1)

    os.makedirs("debug_output", exist_ok=True)

    # Bước 1: Resize ảnh gốc về max 800px (dùng lại từ step01)
    base = smart_resize(original, max_size=800)
    bh, bw = base.shape[:2]

    print(f"\n{'═'*55}")
    print(f"  TEST BƯỚC 2 — IMAGE PYRAMID")
    print(f"{'═'*55}")
    print(f"  Ảnh gốc      : {original.shape[1]}×{original.shape[0]}")
    print(f"  Sau resize    : {bw}×{bh}  (đây là base để build pyramid)")
    print(f"  Scales        : {SCALES}")
    print(f"  Window size   : {WINDOW_SIZE}×{WINDOW_SIZE}px")

    # Build pyramid
    pyramid = build_pyramid(base, SCALES)

    # Kiểm tra tiêu chí
    print(f"\n  KIỂM TRA TIÊU CHÍ:")
    ok = check_pyramid(base, pyramid)

    # Dự báo số window
    count_windows_per_scale(pyramid)

    # Lưu ảnh grid
    grid_img = draw_pyramid_grid(pyramid)
    out_path = "debug_output/test_step02_pyramid.jpg"
    cv2.imwrite(out_path, grid_img)

    # Lưu từng layer riêng
    for s, layer in pyramid:
        name = f"debug_output/pyramid_scale_{str(s).replace('.','')}.jpg"
        cv2.imwrite(name, layer)

    print(f"\n{'═'*55}")
    print(f"  KẾT QUẢ CUỐI: {'✅ PASS' if ok else '❌ FAIL'}")
    print(f"  Grid 2×2    : debug_output/test_step02_pyramid.jpg")
    print(f"  Từng layer  : debug_output/pyramid_scale_*.jpg")
    print(f"{'═'*55}\n")


if __name__ == "__main__":
    main()