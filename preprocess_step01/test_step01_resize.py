"""
test_step01_resize.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Kiểm tra bước Resize:
  - Cạnh lớn nhất ≤ 800px
  - Aspect ratio giữ nguyên
  - Không bị méo / squash / stretch
  - Hoạt động đúng với ảnh ngang / dọc / vuông

Thuần numpy — không dùng cv2.resize()
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import numpy as np
import cv2
import sys
import os

MAX_SIZE = 800   # px — cạnh dài nhất sau resize


# ══════════════════════════════════════════════
#  THUẬT TOÁN RESIZE — Bilinear Interpolation
# ══════════════════════════════════════════════

def resize_bilinear(image, new_h, new_w):
    """
    Nội suy song tuyến (Bilinear Interpolation):

    Mỗi pixel đầu ra (r,c) ánh xạ về tọa độ THỰC trong ảnh gốc:
        row_src = (r + 0.5) * (old_h / new_h) - 0.5
        col_src = (c + 0.5) * (old_w / new_w) - 0.5

    Lấy 4 pixel lân cận rồi nội suy:

        Q11 ── Q12
         │  P  │       P = (1-dr)(1-dc)·Q11
        Q21 ── Q22           + dr(1-dc)·Q21
                             + (1-dr)dc·Q12
                             + dr·dc·Q22
    dr, dc = phần thập phân của tọa độ thực
    """
    old_h, old_w = image.shape[:2]
    is_color = (image.ndim == 3)

    # Tọa độ thực trong ảnh gốc tương ứng với từng pixel ảnh mới
    row_src = (np.arange(new_h) + 0.5) * (old_h / new_h) - 0.5
    col_src = (np.arange(new_w) + 0.5) * (old_w / new_w) - 0.5

    row_src = np.clip(row_src, 0, old_h - 1)
    col_src = np.clip(col_src, 0, old_w - 1)

    r0 = np.floor(row_src).astype(np.int32)
    c0 = np.floor(col_src).astype(np.int32)
    r1 = np.minimum(r0 + 1, old_h - 1)
    c1 = np.minimum(c0 + 1, old_w - 1)

    dr = (row_src - r0).reshape(-1, 1)    # (new_h, 1)
    dc = (col_src - c0).reshape(1, -1)    # (1, new_w)

    img = image.astype(np.float64)

    if is_color:
        dr = dr[:, :, np.newaxis]          # (new_h, 1, 1)
        dc = dc[:, :, np.newaxis]          # (1, new_w, 1)
        Q11 = img[r0[:, None], c0[None, :]]
        Q21 = img[r1[:, None], c0[None, :]]
        Q12 = img[r0[:, None], c1[None, :]]
        Q22 = img[r1[:, None], c1[None, :]]
    else:
        Q11 = img[r0[:, None], c0[None, :]]
        Q21 = img[r1[:, None], c0[None, :]]
        Q12 = img[r0[:, None], c1[None, :]]
        Q22 = img[r1[:, None], c1[None, :]]

    result = (1-dr)*(1-dc)*Q11 + dr*(1-dc)*Q21 + \
             (1-dr)*dc*Q12    + dr*dc*Q22

    return np.clip(result, 0, 255).astype(np.uint8)


def smart_resize(image, max_size=MAX_SIZE):
    """
    Thu nhỏ ảnh sao cho cạnh DÀI NHẤT ≤ max_size.
    Cạnh còn lại scale theo tỉ lệ → không méo.
    Nếu ảnh đã nhỏ hơn max_size → giữ nguyên.
    """
    h, w = image.shape[:2]
    long_side = max(h, w)

    if long_side <= max_size:
        return image, 1.0   # (ảnh, scale_factor)

    scale = max_size / long_side
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    resized = resize_bilinear(image, new_h, new_w)
    return resized, scale


# ══════════════════════════════════════════════
#  KIỂM TRA (ASSERTIONS)
# ══════════════════════════════════════════════

def check_resize(original, resized, scale, label=""):
    """
    Kiểm tra tất cả tiêu chí pass/fail của bước resize.
    In kết quả chi tiết và trả về True nếu tất cả pass.
    """
    oh, ow = original.shape[:2]
    rh, rw = resized.shape[:2]
    long_side = max(rh, rw)

    # Aspect ratio gốc và sau resize
    ratio_orig   = ow / oh
    ratio_resized = rw / rh
    ratio_diff   = abs(ratio_orig - ratio_resized)

    # Scale thực tế đo được (dựa vào chiều dài)
    actual_scale_w = rw / ow
    actual_scale_h = rh / oh
    scale_diff = abs(actual_scale_w - actual_scale_h)

    print(f"\n  {'─'*45}")
    print(f"  Ảnh: {label}")
    print(f"  {'─'*45}")
    print(f"  Kích thước gốc  : {ow} × {oh}  (ratio = {ratio_orig:.4f})")
    print(f"  Kích thước mới  : {rw} × {rh}  (ratio = {ratio_resized:.4f})")
    print(f"  Scale factor    : {scale:.4f}  (W={actual_scale_w:.4f}, H={actual_scale_h:.4f})")

    all_pass = True

    # Tiêu chí 1: cạnh dài nhất ≤ MAX_SIZE
    t1 = long_side <= MAX_SIZE
    print(f"\n  [{'✓' if t1 else '✗'}] Cạnh dài nhất ≤ {MAX_SIZE}px : {long_side}px")
    if not t1:
        all_pass = False

    # Tiêu chí 2: Aspect ratio sai lệch < 1%
    t2 = ratio_diff < 0.01
    print(f"  [{'✓' if t2 else '✗'}] Aspect ratio giữ nguyên : "
          f"sai lệch = {ratio_diff:.6f}  ({'OK' if t2 else 'BỊ MÉO!'})")
    if not t2:
        all_pass = False

    # Tiêu chí 3: Scale W và H đồng đều (không stretch 1 chiều)
    t3 = scale_diff < 0.005
    print(f"  [{'✓' if t3 else '✗'}] Scale đồng đều 2 chiều : "
          f"chênh lệch = {scale_diff:.6f}  ({'OK' if t3 else 'KHÔNG ĐỀU!'})")
    if not t3:
        all_pass = False

    # Tiêu chí 4: Nếu ảnh gốc đã nhỏ thì không resize (giữ nguyên)
    if max(oh, ow) <= MAX_SIZE:
        t4 = (rh == oh and rw == ow)
        print(f"  [{'✓' if t4 else '✗'}] Ảnh nhỏ → giữ nguyên kích thước : "
              f"{'OK' if t4 else 'ĐÃ BỊ THAY ĐỔI!'}")
        if not t4:
            all_pass = False

    print(f"\n  KẾT QUẢ: {'✅ PASS' if all_pass else '❌ FAIL'}")
    return all_pass


# ══════════════════════════════════════════════
#  TẠO ẢNH TỔNG HỢP ĐỂ XEM BẰNG MẮT
# ══════════════════════════════════════════════

def make_comparison_image(original, resized, label):
    """
    Ghép ảnh gốc và ảnh sau resize side-by-side,
    thêm nhãn thông tin để so sánh bằng mắt.
    """
    oh, ow = original.shape[:2]
    rh, rw = resized.shape[:2]

    # Chuẩn hóa về cùng chiều cao để ghép ngang
    TARGET_H = 300
    def fit_height(img, th):
        h, w = img.shape[:2]
        new_w = int(w * th / h)
        return resize_bilinear(img, th, new_w)

    orig_show   = fit_height(original, TARGET_H)
    resize_show = fit_height(resized,  TARGET_H)

    # Thêm border xanh lá cho ảnh sau resize
    border = 3
    resize_show = cv2.copyMakeBorder(
        resize_show, border, border, border, border,
        cv2.BORDER_CONSTANT, value=(0, 200, 0)
    )
    # Pad về cùng chiều cao sau border
    pad_h = TARGET_H - resize_show.shape[0] + 2 * border
    if pad_h > 0:
        resize_show = np.pad(
            resize_show,
            ((0, pad_h), (0, 0), (0, 0)),
            mode='constant', constant_values=0
        )
    resize_show = resize_show[:TARGET_H]

    sep = np.ones((TARGET_H, 12, 3), dtype=np.uint8) * 80

    combined = np.hstack([orig_show, sep, resize_show])

    # Thêm thanh nhãn phía trên
    bar_h = 42
    bar = np.zeros((bar_h, combined.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, f"BEFORE: {ow}x{oh}",
                (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
    cv2.putText(bar, f"AFTER:  {rw}x{rh}  [border=green]",
                (orig_show.shape[1] + 20, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 0), 1)
    cv2.putText(bar, label,
                (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)

    return np.vstack([bar, combined])


# ══════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════

def main():
    if len(sys.argv) < 2:
        print("\nCách dùng:")
        print("  python test_step01_resize.py <ảnh>")
        print("\nVí dụ:")
        print("  python test_step01_resize.py test_images/2cats.png")
        sys.exit(0)

    img_path = sys.argv[1]
    image = cv2.imread(img_path)
    if image is None:
        print(f"[ERROR] Không đọc được ảnh: {img_path}")
        sys.exit(1)

    os.makedirs("debug_output", exist_ok=True)
    h, w = image.shape[:2]

    # ── Tạo 3 loại ảnh test từ ảnh gốc ──────────────────────────
    # Bạn có thể thay bằng ảnh thật nếu có đủ 3 loại
    long_side = max(h, w)
    scale_up  = 1920 / long_side   # scale lên để giả lập ảnh lớn

    # Ngang (landscape): 1920×1080
    img_landscape = resize_bilinear(image,
                                    int(h * scale_up * 0.5625),
                                    int(w * scale_up))

    # Dọc (portrait): 1080×1920
    img_portrait  = resize_bilinear(image,
                                    int(h * scale_up),
                                    int(w * scale_up * 0.5625))

    # Vuông (square): 1200×1200
    sq_side = 1200
    img_square = resize_bilinear(image, sq_side, sq_side)

    test_cases = [
        (img_landscape, "Ảnh NGANG (landscape)"),
        (img_portrait,  "Ảnh DỌC  (portrait) "),
        (img_square,    "Ảnh VUÔNG (square)  "),
    ]

    print(f"\n{'═'*50}")
    print(f"  TEST BƯỚC 1 — RESIZE  (max = {MAX_SIZE}px)")
    print(f"{'═'*50}")

    panels = []
    results = []

    for orig, label in test_cases:
        resized, scale = smart_resize(orig, MAX_SIZE)
        ok = check_resize(orig, resized, scale, label)
        results.append((label, ok))

        panel = make_comparison_image(orig, resized, label)
        panels.append(panel)

    # ── Ghép tất cả panel thành 1 ảnh dọc ──────────────────────
    max_w = max(p.shape[1] for p in panels)
    padded_panels = []
    for p in panels:
        pad = max_w - p.shape[1]
        if pad > 0:
            p = np.pad(p, ((0,0),(0,pad),(0,0)),
                       mode='constant', constant_values=30)
        padded_panels.append(p)

    sep_row = np.ones((6, max_w, 3), dtype=np.uint8) * 60
    final   = np.vstack([
        item
        for p in padded_panels
        for item in [p, sep_row]
    ])

    out_path = "debug_output/test_step01_resize.jpg"
    cv2.imwrite(out_path, final)

    # ── Tổng kết ────────────────────────────────────────────────
    print(f"\n{'═'*50}")
    print("  TỔNG KẾT BƯỚC 1")
    print(f"{'═'*50}")
    all_ok = True
    for label, ok in results:
        status = "✅ PASS" if ok else "❌ FAIL"
        print(f"  {status}  {label}")
        if not ok:
            all_ok = False

    print(f"\n  {'✅ TẤT CẢ PASS' if all_ok else '❌ CÓ CASE FAIL — kiểm tra lại hàm resize_bilinear()'}")
    print(f"  Ảnh so sánh : {out_path}")
    print(f"{'═'*50}\n")


if __name__ == "__main__":
    main()