"""
collect_other.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Công cụ thu thập ảnh nền cho thư mục train/other/

Cách dùng:
  python collect_other.py test_images/2cats.png

Cách thao tác:
  - Cửa sổ hiển thị từng window 64×64 (phóng to 320×320)
  - Nhấn  S  → Lưu window này vào train/other/
  - Nhấn  N  → Bỏ qua, sang window tiếp theo
  - Nhấn  Q  → Thoát
  - Nhấn  A  → Lưu tự động 30 window tiếp theo (chế độ auto)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import numpy as np
import cv2
import sys
import os

OTHER_DIR   = os.path.join("train", "other")
WIN_SIZE    = 64
STRIDE      = 32          # stride rộng hơn để không có quá nhiều window
DISPLAY_SIZE = 320        # phóng to để nhìn rõ
MAX_AUTO    = 30          # số window tự động lưu khi nhấn A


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


def smart_resize(image, max_size=800):
    h, w = image.shape[:2]
    long_side = max(h, w)
    if long_side <= max_size:
        return image
    scale = max_size / long_side
    return resize_bilinear(image,
                           int(round(h * scale)),
                           int(round(w * scale)))


# ══════════════════════════════════════════════
#  SLIDING WINDOW
# ══════════════════════════════════════════════

def sliding_window(image, win_size=WIN_SIZE, stride=STRIDE):
    h, w = image.shape[:2]
    y_positions = list(range(0, h - win_size + 1, stride))
    x_positions = list(range(0, w - win_size + 1, stride))
    if y_positions and y_positions[-1] != h - win_size:
        y_positions.append(h - win_size)
    if x_positions and x_positions[-1] != w - win_size:
        x_positions.append(w - win_size)
    for y in y_positions:
        for x in x_positions:
            yield x, y, image[y:y+win_size, x:x+win_size]


# ══════════════════════════════════════════════
#  VẼ PREVIEW — ảnh tổng thể với ô đang xét
# ══════════════════════════════════════════════

def make_overview(image, x, y, win_size=WIN_SIZE):
    """
    Vẽ ảnh tổng thể (max 500px) với hình chữ nhật đỏ
    đánh dấu vị trí window đang xét.
    """
    MAX_OVERVIEW = 500
    h0, w0 = image.shape[:2]
    scale = min(MAX_OVERVIEW / w0, MAX_OVERVIEW / h0, 1.0)
    ow = max(1, int(w0 * scale))
    oh = max(1, int(h0 * scale))

    overview = resize_bilinear(image, oh, ow)

    # Vẽ tất cả window đã lưu (màu xanh nhạt)
    # và window hiện tại (màu đỏ đậm)
    rx1 = int(x * scale)
    ry1 = int(y * scale)
    rx2 = int((x + win_size) * scale)
    ry2 = int((y + win_size) * scale)
    cv2.rectangle(overview, (rx1, ry1), (rx2, ry2), (0, 0, 255), 2)

    return overview


def make_display(patch, overview, idx, total, saved_count, x, y):
    """
    Tạo ảnh hiển thị gồm:
      - Trái: patch phóng to 320×320
      - Phải: ảnh overview với vị trí hiện tại
      - Dưới: hướng dẫn phím
    """
    # Patch phóng to
    patch_big = resize_bilinear(patch, DISPLAY_SIZE, DISPLAY_SIZE)

    # Thêm border xám
    patch_big = cv2.copyMakeBorder(
        patch_big, 3, 3, 3, 3,
        cv2.BORDER_CONSTANT, value=(100, 100, 100))

    # Overview fit vào DISPLAY_SIZE × DISPLAY_SIZE
    oh, ow = overview.shape[:2]
    fit_s = min(DISPLAY_SIZE / ow, DISPLAY_SIZE / oh)
    fit_w = max(1, int(ow * fit_s))
    fit_h = max(1, int(oh * fit_s))
    overview_fit = resize_bilinear(overview, fit_h, fit_w)

    # Pad overview về DISPLAY_SIZE × DISPLAY_SIZE
    pad_r = DISPLAY_SIZE - fit_h
    pad_c = DISPLAY_SIZE - fit_w
    overview_fit = np.pad(
        overview_fit,
        ((0, pad_r + 6), (0, pad_c + 6), (0, 0)),
        mode='constant', constant_values=30)
    overview_fit = overview_fit[:DISPLAY_SIZE+6, :DISPLAY_SIZE+6]

    # Ghép ngang
    combined = np.hstack([patch_big, overview_fit])

    # Thanh thông tin
    bar_h = 80
    bar = np.zeros((bar_h, combined.shape[1], 3), dtype=np.uint8)

    cv2.putText(bar,
                f"Window {idx+1}/{total}  |  Saved: {saved_count}  |  pos=({x},{y})",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 80), 1)
    cv2.putText(bar,
                "S=Luu vao other   N=Bo qua   A=Tu dong luu 30   Q=Thoat",
                (8, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 220, 100), 1)
    cv2.putText(bar,
                "CHI LUU window KHONG co cho/meo!",
                (8, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 130, 255), 1)

    return np.vstack([combined, bar])


# ══════════════════════════════════════════════
#  LƯU WINDOW
# ══════════════════════════════════════════════

def save_window(patch, saved_count, img_name):
    """Lưu patch 64×64 vào train/other/ với tên không trùng."""
    os.makedirs(OTHER_DIR, exist_ok=True)
    base = os.path.splitext(img_name)[0]
    fname = f"other_{base}_{saved_count:04d}.jpg"
    fpath = os.path.join(OTHER_DIR, fname)
    cv2.imwrite(fpath, patch)
    return fpath


# ══════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════

def main():
    if len(sys.argv) < 2:
        print("\nCách dùng:")
        print("  python collect_other.py <ảnh>")
        print("\nVí dụ:")
        print("  python collect_other.py test_images/2cats.png")
        print("  python collect_other.py test_images/1dog2cats.png")
        sys.exit(0)

    img_path  = sys.argv[1]
    img_name  = os.path.basename(img_path)
    image_bgr = cv2.imread(img_path)

    if image_bgr is None:
        print(f"[ERROR] Không đọc được: {img_path}")
        sys.exit(1)

    base = smart_resize(image_bgr, max_size=800)
    bh, bw = base.shape[:2]

    # Tạo danh sách tất cả window
    windows = list(sliding_window(base, WIN_SIZE, STRIDE))
    total   = len(windows)

    print(f"\n{'═'*50}")
    print(f"  Thu thập ảnh nền → train/other/")
    print(f"  Ảnh  : {img_name}  ({bw}×{bh})")
    print(f"  Window: {total} cái  (stride={STRIDE}px)")
    print(f"{'═'*50}")
    print(f"  Phím: S=Lưu  N=Bỏ qua  A=Tự động lưu 30  Q=Thoát\n")

    os.makedirs(OTHER_DIR, exist_ok=True)

    # Đếm ảnh đã có trong other/ để đặt tên không trùng
    existing = len([f for f in os.listdir(OTHER_DIR)
                    if f.lower().endswith(('.jpg','.png','.jpeg'))])
    saved_count = existing

    idx       = 0
    auto_mode = False
    auto_left = 0

    while idx < total:
        x, y, patch = windows[idx]
        overview    = make_overview(base, x, y, WIN_SIZE)

        if auto_mode and auto_left > 0:
            # Chế độ tự động: lưu luôn không hỏi
            fpath = save_window(patch, saved_count, img_name)
            saved_count += 1
            auto_left   -= 1
            print(f"  [Auto] Lưu {fpath}  ({auto_left} còn lại)")
            idx += 1
            if auto_left == 0:
                auto_mode = False
                print(f"  [Auto] Xong! Đã lưu tự động.")
            continue

        # Hiển thị cửa sổ tương tác
        display = make_display(patch, overview, idx, total,
                               saved_count, x, y)
        cv2.imshow("Collect Other — S=Luu | N=Qua | A=Auto30 | Q=Thoat",
                   display)

        key = cv2.waitKey(0) & 0xFF

        if key in [ord('s'), ord('S')]:
            fpath = save_window(patch, saved_count, img_name)
            saved_count += 1
            print(f"  ✓ Lưu [{saved_count}]: {fpath}")
            idx += 1

        elif key in [ord('n'), ord('N')]:
            idx += 1   # bỏ qua

        elif key in [ord('a'), ord('A')]:
            auto_mode = True
            auto_left = MAX_AUTO
            print(f"\n  [Auto] Tự động lưu {MAX_AUTO} window tiếp theo...")
            # Không tăng idx ở đây — vòng lặp sẽ xử lý

        elif key in [ord('q'), ord('Q'), 27]:  # Q hoặc ESC
            print(f"\n  Đã thoát sớm tại window {idx+1}/{total}")
            break

    cv2.destroyAllWindows()

    # ── Tổng kết ──────────────────────────────────────────
    new_saved = saved_count - existing
    print(f"\n{'═'*50}")
    print(f"  XONG!")
    print(f"  Ảnh mới lưu   : {new_saved}")
    print(f"  Tổng trong other/ : {saved_count}")
    print(f"  Thư mục        : {os.path.abspath(OTHER_DIR)}")

    if saved_count < 30:
        needed = 30 - saved_count
        print(f"\n  ⚠️  Nên có tối thiểu 30 ảnh other.")
        print(f"     Cần thêm ~{needed} ảnh nữa.")
        print(f"     Chạy lại với ảnh khác:")
        print(f"     python collect_other.py test_images/1dog2cats.png")
    else:
        print(f"\n  ✅ Đủ ảnh other để train KNN!")
        print(f"     Chạy tiếp: python test_step05_knn.py")
    print(f"{'═'*50}\n")


if __name__ == "__main__":
    main()