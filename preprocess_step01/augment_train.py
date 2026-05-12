"""
augment_train.py  —  Bước B: Data Augmentation
───────────────────────────────────────────────
Tăng số lượng và độ đa dạng ảnh train mà KHÔNG cần thêm ảnh mới.
Mỗi ảnh gốc → tạo thêm N_AUG phiên bản biến đổi.

Chạy: python augment_train.py
      python augment_train.py --dry-run    (xem sẽ tạo bao nhiêu ảnh, không ghi)
      python augment_train.py --preview    (lưu ảnh demo các augmentation)

Sau khi chạy xong → chạy lại test_step05_knn.py để đo accuracy mới.

LÝ DO AUGMENTATION GIÚP:
  dog bị nhầm thành cat chủ yếu do:
  - Ảnh train chỉ có 1 góc chụp → KNN không nhận ra góc khác
  - Ánh sáng train quá đồng đều → thất bại khi ảnh test tối/sáng hơn
  Augmentation giả lập những biến thể này từ ảnh có sẵn.

Các phép biến đổi tự cài (thuần numpy):
  1. Horizontal Flip      — lật ngang (bất biến với chó/mèo)
  2. Brightness           — thay đổi độ sáng
  3. Contrast             — thay đổi độ tương phản
  4. Rotation ±15°        — xoay nhỏ (bilinear)
  5. Gaussian Noise       — thêm nhiễu nhẹ
  6. Horizontal Crop Shift— crop lệch ngang một chút
"""

import numpy as np
import os
import sys
import argparse
from PIL import Image


# ─── Cấu hình ────────────────────────────────────────────────────────────────
TRAIN_DIR = "train"
CLASSES   = ["dog", "cat"]
N_AUG     = 4        # số ảnh tạo thêm / ảnh gốc  (gốc × N_AUG = tổng mới)
SEED      = 42
AUG_SUFFIX = "_aug"  # tên file ảnh aug: original_aug001.jpg


# ─── IO (dùng Pillow giống image_io.py) ──────────────────────────────────────
def load_image(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)

def save_image(arr: np.ndarray, path: str):
    Image.fromarray(arr.astype(np.uint8)).save(path)


# ═════════════════════════════════════════════════════════════════════════════
#  CÁC PHÉP AUGMENTATION — THUẦN NUMPY
# ═════════════════════════════════════════════════════════════════════════════

def flip_horizontal(img: np.ndarray) -> np.ndarray:
    """
    Lật ảnh theo chiều ngang.

    Nguyên lý: đảo ngược thứ tự cột.
      img[:, ::-1, :]  →  cột 0 ↔ cột W-1, cột 1 ↔ cột W-2, ...

    Tại sao dùng: chó/mèo nhìn trái hay nhìn phải là như nhau.
    Nên dùng cho: cat, dog.  Không cần thiết cho other.
    """
    return img[:, ::-1, :].copy()


def adjust_brightness(img: np.ndarray, delta: float) -> np.ndarray:
    """
    Thay đổi độ sáng: cộng thêm delta vào mỗi pixel.

    delta > 0 → sáng hơn    delta < 0 → tối hơn
    Phạm vi thực tế: delta ∈ [-60, +60] (trên thang 0-255)

    Tại sao dùng: ảnh chụp ngoài trời buổi sáng (sáng) vs buổi chiều (tối)
    sẽ có cùng gradient shape → HOG vẫn nhận ra,
    nhưng KNN cần thấy cả hai trong train.
    """
    out = img.astype(np.int16) + int(delta)
    return np.clip(out, 0, 255).astype(np.uint8)


def adjust_contrast(img: np.ndarray, factor: float) -> np.ndarray:
    """
    Thay đổi độ tương phản: scale xung quanh giá trị mean.

    Công thức: out = mean + factor × (pixel − mean)
      factor > 1 → tăng contrast (rõ hơn)
      factor < 1 → giảm contrast (nhạt hơn)
      factor = 1 → không đổi

    Phạm vi thực tế: factor ∈ [0.6, 1.6]

    Khác với brightness: contrast thay đổi khoảng cách giữa
    pixel sáng và pixel tối, không dịch chuyển toàn bộ.
    """
    mean = img.mean()
    out  = mean + factor * (img.astype(np.float64) - mean)
    return np.clip(out, 0, 255).astype(np.uint8)


def add_gaussian_noise(img: np.ndarray, sigma: float,
                       rng: np.random.Generator) -> np.ndarray:
    """
    Thêm nhiễu Gaussian vào ảnh.

    Nhiễu Gaussian: mỗi pixel cộng thêm giá trị ngẫu nhiên
    lấy từ phân phối chuẩn N(0, sigma²).

    sigma nhỏ (5-15) → nhiễu nhẹ, gần với ảnh thực tế (sensor noise).
    sigma lớn (>30) → làm mờ thông tin, không nên dùng.

    Tại sao dùng: giúp KNN không overfit vào pixel values chính xác,
    tăng khả năng nhận diện ảnh có chất lượng thấp.
    """
    noise = rng.normal(0, sigma, img.shape)
    out   = img.astype(np.float64) + noise
    return np.clip(out, 0, 255).astype(np.uint8)


def rotate(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """
    Xoay ảnh một góc angle_deg (độ) theo chiều kim đồng hồ.
    Dùng Bilinear Interpolation để fill pixel mới.
    Pixel nằm ngoài biên sau xoay → fill bằng màu xám 128.

    Nguyên lý backward mapping:
      Với mỗi pixel (r, c) trong ảnh đầu ra,
      tính vị trí tương ứng trong ảnh gốc bằng phép xoay ngược:

        [x_src]   [ cos θ   sin θ ] [x - cx]   [cx]
        [y_src] = [-sin θ   cos θ ] [y - cy] + [cy]

      Sau đó nội suy Bilinear tại (x_src, y_src).

    Tại sao backward thay vì forward?
      Forward: pixel gốc → pixel đích, có thể bỏ sót pixel.
      Backward: pixel đích ← pixel gốc, đảm bảo mọi pixel đích có giá trị.

    Góc xoay hợp lý: ±10° đến ±15° (không quá lớn, ảnh vẫn nhận ra).
    """
    h, w    = img.shape[:2]
    cx, cy  = w / 2.0, h / 2.0
    theta   = np.radians(-angle_deg)  # âm vì xoay theo chiều dương toán học
    cos_t   = np.cos(theta)
    sin_t   = np.sin(theta)

    # Lưới tọa độ đầu ra
    cols_dst = np.arange(w, dtype=np.float64) - cx
    rows_dst = np.arange(h, dtype=np.float64) - cy

    # Backward mapping: tính tọa độ nguồn cho từng pixel đích
    col_grid, row_grid = np.meshgrid(cols_dst, rows_dst)
    src_col = cos_t * col_grid - sin_t * row_grid + cx   # (H, W)
    src_row = sin_t * col_grid + cos_t * row_grid + cy   # (H, W)

    # Phần nguyên và phần lẻ
    c0 = np.floor(src_col).astype(np.int32)
    r0 = np.floor(src_row).astype(np.int32)
    c1 = c0 + 1
    r1 = r0 + 1
    dc = src_col - c0   # (H, W)
    dr = src_row - r0   # (H, W)

    # Mask: pixel nguồn nằm trong ảnh gốc
    valid = ((c0 >= 0) & (c1 < w) & (r0 >= 0) & (r1 < h))

    # Clamp để tránh IndexError (những chỗ invalid sẽ bị gán màu xám sau)
    c0c = np.clip(c0, 0, w - 1)
    c1c = np.clip(c1, 0, w - 1)
    r0c = np.clip(r0, 0, h - 1)
    r1c = np.clip(r1, 0, h - 1)

    # Bilinear weights: cần thêm chiều kênh để broadcast với (H, W, 3)
    dc3 = dc[:, :, np.newaxis]
    dr3 = dr[:, :, np.newaxis]

    Q00 = img[r0c, c0c].astype(np.float64)
    Q01 = img[r0c, c1c].astype(np.float64)
    Q10 = img[r1c, c0c].astype(np.float64)
    Q11 = img[r1c, c1c].astype(np.float64)

    interp = (
        (1 - dr3) * (1 - dc3) * Q00 +
        (1 - dr3) *      dc3  * Q01 +
             dr3  * (1 - dc3) * Q10 +
             dr3  *      dc3  * Q11
    )

    # Fill màu xám 128 cho pixel ngoài biên
    out = np.full_like(img, 128, dtype=np.float64)
    out[valid] = interp[valid]
    return np.clip(out, 0, 255).astype(np.uint8)


def crop_shift(img: np.ndarray, shift_ratio: float) -> np.ndarray:
    """
    Crop lệch theo chiều ngang rồi resize về kích thước gốc.

    shift_ratio > 0 → crop lệch sang phải (mất phần trái)
    shift_ratio < 0 → crop lệch sang trái  (mất phần phải)

    Phạm vi: shift_ratio ∈ [-0.15, +0.15] (crop tối đa 15% chiều rộng)

    Mục đích: đối tượng không phải lúc nào cũng ở giữa window.
    Augmentation này giả lập trường hợp sliding window crop lệch đối tượng.
    """
    h, w = img.shape[:2]
    shift_px = int(abs(shift_ratio) * w)
    shift_px = max(1, min(shift_px, w // 4))  # clamp

    if shift_ratio > 0:
        # Crop lệch phải: lấy từ cột shift_px đến cuối
        cropped = img[:, shift_px:, :]
    else:
        # Crop lệch trái: lấy từ đầu đến cột (w - shift_px)
        cropped = img[:, :w - shift_px, :]

    # Resize về kích thước gốc bằng bilinear
    return _resize_bilinear_simple(cropped, h, w)


def _resize_bilinear_simple(img: np.ndarray, new_h: int,
                             new_w: int) -> np.ndarray:
    """Bilinear resize nội bộ (tái sử dụng logic từ resize.py)."""
    src_h, src_w = img.shape[:2]
    row_src = np.clip(
        (np.arange(new_h) + 0.5) * (src_h / new_h) - 0.5, 0, src_h - 1)
    col_src = np.clip(
        (np.arange(new_w) + 0.5) * (src_w / new_w) - 0.5, 0, src_w - 1)
    r0 = np.floor(row_src).astype(np.int32)
    c0 = np.floor(col_src).astype(np.int32)
    r1 = np.minimum(r0 + 1, src_h - 1)
    c1 = np.minimum(c0 + 1, src_w - 1)
    dr = (row_src - r0)[:, np.newaxis, np.newaxis]
    dc = (col_src - c0)[np.newaxis, :, np.newaxis]
    Q00 = img[r0[:, None], c0[None, :], :].astype(np.float64)
    Q01 = img[r0[:, None], c1[None, :], :].astype(np.float64)
    Q10 = img[r1[:, None], c0[None, :], :].astype(np.float64)
    Q11 = img[r1[:, None], c1[None, :], :].astype(np.float64)
    out = (1-dr)*(1-dc)*Q00 + (1-dr)*dc*Q01 + dr*(1-dc)*Q10 + dr*dc*Q11
    return np.clip(out, 0, 255).astype(np.uint8)


# ═════════════════════════════════════════════════════════════════════════════
#  PIPELINE AUGMENTATION: tạo N_AUG biến thể từ 1 ảnh
# ═════════════════════════════════════════════════════════════════════════════

# Cấu hình phạm vi ngẫu nhiên cho từng phép
AUG_CONFIG = {
    "brightness_delta_range": (-60, +60),
    "contrast_factor_range":  (0.6, 1.6),
    "noise_sigma_range":      (5, 20),
    "rotation_deg_range":     (-15, +15),
    "shift_ratio_range":      (-0.12, +0.12),
}

def augment_one(img: np.ndarray, rng: np.random.Generator) -> list:
    """
    Từ 1 ảnh gốc, tạo N_AUG phiên bản augmented.
    Mỗi phiên bản áp dụng tổ hợp ngẫu nhiên của các phép biến đổi.

    Chiến lược: luôn áp dụng ít nhất 2 phép, tối đa 4 phép.
    Thứ tự cố định: Flip → Brightness → Contrast → Noise → Rotate → Crop
    (thứ tự ảnh hưởng đến kết quả — rotation trước noise cho ảnh mượt hơn)
    """
    results = []

    for _ in range(N_AUG):
        out = img.copy()

        # ── Flip (50% xác suất) ──────────────────────────────────────
        if rng.random() < 0.5:
            out = flip_horizontal(out)

        # ── Brightness (70% xác suất) ────────────────────────────────
        if rng.random() < 0.7:
            lo, hi = AUG_CONFIG["brightness_delta_range"]
            delta  = rng.uniform(lo, hi)
            out    = adjust_brightness(out, delta)

        # ── Contrast (60% xác suất) ──────────────────────────────────
        if rng.random() < 0.6:
            lo, hi = AUG_CONFIG["contrast_factor_range"]
            factor = rng.uniform(lo, hi)
            out    = adjust_contrast(out, factor)

        # ── Noise (40% xác suất) ─────────────────────────────────────
        if rng.random() < 0.4:
            lo, hi = AUG_CONFIG["noise_sigma_range"]
            sigma  = rng.uniform(lo, hi)
            out    = add_gaussian_noise(out, sigma, rng)

        # ── Rotation (50% xác suất) ──────────────────────────────────
        if rng.random() < 0.5:
            lo, hi = AUG_CONFIG["rotation_deg_range"]
            angle  = rng.uniform(lo, hi)
            out    = rotate(out, angle)

        # ── Crop shift (40% xác suất) ────────────────────────────────
        if rng.random() < 0.4:
            lo, hi = AUG_CONFIG["shift_ratio_range"]
            shift  = rng.uniform(lo, hi)
            out    = crop_shift(out, shift)

        results.append(out)

    return results


# ═════════════════════════════════════════════════════════════════════════════
#  CHẠY AUGMENTATION CHO TOÀN BỘ TRAIN SET
# ═════════════════════════════════════════════════════════════════════════════

def run_augmentation(dry_run: bool = False):
    rng = np.random.default_rng(SEED)

    print(f"\n{'═'*54}")
    print(f"  DATA AUGMENTATION  (N_AUG={N_AUG} per image)")
    print(f"{'═'*54}")

    total_new = 0

    for cls in CLASSES:
        cls_dir = os.path.join(TRAIN_DIR, cls)
        if not os.path.exists(cls_dir):
            print(f"\n  ⚠️  Bỏ qua {cls}: thư mục không tồn tại")
            continue

        # Chỉ lấy ảnh GỐC (không augment lại ảnh đã aug)
        orig_files = sorted([
            f for f in os.listdir(cls_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
            and AUG_SUFFIX not in f
        ])

        print(f"\n  [{cls}] {len(orig_files)} ảnh gốc → "
              f"+{len(orig_files) * N_AUG} ảnh mới")

        for fname in orig_files:
            fpath = os.path.join(cls_dir, fname)
            try:
                img = load_image(fpath)
            except Exception as e:
                print(f"    ⚠️  Bỏ qua {fname}: {e}")
                continue

            aug_imgs = augment_one(img, rng)

            base, ext = os.path.splitext(fname)
            for i, aug_img in enumerate(aug_imgs):
                out_name = f"{base}{AUG_SUFFIX}{i+1:03d}{ext}"
                out_path = os.path.join(cls_dir, out_name)

                if not dry_run:
                    save_image(aug_img, out_path)

                total_new += 1

        total_in_class = len(orig_files) * (1 + N_AUG)
        print(f"         Tổng {cls} sau aug: {total_in_class} ảnh")

    print(f"\n  {'─'*40}")
    print(f"  Tổng ảnh mới tạo: {total_new}")
    if dry_run:
        print(f"  (Dry-run — không ghi file. Bỏ --dry-run để thực sự tạo)")
    else:
        print(f"  ✅ Xong! Chạy lại test_step05_knn.py để đo accuracy mới.")
    print(f"{'═'*54}\n")


# ═════════════════════════════════════════════════════════════════════════════
#  PREVIEW: lưu ảnh minh hoạ các phép augmentation
# ═════════════════════════════════════════════════════════════════════════════

def save_preview():
    """
    Tìm 1 ảnh đầu tiên trong train/dog, áp dụng từng phép riêng lẻ,
    lưu ra debug_output/augmentation_preview.jpg để kiểm tra bằng mắt.
    """
    import matplotlib.pyplot as plt

    # Tìm 1 ảnh mẫu
    sample_path = None
    for cls in CLASSES:
        cls_dir = os.path.join(TRAIN_DIR, cls)
        if not os.path.exists(cls_dir):
            continue
        for f in sorted(os.listdir(cls_dir)):
            if f.lower().endswith(('.jpg', '.jpeg', '.png')) \
               and AUG_SUFFIX not in f:
                sample_path = os.path.join(cls_dir, f)
                break
        if sample_path:
            break

    if sample_path is None:
        print("  ⚠️  Không tìm thấy ảnh mẫu để preview")
        return

    img = load_image(sample_path)
    rng = np.random.default_rng(0)

    previews = [
        ("Gốc",              img),
        ("Flip ngang",       flip_horizontal(img)),
        ("Sáng hơn +60",     adjust_brightness(img, 60)),
        ("Tối hơn -60",      adjust_brightness(img, -60)),
        ("Contrast ×1.5",    adjust_contrast(img, 1.5)),
        ("Contrast ×0.6",    adjust_contrast(img, 0.6)),
        ("Noise σ=15",       add_gaussian_noise(img, 15, rng)),
        ("Rotate +15°",      rotate(img, 15)),
        ("Rotate -15°",      rotate(img, -15)),
        ("Crop shift +12%",  crop_shift(img, 0.12)),
        ("Combo aug 1",      augment_one(img, rng)[0]),
        ("Combo aug 2",      augment_one(img, rng)[1]),
    ]

    n     = len(previews)
    cols  = 4
    rows  = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.5))
    axes  = axes.flatten()

    for i, (title, pv_img) in enumerate(previews):
        axes[i].imshow(pv_img)
        axes[i].set_title(title, fontsize=9)
        axes[i].axis('off')
    for j in range(n, len(axes)):
        axes[j].axis('off')

    plt.suptitle(f"Augmentation Preview — {os.path.basename(sample_path)}",
                 fontsize=11, y=1.01)
    plt.tight_layout()

    os.makedirs("debug_output", exist_ok=True)
    out = "debug_output/augmentation_preview.jpg"
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"\n  📁 Preview lưu tại: {out}")
    print(f"     Kiểm tra bằng mắt: augmentation có hợp lý không?")


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Data Augmentation cho train set")
    parser.add_argument("--dry-run", action="store_true",
                        help="Không ghi file, chỉ in số lượng")
    parser.add_argument("--preview", action="store_true",
                        help="Lưu ảnh minh hoạ các phép augmentation")
    args = parser.parse_args()

    if args.preview:
        print("Đang tạo preview...")
        save_preview()

    run_augmentation(dry_run=args.dry_run)


if __name__ == "__main__":
    main()