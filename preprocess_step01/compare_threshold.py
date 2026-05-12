"""
compare_threshold.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Chạy cả 4 phương pháp threshold trên cùng 1 ảnh,
lưu ảnh so sánh side-by-side để dễ đánh giá.

Cách chạy:
  python compare_threshold.py <đường_dẫn_ảnh>

Ví dụ:
  python compare_threshold.py test_images/scene1.jpg
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import cv2
import numpy as np
import sys
import os

from step01_preprocess import (
    resize_to_max_width,
    to_grayscale,
    equalize_histogram,
    gaussian_blur,
    threshold_otsu,
    threshold_adaptive,
    threshold_triangle,
    threshold_isodata,
    morphology_close,
    morphology_open,
    make_ellipse_kernel,
)

OUT_DIR = "debug_output"


def add_label(img_gray, text, font_scale=0.7, thickness=2):
    """Vẽ nhãn text lên ảnh grayscale (trả về BGR để ghép màu)."""
    bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    cv2.putText(bgr, text, (8, 28),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 200, 255), thickness)
    return bgr


def compare(image_path):
    os.makedirs(OUT_DIR, exist_ok=True)

    # ── Tiền xử lý chung ──────────────────────────────────────────
    original  = cv2.imread(image_path)
    resized   = resize_to_max_width(original, max_width=800)
    gray      = to_grayscale(resized)
    equalized = equalize_histogram(gray)
    blurred   = gaussian_blur(equalized, size=5, sigma=1.0)

    kernel = make_ellipse_kernel(size=7)

    # ── Chạy 4 method ─────────────────────────────────────────────
    methods = {}

    print("\n[Otsu]")
    b_otsu,     T_o = threshold_otsu(blurred)
    methods["Otsu (T=%d)" % T_o] = b_otsu

    print("\n[Adaptive]")
    b_adaptive       = threshold_adaptive(blurred, block_size=31, C=5)
    methods["Adaptive"] = b_adaptive

    print("\n[Triangle]")
    b_triangle, T_t = threshold_triangle(blurred)
    methods["Triangle (T=%d)" % T_t] = b_triangle

    print("\n[Isodata]")
    b_isodata,  T_i = threshold_isodata(blurred)
    methods["Isodata (T=%d)" % T_i] = b_isodata

    # ── Lưu từng ảnh threshold riêng ─────────────────────────────
    for name, img in methods.items():
        safe_name = name.split()[0].lower()
        cv2.imwrite(os.path.join(OUT_DIR, f"thresh_{safe_name}.jpg"), img)

    # ── Morphology sau mỗi method ─────────────────────────────────
    morph_results = {}
    for name, img in methods.items():
        m = morphology_close(img, kernel, iterations=2)
        m = morphology_open(m,   kernel, iterations=1)
        morph_results[name] = m
        safe_name = name.split()[0].lower()
        cv2.imwrite(os.path.join(OUT_DIR, f"morph_{safe_name}.jpg"), m)

    # ── Tạo ảnh so sánh side-by-side ─────────────────────────────
    # Hàng 1: blurred + 4 threshold
    # Hàng 2: blurred + 4 morphology

    h, w = blurred.shape
    margin = 4   # viền giữa các ô

    def make_row(center_label, center_img, panel_dict):
        """Tạo 1 hàng ảnh gồm 1 ảnh giữa + 4 panel."""
        c = add_label(center_img, center_label)
        panels = [c]
        for name, img in panel_dict.items():
            panels.append(add_label(img, name, font_scale=0.55))
        # Thêm viền trắng giữa các panel
        sep = np.ones((h, margin, 3), dtype=np.uint8) * 200
        row_parts = []
        for i, p in enumerate(panels):
            row_parts.append(p)
            if i < len(panels) - 1:
                row_parts.append(sep)
        return np.hstack(row_parts)

    row1 = make_row("Blurred (input)", blurred, methods)
    row2 = make_row("Blurred (input)", blurred, morph_results)

    # Thêm tiêu đề hàng
    def add_row_title(row_img, title):
        bar = np.ones((34, row_img.shape[1], 3), dtype=np.uint8) * 40
        cv2.putText(bar, title, (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 100), 2)
        return np.vstack([bar, row_img])

    row1 = add_row_title(row1, "THRESHOLD")
    row2 = add_row_title(row2, "SAU MORPHOLOGY (Close+Open)")

    h_sep = np.ones((8, row1.shape[1], 3), dtype=np.uint8) * 200
    combined = np.vstack([row1, h_sep, row2])

    out_path = os.path.join(OUT_DIR, "COMPARE_all_methods.jpg")
    cv2.imwrite(out_path, combined)

    print(f"\n{'═'*55}")
    print(f"  ✓ Ảnh so sánh đã lưu: {out_path}")
    print(f"  ✓ Ảnh từng bước      : ./{OUT_DIR}/thresh_*.jpg")
    print(f"                          ./{OUT_DIR}/morph_*.jpg")
    print(f"{'═'*55}\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Cách dùng: python compare_threshold.py <đường_dẫn_ảnh>")
        print("Ví dụ   : python compare_threshold.py test_images/scene1.jpg")
        sys.exit(0)
    compare(sys.argv[1])