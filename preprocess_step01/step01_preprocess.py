"""
step01_preprocess.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Pipeline bước 1 — Tiền xử lý ảnh (THUẦN NUMPY, không dùng
hàm xử lý của thư viện)

Các bước:
  1. Resize        (Bilinear Interpolation)
  2. Grayscale     (công thức BT.601)
  3. Histogram EQ  (CDF mapping)
  4. Gaussian Blur (tích chập 2D tự cài)
  5. Threshold     (4 phương pháp: Otsu / Adaptive / Triangle / Isodata)
  6. Morphology    (Erode, Dilate, Close, Open)

Chỉ dùng cv2 cho: imread / imwrite / imshow  (I/O thuần túy)
Toàn bộ thuật toán xử lý: tự cài bằng numpy
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import numpy as np
import cv2
import os


# ══════════════════════════════════════════════════════════════════════
#  BƯỚC 1 — RESIZE  (Nội suy song tuyến / Bilinear Interpolation)
# ══════════════════════════════════════════════════════════════════════

def resize_bilinear(image, new_h, new_w):
    """
    Thu phóng ảnh về kích thước (new_h × new_w) bằng nội suy song tuyến.

    Ý tưởng:
      Mỗi pixel (r, c) trong ảnh mới được ánh xạ về tọa độ thực
      (row_old, col_old) trong ảnh cũ. Vì tọa độ này thường không
      nguyên, ta lấy giá trị bằng cách nội suy từ 4 pixel lân cận:

          Q11──────Q12
           │  (r,c) │
          Q21──────Q22

      f ≈ (1-dr)(1-dc)·Q11 + dr(1-dc)·Q21 + (1-dr)dc·Q12 + dr·dc·Q22
      với dr, dc là phần thập phân của tọa độ thực.
    """
    old_h, old_w = image.shape[:2]
    is_color = (len(image.shape) == 3)

    # Tọa độ pixel mới → ánh xạ về ảnh cũ (pixel-center: +0.5)
    row_old = (np.arange(new_h) + 0.5) * (old_h / new_h) - 0.5
    col_old = (np.arange(new_w) + 0.5) * (old_w / new_w) - 0.5

    row_old = np.clip(row_old, 0, old_h - 1)
    col_old = np.clip(col_old, 0, old_w - 1)

    r0 = np.floor(row_old).astype(np.int32)
    c0 = np.floor(col_old).astype(np.int32)
    r1 = np.minimum(r0 + 1, old_h - 1)
    c1 = np.minimum(c0 + 1, old_w - 1)

    dr = (row_old - r0).reshape(-1, 1)   # (new_h, 1)
    dc = (col_old - c0).reshape(1, -1)   # (1, new_w)

    img = image.astype(np.float64)

    if is_color:
        dr3 = dr[:, :, np.newaxis]
        dc3 = dc[:, :, np.newaxis]
        Q11 = img[r0[:, None], c0[None, :]]
        Q21 = img[r1[:, None], c0[None, :]]
        Q12 = img[r0[:, None], c1[None, :]]
        Q22 = img[r1[:, None], c1[None, :]]
        out = (1-dr3)*(1-dc3)*Q11 + dr3*(1-dc3)*Q21 + \
              (1-dr3)*dc3*Q12   + dr3*dc3*Q22
    else:
        Q11 = img[r0[:, None], c0[None, :]]
        Q21 = img[r1[:, None], c0[None, :]]
        Q12 = img[r0[:, None], c1[None, :]]
        Q22 = img[r1[:, None], c1[None, :]]
        out = (1-dr)*(1-dc)*Q11 + dr*(1-dc)*Q21 + \
              (1-dr)*dc*Q12    + dr*dc*Q22

    return np.clip(out, 0, 255).astype(np.uint8)


def resize_to_max_width(image, max_width=800):
    """Thu nhỏ ảnh về tối đa max_width px, giữ nguyên tỉ lệ."""
    h, w = image.shape[:2]
    if w <= max_width:
        print(f"  [Resize]  Không cần resize ({w}×{h})")
        return image
    scale = max_width / w
    new_w = int(w * scale)
    new_h = int(h * scale)
    out = resize_bilinear(image, new_h, new_w)
    print(f"  [Resize]  {w}×{h}  →  {new_w}×{new_h}")
    return out


# ══════════════════════════════════════════════════════════════════════
#  BƯỚC 2 — GRAYSCALE
# ══════════════════════════════════════════════════════════════════════

def to_grayscale(image_bgr):
    """
    BGR → Grayscale theo chuẩn BT.601 (chuẩn truyền hình):

        Gray = 0.299·R + 0.587·G + 0.114·B

    Tại sao không dùng (R+G+B)/3?
    Vì mắt người nhạy cảm với màu xanh lá (G) nhất, ít nhạy với
    xanh dương (B) nhất → cần trọng số khác nhau để ảnh xám trông
    đúng với cảm nhận thị giác.
    """
    img = image_bgr.astype(np.float64)
    B, G, R = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    gray = 0.299 * R + 0.587 * G + 0.114 * B
    return np.clip(gray, 0, 255).astype(np.uint8)


# ══════════════════════════════════════════════════════════════════════
#  BƯỚC 3 — CÂN BẰNG HISTOGRAM
# ══════════════════════════════════════════════════════════════════════

def equalize_histogram(gray):
    """
    Histogram Equalization — dàn đều phân phối mức sáng:

    1. Tính histogram H[i] = số pixel có giá trị i
    2. Tính CDF = tổng tích lũy của H
    3. Ánh xạ lại từng pixel:
           new_val = round( (CDF[val] - CDF_min) / (N - CDF_min) × 255 )

    Kết quả: ảnh có histogram phẳng hơn → tương phản tốt hơn,
    giúp bước threshold nhận diện foreground/background dễ hơn.
    """
    # Tính histogram
    hist = np.zeros(256, dtype=np.int64)
    for val in range(256):
        hist[val] = np.sum(gray == val)

    # CDF (hàm phân phối tích lũy)
    cdf = np.cumsum(hist)
    cdf_min = int(cdf[cdf > 0][0])
    N = int(gray.size)

    # Look Up Table (LUT)
    lut = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        if cdf[i] > 0:
            lut[i] = round((cdf[i] - cdf_min) / (N - cdf_min) * 255)

    return lut[gray]


# ══════════════════════════════════════════════════════════════════════
#  BƯỚC 4 — GAUSSIAN BLUR
# ══════════════════════════════════════════════════════════════════════

def make_gaussian_kernel(size=5, sigma=1.0):
    """
    Tạo kernel Gaussian 2D:

        G(x,y) = exp(-(x²+y²) / 2σ²)

    Sau đó chia cho tổng để tổng kernel = 1 (chuẩn hóa).
    """
    k = size // 2
    kernel = np.zeros((size, size), dtype=np.float64)
    for i in range(size):
        for j in range(size):
            x, y = i - k, j - k
            kernel[i, j] = np.exp(-(x*x + y*y) / (2 * sigma * sigma))
    kernel /= kernel.sum()
    return kernel


def convolve2d(image, kernel):
    """
    Tích chập 2D thuần numpy:

    Kỹ thuật: thay vì lồng 4 vòng for (chậm),
    ta loop kh×kw lần (nhỏ), mỗi lần xử lý TOÀN BỘ ảnh bằng numpy.

    Padding mode 'reflect': lấy gương ở biên ảnh để tránh viền đen.
    """
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2

    padded = np.pad(
        image.astype(np.float64),
        ((pad_h, pad_h), (pad_w, pad_w)),
        mode='reflect'
    )
    output = np.zeros_like(image, dtype=np.float64)

    for i in range(kh):
        for j in range(kw):
            output += kernel[i, j] * padded[i:i + image.shape[0],
                                             j:j + image.shape[1]]

    return np.clip(output, 0, 255).astype(np.uint8)


def gaussian_blur(gray, size=5, sigma=1.0):
    kernel = make_gaussian_kernel(size, sigma)
    return convolve2d(gray, kernel)


# ══════════════════════════════════════════════════════════════════════
#  BƯỚC 5 — THRESHOLD (4 PHƯƠNG PHÁP)
# ══════════════════════════════════════════════════════════════════════

def _build_histogram(gray):
    """Hàm tiện ích: tính histogram chuẩn hóa (xác suất)."""
    hist = np.zeros(256, dtype=np.float64)
    for i in range(256):
        hist[i] = np.sum(gray == i)
    hist /= gray.size
    return hist


# ── 5A: Otsu ──────────────────────────────────────────────────────────
def threshold_otsu(gray):
    """
    Phương pháp OTSU (1979):

    Ý tưởng: tìm T sao cho phương sai GIỮA 2 lớp đạt cực đại:
        σ²_B(T) = w₀·w₁·(μ₀ - μ₁)²

        w₀, w₁ : tỉ lệ pixel thuộc lớp background / foreground
        μ₀, μ₁ : giá trị trung bình mỗi lớp

    Phù hợp nhất: ảnh có histogram 2 đỉnh rõ ràng (bimodal).
    Không tốt khi ánh sáng không đều.
    """
    hist = _build_histogram(gray)

    best_T, best_var = 0, -1.0
    for T in range(1, 256):
        w0 = hist[:T].sum()
        w1 = hist[T:].sum()
        if w0 == 0 or w1 == 0:
            continue
        mu0 = float(np.sum(np.arange(T)     * hist[:T])) / w0
        mu1 = float(np.sum(np.arange(T,256) * hist[T:])) / w1
        var = w0 * w1 * (mu0 - mu1) ** 2
        if var > best_var:
            best_var, best_T = var, T

    binary = (gray >= best_T).astype(np.uint8) * 255
    print(f"    Ngưỡng tự động T = {best_T}")
    return binary, best_T


# ── 5B: Adaptive ──────────────────────────────────────────────────────
def threshold_adaptive(gray, block_size=31, C=5):
    """
    Adaptive Threshold (ngưỡng thích nghi cục bộ):

    Mỗi pixel (r,c) có ngưỡng riêng:
        T(r,c) = mean_local(r,c) - C

    mean_local được tính bằng Integral Image (O(1) mỗi pixel).

    Phù hợp nhất: ảnh có ánh sáng KHÔNG ĐỀU (một vùng sáng, vùng tối).
    Nhược điểm: nhạy với texture, có thể tạo nhiễu ở vùng có nhiều chi tiết.
    """
    assert block_size % 2 == 1, "block_size phải là số lẻ"

    pad = block_size // 2
    padded = np.pad(gray.astype(np.float64), pad, mode='reflect')

    # Integral image — thêm hàng/cột 0 ở đầu → shape (H+1, W+1)
    integral = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    integral = np.pad(integral, ((1, 0), (1, 0)), mode='constant', constant_values=0)

    h, w = gray.shape
    r0 = np.arange(h)
    c0 = np.arange(w)
    r1 = r0 + block_size   # max = (h-1)+31 = h+30 < integral.shape[0] = h+31 ✓
    c1 = c0 + block_size

    A = integral[r0[:, None], c0[None, :]]
    B = integral[r1[:, None], c0[None, :]]
    Cv = integral[r0[:, None], c1[None, :]]
    D = integral[r1[:, None], c1[None, :]]

    local_mean = (D - B - Cv + A) / (block_size * block_size)
    threshold_map = local_mean - C

    binary = (gray.astype(np.float64) >= threshold_map).astype(np.uint8) * 255
    print(f"    block_size={block_size}, C={C}")
    return binary


# ── 5C: Triangle ──────────────────────────────────────────────────────
def threshold_triangle(gray):
    """
    Phương pháp TRIANGLE (Zack, 1977):

    1. Tìm đỉnh cao nhất của histogram (giá trị xuất hiện nhiều nhất)
    2. Kẻ đường thẳng từ đỉnh đó đến đầu cuối histogram
    3. Tìm điểm trên histogram XA đường thẳng nhất → đó là T

    Phù hợp nhất: ảnh histogram LỆCH 1 BÊN (skewed), ví dụ ảnh
    có nền trắng chiếm đa số, vật thể nhỏ tối hơn.
    Không tốt khi histogram có 2 đỉnh gần bằng nhau.
    """
    hist = np.zeros(256, dtype=np.float64)
    for i in range(256):
        hist[i] = np.sum(gray == i)

    peak_idx = int(np.argmax(hist))

    # Kẻ đường từ đỉnh về phía đuôi dài hơn
    if peak_idx < 128:
        x1, y1 = peak_idx, hist[peak_idx]
        x2, y2 = 255, 0.0
        search = range(peak_idx + 1, 256)
    else:
        x1, y1 = 0, 0.0
        x2, y2 = peak_idx, hist[peak_idx]
        search = range(0, peak_idx)

    # Khoảng cách từ điểm (x, hist[x]) đến đường thẳng (x1,y1)–(x2,y2):
    #   d = |A·x + B·y + C| / sqrt(A²+B²)
    A = float(y2 - y1)
    B = float(-(x2 - x1))
    C_val = float(x2 * y1 - y2 * x1)
    denom = np.sqrt(A*A + B*B)

    best_T, best_d = peak_idx, -1.0
    for x in search:
        d = abs(A * x + B * hist[x] + C_val) / denom
        if d > best_d:
            best_d, best_T = d, x

    binary = (gray >= best_T).astype(np.uint8) * 255
    print(f"    Đỉnh histogram = {peak_idx}, Ngưỡng T = {best_T}")
    return binary, best_T


# ── 5D: Isodata (Ridler-Calvard) ──────────────────────────────────────
def threshold_isodata(gray, max_iter=100):
    """
    Phương pháp ISODATA — còn gọi là Iterative Mean:

    1. Khởi tạo  T₀ = mean(toàn ảnh)
    2. Lặp:
           μ_bg = mean(pixel < T)     ← trung bình vùng tối
           μ_fg = mean(pixel ≥ T)     ← trung bình vùng sáng
           T_mới = (μ_bg + μ_fg) / 2
    3. Dừng khi |T_mới - T| < 0.5

    Phù hợp nhất: ảnh có phân phối cường độ gần CHUẨN (Gaussian),
    ổn định hơn Otsu khi có nhiễu nhẹ.
    """
    T = float(gray.mean())

    for it in range(max_iter):
        lower = gray[gray < T]
        upper = gray[gray >= T]
        if len(lower) == 0 or len(upper) == 0:
            break
        T_new = (float(lower.mean()) + float(upper.mean())) / 2.0
        if abs(T_new - T) < 0.5:
            T = T_new
            break
        T = T_new

    T_int = int(round(T))
    binary = (gray >= T_int).astype(np.uint8) * 255
    print(f"    Ngưỡng hội tụ T = {T_int}  (sau {it+1} vòng lặp)")
    return binary, T_int


# ══════════════════════════════════════════════════════════════════════
#  BƯỚC 6 — MORPHOLOGY
# ══════════════════════════════════════════════════════════════════════

def make_ellipse_kernel(size=7):
    """
    Structuring element hình ellipse:
    Phù hợp cho vật thể tự nhiên (con vật) hơn hình vuông vì
    không tạo góc nhọn nhân tạo.
    """
    k = size // 2
    kernel = np.zeros((size, size), dtype=np.uint8)
    for i in range(size):
        for j in range(size):
            if (i - k)**2 + (j - k)**2 <= k**2:
                kernel[i, j] = 1
    return kernel


def erode(binary, kernel):
    """
    Erosion: pixel output = 255 chỉ khi TẤT CẢ pixel
    trong vùng kernel đều = 255.
    → Thu nhỏ vùng trắng, xóa nhiễu nhỏ.
    """
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(binary.astype(np.float64),
                    ((ph, ph), (pw, pw)), mode='constant', constant_values=0)
    output = np.full_like(binary, 255, dtype=np.float64)

    for i in range(kh):
        for j in range(kw):
            if kernel[i, j] == 1:
                output = np.minimum(
                    output,
                    padded[i:i+binary.shape[0], j:j+binary.shape[1]]
                )
    return output.astype(np.uint8)


def dilate(binary, kernel):
    """
    Dilation: pixel output = 255 nếu CÓ ÍT NHẤT 1 pixel
    trong vùng kernel = 255.
    → Mở rộng vùng trắng, lấp đầy lỗ hổng.
    """
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(binary.astype(np.float64),
                    ((ph, ph), (pw, pw)), mode='constant', constant_values=0)
    output = np.zeros_like(binary, dtype=np.float64)

    for i in range(kh):
        for j in range(kw):
            if kernel[i, j] == 1:
                output = np.maximum(
                    output,
                    padded[i:i+binary.shape[0], j:j+binary.shape[1]]
                )
    return output.astype(np.uint8)


def morphology_close(binary, kernel, iterations=2):
    """CLOSE = Dilate trước → Erode sau: lấp lỗ hổng bên trong."""
    r = binary.copy()
    for _ in range(iterations):
        r = dilate(r, kernel)
    for _ in range(iterations):
        r = erode(r, kernel)
    return r


def morphology_open(binary, kernel, iterations=1):
    """OPEN = Erode trước → Dilate sau: xóa nhiễu bên ngoài."""
    r = binary.copy()
    for _ in range(iterations):
        r = erode(r, kernel)
    for _ in range(iterations):
        r = dilate(r, kernel)
    return r


# ══════════════════════════════════════════════════════════════════════
#  HÀM CHẠY CHÍNH
# ══════════════════════════════════════════════════════════════════════

def run_step01(image_path, threshold_method="otsu", out_dir="debug_output"):
    """
    Chạy toàn bộ 6 bước và lưu ảnh debug sau mỗi bước vào out_dir/.
    threshold_method: 'otsu' | 'adaptive' | 'triangle' | 'isodata'
    """
    os.makedirs(out_dir, exist_ok=True)
    m = threshold_method  # tên ngắn dùng trong tên file

    # Load
    original = cv2.imread(image_path)
    if original is None:
        print(f"[ERROR] Không đọc được: {image_path}")
        return None
    h0, w0 = original.shape[:2]
    print(f"\n{'═'*50}")
    print(f"  Ảnh gốc : {w0}×{h0}  |  Method: {threshold_method.upper()}")
    print(f"{'═'*50}")
    cv2.imwrite(os.path.join(out_dir, "0_original.jpg"), original)

    # Bước 1
    print("\n[Bước 1] Resize")
    resized = resize_to_max_width(original, max_width=800)
    cv2.imwrite(os.path.join(out_dir, "1_resized.jpg"), resized)

    # Bước 2
    print("\n[Bước 2] Grayscale")
    gray = to_grayscale(resized)
    cv2.imwrite(os.path.join(out_dir, "2_grayscale.jpg"), gray)

    # Bước 3
    print("\n[Bước 3] Cân bằng Histogram")
    equalized = equalize_histogram(gray)
    cv2.imwrite(os.path.join(out_dir, "3_equalized.jpg"), equalized)

    # Bước 4
    print("\n[Bước 4] Gaussian Blur (5×5, σ=1.0)")
    blurred = gaussian_blur(equalized, size=5, sigma=1.0)
    cv2.imwrite(os.path.join(out_dir, "4_blurred.jpg"), blurred)

    # Bước 5
    print(f"\n[Bước 5] Threshold — {threshold_method.upper()}")
    if threshold_method == "otsu":
        binary, _ = threshold_otsu(blurred)
    elif threshold_method == "adaptive":
        binary = threshold_adaptive(blurred, block_size=31, C=5)
    elif threshold_method == "triangle":
        binary, _ = threshold_triangle(blurred)
    elif threshold_method == "isodata":
        binary, _ = threshold_isodata(blurred)
    else:
        raise ValueError(f"Không hỗ trợ method: {threshold_method}")
    cv2.imwrite(os.path.join(out_dir, f"5_threshold_{m}.jpg"), binary)

    # Bước 6
    print("\n[Bước 6] Morphology (Close → Open)")
    kernel = make_ellipse_kernel(size=7)
    morph = morphology_close(binary, kernel, iterations=2)
    morph = morphology_open(morph, kernel,  iterations=1)
    cv2.imwrite(os.path.join(out_dir, f"6_morphology_{m}.jpg"), morph)

    print(f"\n✓ Xong! Ảnh debug đã lưu tại: ./{out_dir}/\n")
    return resized, gray, equalized, blurred, binary, morph


# ══════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("\nCách dùng:")
        print("  python step01_preprocess.py <ảnh> [method]")
        print("\n  method: otsu | adaptive | triangle | isodata  (mặc định: otsu)")
        print("\nVí dụ:")
        print("  python step01_preprocess.py test_images/scene1.jpg otsu")
        print("  python step01_preprocess.py test_images/scene1.jpg adaptive")
        sys.exit(0)

    img_path = sys.argv[1]
    method   = sys.argv[2] if len(sys.argv) >= 3 else "otsu"

    run_step01(img_path, threshold_method=method)