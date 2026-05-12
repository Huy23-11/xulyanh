"""
test_step05_knn.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Kiểm tra bước KNN Classification (cô lập):
  - Load ảnh train từ thư mục train/dog  train/cat  train/other
  - Trích HOG → train KNN
  - Predict trên tập val (20% tách ra)
  - In Accuracy + Confusion Matrix
  - Kiểm tra confidence threshold hợp lý
  - Lưu model ra file để dùng ở bước sau

Thuần numpy — KNN tự cài, không dùng sklearn
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Cấu trúc thư mục cần có:
  preprocess_step01/
  ├── train/
  │   ├── dog/    (ảnh chó, bất kỳ kích thước)
  │   ├── cat/    (ảnh mèo)
  │   └── other/  (ảnh nền / đồ vật)
  └── test_step05_knn.py
"""

import numpy as np
import cv2
import os
import sys
import pickle
import time

# ── Cấu hình ──────────────────────────────────────────────────────────
TRAIN_DIR   = "train"
MODEL_PATH  = "knn_model.pkl"
CLASSES     = ["dog", "cat", "other"]
WIN_SIZE    = 64
K           = 5        # số láng giềng
VAL_RATIO   = 0.2      # 20% làm tập val
CONF_THRESH = 0.5      # confidence tối thiểu để chấp nhận dự đoán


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
#  HOG (dùng lại từ step04)
# ══════════════════════════════════════════════

N_BINS = 9; CELL_SIZE = 8; CPB = 2
N_CELLS  = WIN_SIZE // CELL_SIZE          # 8
N_BLOCKS = N_CELLS - CPB + 1             # 7
HOG_DIM  = N_BLOCKS * N_BLOCKS * CPB * CPB * N_BINS   # 1764

def _gray(img):
    if img.ndim == 2: return img.astype(np.float64)
    return 0.299*img[:,:,2].astype(np.float64) + \
           0.587*img[:,:,1].astype(np.float64) + \
           0.114*img[:,:,0].astype(np.float64)

def _gradients(gray):
    h, w = gray.shape
    pad = np.pad(gray, 1, mode='reflect')
    Gx = pad[1:h+1, 2:w+2] - pad[1:h+1, 0:w]
    Gy = pad[2:h+2, 1:w+1] - pad[0:h,   1:w+1]
    mag = np.sqrt(Gx**2 + Gy**2)
    ang = np.degrees(np.arctan2(np.abs(Gy), np.abs(Gx)))
    ang = np.where(Gx < 0, 180.0 - ang, ang)
    return mag, np.clip(ang, 0, 179.9)

def _cell_hists(mag, ang):
    nc = WIN_SIZE // CELL_SIZE
    bw = 180.0 / N_BINS
    ch = np.zeros((nc, nc, N_BINS))
    for cy in range(nc):
        for cx in range(nc):
            m = mag[cy*CELL_SIZE:(cy+1)*CELL_SIZE,
                    cx*CELL_SIZE:(cx+1)*CELL_SIZE]
            a = ang[cy*CELL_SIZE:(cy+1)*CELL_SIZE,
                    cx*CELL_SIZE:(cx+1)*CELL_SIZE]
            lo = (a / bw).astype(np.int32) % N_BINS
            hi = (lo + 1) % N_BINS
            wh = (a / bw) - np.floor(a / bw)
            wl = 1.0 - wh
            for b in range(N_BINS):
                ch[cy, cx, b] += np.sum(m*(lo==b)*wl) + np.sum(m*(hi==b)*wh)
    return ch

def _norm_blocks(ch):
    eps = 1e-6; feats = []
    for by in range(N_BLOCKS):
        for bx in range(N_BLOCKS):
            b = ch[by:by+CPB, bx:bx+CPB, :].flatten()
            b = b / np.sqrt(np.dot(b,b) + eps**2)
            b = np.clip(b, 0, 0.2)
            b = b / np.sqrt(np.dot(b,b) + eps**2)
            feats.append(b)
    return np.concatenate(feats)

def extract_hog(patch):
    p = resize_bilinear(patch, WIN_SIZE, WIN_SIZE)
    return _norm_blocks(_cell_hists(*_gradients(_gray(p))))


# ══════════════════════════════════════════════
#  LOAD DỮ LIỆU
# ══════════════════════════════════════════════

AUG_MARKER = "_aug"   # hậu tố ảnh augmented

def load_dataset(train_dir=TRAIN_DIR):
    """
    Đọc ảnh từ train/dog, train/cat, train/other.
    FIX 1: other KHÔNG đọc ảnh aug (tránh other áp đảo KNN).
    FIX 2: trả thêm is_aug[] để tách val chỉ từ ảnh gốc.
    """
    X, y, paths, is_aug = [], [], [], []
    total = 0

    SEP = "-" * 50
    print(f"\n  {SEP}")
    print(f"  {'Class':<10} {'Goc':>8} {'Aug':>8} {'Tong':>8}  {'Bo qua':>8}")
    print(f"  {SEP}")

    for label_id, cls in enumerate(CLASSES):
        cls_dir = os.path.join(train_dir, cls)
        if not os.path.exists(cls_dir):
            print(f"  {cls} -- không tìm thấy thư mục")
            continue

        all_files = [f for f in os.listdir(cls_dir)
                     if f.lower().endswith(('.jpg','.jpeg','.png','.bmp'))]

        # other: chỉ dùng ảnh gốc, bỏ qua aug
        if cls == "other":
            files = [f for f in all_files if AUG_MARKER not in f]
        else:
            files = all_files

        ok_orig = ok_aug = skip_count = 0
        for fname in files:
            fpath = os.path.join(cls_dir, fname)
            img = cv2.imread(fpath)
            if img is None:
                skip_count += 1
                continue
            feat = extract_hog(img)
            X.append(feat)
            y.append(label_id)
            paths.append(fpath)
            aug_flag = (AUG_MARKER in fname)
            is_aug.append(aug_flag)
            if aug_flag: ok_aug  += 1
            else:        ok_orig += 1

        print(f"  {cls:<10} goc={ok_orig} aug={ok_aug} skip={skip_count}")
        total += ok_orig + ok_aug

    print(f"  {SEP}"); print(f"  TONG: {total}")

    if total == 0:
        return None, None, None, None

    return (np.array(X, dtype=np.float64),
            np.array(y, dtype=np.int32),
            paths,
            np.array(is_aug, dtype=bool))


def train_val_split(X, y, paths, is_aug, val_ratio=VAL_RATIO, seed=42):
    """
    FIX: Val chỉ lấy từ ảnh GỐC (is_aug=False).
    Train dùng tất cả còn lại (gốc + aug).

    Tại sao cần fix?
    Nếu dog_001.jpg vào train và dog_001_aug1.jpg vào val,
    2 ảnh này rất giống nhau → val accuracy bị ảo cao,
    không phản ánh khả năng nhận diện ảnh thật sự mới.
    """
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []

    for cls_id in range(len(CLASSES)):
        # Index của ảnh gốc trong class này
        orig_idx = np.where((y == cls_id) & (~is_aug))[0]
        aug_idx  = np.where((y == cls_id) &  is_aug  )[0]

        rng.shuffle(orig_idx)
        n_val = max(1, int(len(orig_idx) * val_ratio))

        # Val = 20% ảnh gốc
        val_idx.extend(orig_idx[:n_val].tolist())
        # Train = 80% ảnh gốc + toàn bộ aug (aug không vào val)
        train_idx.extend(orig_idx[n_val:].tolist())
        train_idx.extend(aug_idx.tolist())

    return (X[train_idx], y[train_idx],
            X[val_idx],   y[val_idx])


# ══════════════════════════════════════════════
#  TRAIN / VAL SPLIT (thuần numpy, không sklearn)
# ══════════════════════════════════════════════

def train_val_split(X, y, paths, is_aug, val_ratio=VAL_RATIO, seed=42):
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []

    for cls_id in range(len(CLASSES)):
        # Chỉ lấy ảnh GỐC cho val
        orig_idx = np.where((y == cls_id) & (~is_aug))[0]
        aug_idx  = np.where((y == cls_id) &  is_aug  )[0]

        rng.shuffle(orig_idx)
        n_val = max(1, int(len(orig_idx) * val_ratio))

        # Val = 20% ảnh gốc
        val_idx.extend(orig_idx[:n_val].tolist())
        # Train = 80% ảnh gốc + toàn bộ aug
        train_idx.extend(orig_idx[n_val:].tolist())
        train_idx.extend(aug_idx.tolist())

    return (X[train_idx], y[train_idx],
            X[val_idx],   y[val_idx])


# ══════════════════════════════════════════════
#  KNN — TỰ CÀI
# ══════════════════════════════════════════════

class KNNClassifier:
    """
    K-Nearest Neighbors thuần numpy.

    Thuật toán:
      Predict(x):
        1. Tính khoảng cách Euclidean từ x đến tất cả điểm train
        2. Lấy K điểm gần nhất
        3. Đếm nhãn → nhãn xuất hiện nhiều nhất = kết quả
        4. Confidence = số phiếu của nhãn thắng / K

    Tại sao dùng Euclidean?
      HOG đã chuẩn hóa L2 → các vector có độ dài ~1
      → Euclidean tương đương cosine similarity trong không gian này

    Tại sao K=5?
      K=1: quá nhạy với nhiễu (overfit)
      K lớn: bỏ qua cấu trúc cục bộ (underfit)
      K=5 là điểm cân bằng thực tế cho HOG+KNN
    """
    def __init__(self, k=K):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = X.copy()
        self.y_train = y.copy()

    def _distances(self, x):
        """Tính khoảng cách từ x đến tất cả điểm train (vectorized)."""
        diff = self.X_train - x          # (N, D)
        return np.sqrt(np.sum(diff**2, axis=1))   # (N,)

    def predict_one(self, x):
        """
        Predict 1 mẫu với Distance-Weighted Voting.
        Trả về (label_id, confidence)

        Thay vì mỗi láng giềng bỏ 1 phiếu như nhau,
        láng giềng GẦN HƠN được bỏ phiếu NẶNG HƠN:
            weight = 1 / (distance + eps)

        VD: neighbor cách 0.1 -> weight=10
            neighbor cách 1.0 -> weight=1
        -> Tránh trường hợp 3 neighbor xa thắng 2 neighbor rất gần.
        """
        dists    = self._distances(x)
        k_idx    = np.argsort(dists)[:self.k]
        k_labels = self.y_train[k_idx]
        k_dists  = dists[k_idx]

        eps     = 1e-6
        weights = 1.0 / (k_dists + eps)   # trọng số nghịch đảo khoảng cách

        votes = np.zeros(len(CLASSES), dtype=np.float64)
        for label, w in zip(k_labels, weights):
            votes[label] += w

        best = int(np.argmax(votes))
        conf = votes[best] / votes.sum()   # tỉ lệ trọng số class thắng
        return best, conf

    def predict_batch(self, X, verbose=False):
        """Predict nhiều mẫu. Trả về (labels, confidences)."""
        labels = np.zeros(len(X), dtype=np.int32)
        confs  = np.zeros(len(X), dtype=np.float64)
        for i, x in enumerate(X):
            labels[i], confs[i] = self.predict_one(x)
            if verbose and (i+1) % 10 == 0:
                print(f"    ... {i+1}/{len(X)}", end='\r')
        if verbose:
            print()
        return labels, confs

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump({'X_train': self.X_train,
                         'y_train': self.y_train,
                         'k':       self.k,
                         'classes': CLASSES}, f)
        print(f"  ✓ Model lưu tại: {path}")

    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            d = pickle.load(f)
        knn = KNNClassifier(k=d['k'])
        knn.X_train = d['X_train']
        knn.y_train = d['y_train']
        return knn


# ══════════════════════════════════════════════
#  ĐÁNH GIÁ
# ══════════════════════════════════════════════

def compute_metrics(y_true, y_pred, n_classes=3):
    """
    Tính Accuracy, Precision, Recall, F1 cho từng class.
    Tất cả thuần numpy — không dùng sklearn.
    """
    acc = float(np.mean(y_true == y_pred))

    # Confusion matrix (hàng = true, cột = pred)
    cm = np.zeros((n_classes, n_classes), dtype=np.int32)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    metrics = {}
    for i in range(n_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec   = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1     = 2 * prec * recall / (prec + recall) \
                 if (prec + recall) > 0 else 0.0
        metrics[CLASSES[i]] = {'precision': prec,
                                'recall':    recall,
                                'f1':        f1,
                                'support':   int(cm[i].sum())}
    return acc, cm, metrics


def print_confusion_matrix(cm):
    print(f"\n  Confusion Matrix (hàng=True, cột=Predicted):")
    header = f"  {'':>8}" + "".join(f"  {c:>7}" for c in CLASSES)
    print(header)
    print(f"  {'─'*40}")
    for i, row_label in enumerate(CLASSES):
        row_str = f"  {row_label:>8} |"
        for j in range(len(CLASSES)):
            val = cm[i, j]
            # Highlight đường chéo (đúng) bằng dấu *
            marker = "*" if i == j else " "
            row_str += f" {val:>5}{marker} "
        print(row_str)
    print(f"  {'─'*40}")
    print(f"  (* = dự đoán đúng)")


def print_metrics(acc, metrics):
    print(f"\n  Accuracy tổng: {acc*100:.1f}%")
    print(f"\n  {'Class':<8} {'Precision':>10} {'Recall':>8} "
          f"{'F1':>8} {'Support':>9}")
    print(f"  {'─'*48}")
    for cls, m in metrics.items():
        print(f"  {cls:<8} {m['precision']:>10.3f} {m['recall']:>8.3f} "
              f"{m['f1']:>8.3f} {m['support']:>9}")


def analyze_confidence(y_true, y_pred, confs, thresholds=None):
    """
    Phân tích ảnh hưởng của confidence threshold:
    Nếu confidence < threshold → bỏ qua dự đoán (coi là "other").
    In bảng: threshold vs số mẫu giữ lại vs accuracy.
    """
    if thresholds is None:
        thresholds = [0.4, 0.5, 0.6, 0.8, 1.0]

    print(f"\n  PHÂN TÍCH CONFIDENCE THRESHOLD:")
    print(f"  {'─'*50}")
    print(f"  {'Threshold':>12} {'Giữ lại':>10} {'Bỏ qua':>8} {'Accuracy':>10}")
    print(f"  {'─'*50}")

    best_thresh = 0.5
    best_f1 = 0.0

    for th in thresholds:
        keep      = confs >= th
        n_keep    = int(keep.sum())
        n_drop    = len(confs) - n_keep
        if n_keep == 0:
            print(f"  {th:>12.1f} {n_keep:>10} {n_drop:>8}   (không còn mẫu)")
            continue
        acc_th = float(np.mean(y_true[keep] == y_pred[keep]))
        print(f"  {th:>12.1f} {n_keep:>10} {n_drop:>8} {acc_th*100:>9.1f}%")

        # Chọn threshold tốt nhất (accuracy cao, còn đủ mẫu)
        if acc_th > best_f1 and n_keep >= len(confs) * 0.5:
            best_f1 = acc_th
            best_thresh = th

    print(f"  {'─'*50}")
    print(f"  → Gợi ý dùng threshold = {best_thresh:.1f}  "
          f"(accuracy cao, còn ≥50% mẫu)")
    return best_thresh


# ══════════════════════════════════════════════
#  VISUALIZE — ảnh đúng/sai
# ══════════════════════════════════════════════

def save_prediction_grid(val_images, y_true, y_pred, confs, out_path,
                         max_show=20):
    """
    Lưới ảnh: nền XANH LÁ = đúng, nền ĐỎ = sai.
    Hiển thị nhãn thật, nhãn dự đoán, confidence.
    """
    CELL_W, CELL_H = 90, 110
    COLS = 5
    n    = min(max_show, len(val_images))
    rows = (n + COLS - 1) // COLS

    canvas = np.ones((rows * CELL_H + 40, COLS * CELL_W, 3),
                     dtype=np.uint8) * 30

    for i in range(n):
        row_i = i // COLS
        col_i = i  % COLS
        x_off = col_i * CELL_W
        y_off = row_i * CELL_H + 40

        img   = resize_bilinear(val_images[i], 64, 64)
        correct = (y_true[i] == y_pred[i])
        color   = (0, 160, 0) if correct else (0, 0, 180)

        # Vẽ border
        bordered = cv2.copyMakeBorder(img, 3,3,3,3,
                                      cv2.BORDER_CONSTANT, value=color)
        bh, bw = bordered.shape[:2]
        bh = min(bh, CELL_H - 28)
        canvas[y_off:y_off+bh, x_off:x_off+bw] = bordered[:bh]

        # Nhãn
        true_name = CLASSES[y_true[i]]
        pred_name = CLASSES[y_pred[i]]
        cv2.putText(canvas, f"T:{true_name[:3]}",
                    (x_off+2, y_off+bh+11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (180,180,180), 1)
        cv2.putText(canvas, f"P:{pred_name[:3]} {confs[i]:.0%}",
                    (x_off+2, y_off+bh+22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1)

    # Tiêu đề
    cv2.putText(canvas, f"Xanh=dung / Do=sai  ({n} anh dau tien cua tap val)",
                (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 80), 1)

    cv2.imwrite(out_path, canvas)


# ══════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════

def main():
    print(f"\n{'═'*52}")
    print(f"  TEST BƯỚC 5 — KNN CLASSIFICATION")
    print(f"  K={K} | HOG_DIM={HOG_DIM} | val_ratio={VAL_RATIO}")
    print(f"{'═'*52}")

    os.makedirs("debug_output", exist_ok=True)

    # ── 1. Load dữ liệu ──────────────────────────────────────
    print(f"\n[1] Load dữ liệu từ '{TRAIN_DIR}/'...")
    X, y, paths, is_aug = load_dataset(TRAIN_DIR)
    if X is None:
        print("\n[ERROR] Không load được dữ liệu!")
        print("  Hãy tạo thư mục train/dog, train/cat, train/other")
        print("  và bỏ ảnh vào từng thư mục.")
        sys.exit(1)

    # Kiểm tra số lượng tối thiểu
    for cls_id, cls in enumerate(CLASSES):
        n = int(np.sum(y == cls_id))
        status = "✓" if n >= 10 else "⚠️  CẦN THÊM ẢNH (tối thiểu 10)"
        print(f"  {cls}: {n} ảnh  {status}")

    # ── 2. Train / Val split ──────────────────────────────────
    print(f"\n[2] Tách train/val ({int((1-VAL_RATIO)*100)}/{int(VAL_RATIO*100)})...")
    X_tr, y_tr, X_val, y_val = train_val_split(X, y, paths, is_aug, VAL_RATIO)
    print(f"  Train: {len(X_tr)}  |  Val: {len(X_val)}")

    # ── 3. Train KNN ──────────────────────────────────────────
    print(f"\n[3] Train KNN (k={K})...")
    t0  = time.time()
    knn = KNNClassifier(k=K)
    knn.fit(X_tr, y_tr)
    print(f"  Fit xong trong {time.time()-t0:.2f}s")

    # ── 4. Predict trên val ───────────────────────────────────
    print(f"\n[4] Predict trên {len(X_val)} mẫu val...")
    print(f"  (Có thể mất vài phút vì KNN tính khoảng cách toàn bộ train)")
    t0 = time.time()
    y_pred, confs = knn.predict_batch(X_val, verbose=True)
    elapsed = time.time() - t0
    print(f"  Predict xong trong {elapsed:.1f}s  "
          f"({elapsed/len(X_val)*1000:.1f}ms/mẫu)")

    # ── 5. Đánh giá ───────────────────────────────────────────
    print(f"\n[5] KẾT QUẢ ĐÁNH GIÁ:")
    acc, cm, metrics = compute_metrics(y_val, y_pred)
    print_confusion_matrix(cm)
    print_metrics(acc, metrics)

    # ── 6. Phân tích confidence ───────────────────────────────
    best_thresh = analyze_confidence(y_val, y_pred, confs)

    # ── 7. Nhận xét tự động ───────────────────────────────────
    print(f"\n[6] NHẬN XÉT:")
    print(f"  {'─'*48}")
    if acc >= 0.80:
        print(f"  ✅ Accuracy = {acc*100:.1f}% — Model đạt yêu cầu (≥80%)")
    elif acc >= 0.65:
        print(f"  ⚠️  Accuracy = {acc*100:.1f}% — Tạm được, nên thêm dữ liệu")
    else:
        print(f"  ❌ Accuracy = {acc*100:.1f}% — Quá thấp!")
        print(f"     Nguyên nhân thường gặp:")
        print(f"     • Ít ảnh train (cần ≥50 ảnh/class)")
        print(f"     • Ảnh train không đa dạng (góc, ánh sáng)")
        print(f"     • Thư mục train/other thiếu → false positive nhiều")

    for cls, m in metrics.items():
        if m['recall'] < 0.5 and m['support'] > 0:
            print(f"  ⚠️  Class '{cls}': recall={m['recall']:.2f} thấp "
                  f"→ model hay bỏ sót {cls}")

    # ── 8. Lưu model ─────────────────────────────────────────
    print(f"\n[7] Lưu model...")
    knn.save(MODEL_PATH)

    # ── 9. Visualize ─────────────────────────────────────────
    # Load lại ảnh val để hiển thị
    val_images = []
    for cls_id in range(len(CLASSES)):
        cls_dir = os.path.join(TRAIN_DIR, CLASSES[cls_id])
        if not os.path.exists(cls_dir):
            continue
        files = sorted([f for f in os.listdir(cls_dir)
                        if f.lower().endswith(('.jpg','.jpeg','.png','.bmp'))])
        n_val_cls = max(1, int(len(files) * VAL_RATIO))
        for fname in files[:n_val_cls]:
            img = cv2.imread(os.path.join(cls_dir, fname))
            if img is not None:
                val_images.append(img)

    if val_images and len(val_images) == len(y_val):
        grid_path = "debug_output/test_step05_predictions.jpg"
        save_prediction_grid(val_images, y_val, y_pred, confs, grid_path)
        print(f"\n  📁 debug_output/test_step05_predictions.jpg")
        print(f"     → Lưới ảnh: XANH=đúng / ĐỎ=sai + nhãn + confidence")

    print(f"\n{'═'*52}")
    print(f"  KẾT QUẢ: {'✅ PASS (≥80%)' if acc>=0.8 else '⚠️  CHƯA ĐẠT — xem gợi ý trên'}")
    print(f"  Model   : {MODEL_PATH}  (dùng cho bước 6)")
    print(f"  Conf    : dùng threshold = {best_thresh:.1f} ở bước inference")
    print(f"{'═'*52}\n")


if __name__ == "__main__":
    main()