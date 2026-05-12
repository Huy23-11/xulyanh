"""
test_step06_sliding_knn.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Bước 6: Kết nối Sliding Window + HOG + KNN
(CHƯA có NMS — mục tiêu là quan sát raw detection)

Tiêu chí pass:
  - Có 1 con chó → thấy CỤM bbox dày đặc quanh chó
  - Không có detection → lỗi HOG config hoặc threshold
  - Toàn ảnh đầy bbox → threshold quá thấp

Cách dùng:
  python test_step06_sliding_knn.py test_images/2cats.png
  python test_step06_sliding_knn.py test_images/1dog2cats.png
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import numpy as np
import cv2
import os
import sys
import pickle
import time

MODEL_PATH  = "knn_model.pkl"
CLASSES     = ["dog", "cat", "other"]
WIN_SIZE    = 64
STRIDE      = 32
SCALES = [0.5, 0.35, 0.25, 0.15]
CONF_THRESH = 0.8    # từ kết quả bước 5

# Màu vẽ bbox: dog=xanh lá, cat=đỏ
COLORS = {"dog": (0, 200, 0), "cat": (0, 0, 220)}


# ══════════════════════════════════════════════
#  RESIZE
# ══════════════════════════════════════════════

def resize_bilinear(image, new_h, new_w):
    old_h, old_w = image.shape[:2]
    is_color = (image.ndim == 3)
    row_src = np.clip(
        (np.arange(new_h)+0.5)*(old_h/new_h)-0.5, 0, old_h-1)
    col_src = np.clip(
        (np.arange(new_w)+0.5)*(old_w/new_w)-0.5, 0, old_w-1)
    r0=np.floor(row_src).astype(np.int32); c0=np.floor(col_src).astype(np.int32)
    r1=np.minimum(r0+1,old_h-1); c1=np.minimum(c0+1,old_w-1)
    dr=(row_src-r0).reshape(-1,1); dc=(col_src-c0).reshape(1,-1)
    img=image.astype(np.float64)
    if is_color: dr=dr[:,:,np.newaxis]; dc=dc[:,:,np.newaxis]
    Q11=img[r0[:,None],c0[None,:]]; Q21=img[r1[:,None],c0[None,:]]
    Q12=img[r0[:,None],c1[None,:]]; Q22=img[r1[:,None],c1[None,:]]
    return np.clip(
        (1-dr)*(1-dc)*Q11+dr*(1-dc)*Q21+(1-dr)*dc*Q12+dr*dc*Q22,
        0, 255).astype(np.uint8)


def smart_resize(image, max_size=800):
    h, w = image.shape[:2]
    long_side = max(h, w)
    if long_side <= max_size:
        return image, 1.0
    scale = max_size / long_side
    return resize_bilinear(image,
                           int(round(h*scale)),
                           int(round(w*scale))), scale


# ══════════════════════════════════════════════
#  HOG
# ══════════════════════════════════════════════

N_BINS=9; CELL_SIZE=8; CPB=2
N_CELLS=WIN_SIZE//CELL_SIZE; N_BLOCKS=N_CELLS-CPB+1

def extract_hog(patch):
    def _gray(i):
        if i.ndim==2: return i.astype(np.float64)
        return (0.299*i[:,:,2]+0.587*i[:,:,1]+0.114*i[:,:,0]).astype(np.float64)
    def _grad(g):
        h,w=g.shape; p=np.pad(g,1,mode='reflect')
        Gx=p[1:h+1,2:w+2]-p[1:h+1,0:w]
        Gy=p[2:h+2,1:w+1]-p[0:h,1:w+1]
        mag=np.sqrt(Gx**2+Gy**2)
        ang=np.degrees(np.arctan2(np.abs(Gy),np.abs(Gx)))
        return mag, np.clip(np.where(Gx<0,180-ang,ang),0,179.9)
    def _cells(mag,ang):
        bw=180/N_BINS; ch=np.zeros((N_CELLS,N_CELLS,N_BINS))
        for cy in range(N_CELLS):
            for cx in range(N_CELLS):
                m=mag[cy*CELL_SIZE:(cy+1)*CELL_SIZE,
                      cx*CELL_SIZE:(cx+1)*CELL_SIZE]
                a=ang[cy*CELL_SIZE:(cy+1)*CELL_SIZE,
                      cx*CELL_SIZE:(cx+1)*CELL_SIZE]
                lo=(a/bw).astype(int)%N_BINS; hi=(lo+1)%N_BINS
                wh=(a/bw)-np.floor(a/bw); wl=1-wh
                for b in range(N_BINS):
                    ch[cy,cx,b]+=np.sum(m*(lo==b)*wl)+np.sum(m*(hi==b)*wh)
        return ch
    def _norm(ch):
        eps=1e-6; feats=[]
        for by in range(N_BLOCKS):
            for bx in range(N_BLOCKS):
                b=ch[by:by+CPB,bx:bx+CPB,:].flatten()
                b=b/np.sqrt(np.dot(b,b)+eps**2)
                b=np.clip(b,0,0.2)
                b=b/np.sqrt(np.dot(b,b)+eps**2)
                feats.append(b)
        return np.concatenate(feats)
    p=resize_bilinear(patch,WIN_SIZE,WIN_SIZE)
    return _norm(_cells(*_grad(_gray(p))))


# ══════════════════════════════════════════════
#  KNN PREDICT
# ══════════════════════════════════════════════

def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Không tìm thấy {MODEL_PATH}")
        print("  Chạy test_step05_knn.py trước!")
        sys.exit(1)
    with open(MODEL_PATH, 'rb') as f:
        d = pickle.load(f)
    return d['X_train'], d['y_train'], d['k']


def knn_predict(x, X_train, y_train, k):
    """Distance-weighted KNN."""
    dists = np.sqrt(np.sum((X_train - x)**2, axis=1))
    k_idx = np.argsort(dists)[:k]
    w = 1.0 / (dists[k_idx] + 1e-6)
    votes = np.zeros(len(CLASSES))
    for label, ww in zip(y_train[k_idx], w):
        votes[label] += ww
    best = int(np.argmax(votes))
    return best, votes[best] / votes.sum()


# ══════════════════════════════════════════════
#  PYRAMID + SLIDING WINDOW
# ══════════════════════════════════════════════

def sliding_window(image, win_size=WIN_SIZE, stride=STRIDE):
    h, w = image.shape[:2]
    ys = list(range(0, h-win_size+1, stride))
    xs = list(range(0, w-win_size+1, stride))
    if ys and ys[-1] != h-win_size: ys.append(h-win_size)
    if xs and xs[-1] != w-win_size: xs.append(w-win_size)
    for y in ys:
        for x in xs:
            yield x, y, image[y:y+win_size, x:x+win_size]


def run_pyramid_sliding_knn(base_image, X_train, y_train, k,
                             conf_thresh=CONF_THRESH):
    """
    Chạy toàn bộ: Pyramid → Sliding Window → HOG → KNN.
    Trả về list detection:
      (x, y, w, h, label, confidence, scale)
      x,y,w,h: tọa độ trên ảnh BASE (scale 1.0)
    """
    detections = []
    bh, bw = base_image.shape[:2]

    for scale in SCALES:
        # Thu nhỏ ảnh theo scale
        new_h = max(1, int(round(bh * scale)))
        new_w = max(1, int(round(bw * scale)))
        if new_h < WIN_SIZE or new_w < WIN_SIZE:
            continue
        layer = resize_bilinear(base_image, new_h, new_w)

        for x, y, patch in sliding_window(layer, WIN_SIZE, STRIDE):
            feat = extract_hog(patch)
            pred, conf = knn_predict(feat, X_train, y_train, k)

            # Bỏ qua "other" và confidence thấp
            if pred == 2 or conf < conf_thresh:
                continue

            # Ánh xạ tọa độ về ảnh gốc (scale 1.0)
            x0 = int(round(x / scale))
            y0 = int(round(y / scale))
            w0 = int(round(WIN_SIZE / scale))
            h0 = int(round(WIN_SIZE / scale))

            detections.append((x0, y0, w0, h0,
                               CLASSES[pred], conf, scale))

    return detections


# ══════════════════════════════════════════════
#  VISUALIZE
# ══════════════════════════════════════════════

def draw_raw_detections(image, detections):
    """
    Vẽ TẤT CẢ raw detection (chưa NMS).
    dog=xanh lá, cat=đỏ.
    Mỗi bbox vẽ mờ (alpha blend) để thấy mật độ cụm.
    """
    vis = image.copy()

    for (x, y, w, h, label, conf, scale) in detections:
        color = COLORS[label]

        # Vẽ mờ để thấy độ chồng chéo
        overlay = vis.copy()
        cv2.rectangle(overlay, (x, y), (x+w, y+h), color, 1)
        cv2.addWeighted(overlay, 0.25, vis, 0.75, 0, vis)

    # Vẽ lại bbox đậm hơn cho detection có confidence cao nhất mỗi class
    for label in ["dog", "cat"]:
        cls_dets = [(x,y,w,h,c,s) for x,y,w,h,l,c,s in detections if l==label]
        if not cls_dets:
            continue
        best = max(cls_dets, key=lambda d: d[4])
        x,y,w,h,c,_ = best
        color = COLORS[label]
        cv2.rectangle(vis, (x,y), (x+w,y+h), color, 2)
        cv2.putText(vis, f"{label} {c:.0%}",
                    (x, max(y-5,15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    return vis


def draw_scale_breakdown(image, detections):
    """
    Tạo grid 2×2: mỗi ô = detection của 1 scale riêng.
    Giúp thấy scale nào detect tốt nhất.
    """
    CELL_W, CELL_H = 440, 360
    bh, bw = image.shape[:2]

    BORDER_COLORS = [
        (200,200,200), (0,200,255), (0,200,80), (80,80,255)
    ]

    cells = []
    for i, scale in enumerate(SCALES):
        # Lọc detection của scale này
        scale_dets = [(x,y,w,h,l,c) for x,y,w,h,l,c,s in detections
                      if abs(s - scale) < 0.01]

        vis = image.copy()
        n_dog = n_cat = 0
        for (x,y,w,h,label,conf) in scale_dets:
            color = COLORS[label]
            cv2.rectangle(vis,(x,y),(x+w,y+h),color,1)
            if label=="dog": n_dog+=1
            elif label=="cat": n_cat+=1

        # Fit vào cell
        fit_s = min((CELL_W-8)/bw, (CELL_H-40)/bh)
        fw = max(1,int(bw*fit_s)); fh = max(1,int(bh*fit_s))
        small = resize_bilinear(vis, fh, fw)

        cell = np.zeros((CELL_H, CELL_W, 3), dtype=np.uint8)
        yo = 36; xo = (CELL_W-fw)//2
        cell[yo:yo+fh, xo:xo+fw] = small
        cv2.rectangle(cell,(0,0),(CELL_W-1,CELL_H-1),BORDER_COLORS[i],3)

        label_str = (f"Scale {scale:.2f}x  |  "
                     f"dog={n_dog}  cat={n_cat}  total={len(scale_dets)}")
        cv2.putText(cell, label_str, (6,22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, BORDER_COLORS[i], 1)
        cells.append(cell)

    # Pad nếu ít hơn 4
    while len(cells) < 4:
        cells.append(np.zeros((CELL_H, CELL_W, 3), dtype=np.uint8))

    top = np.hstack([cells[0], cells[1]])
    bot = np.hstack([cells[2], cells[3]])
    grid = np.vstack([top, bot])

    title = np.zeros((44, grid.shape[1], 3), dtype=np.uint8)
    cv2.putText(title,
                "RAW DETECTION theo tung scale (chua NMS)  "
                "|  Xanh=dog  Do=cat",
                (10,28), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255,220,80), 2)
    return np.vstack([title, grid])


# ══════════════════════════════════════════════
#  KIỂM TRA PASS / FAIL
# ══════════════════════════════════════════════

def check_detections(detections, image_path):
    """
    Kiểm tra tiêu chí pass/fail của bước 6.
    """
    n_dog = sum(1 for *_,l,_,_ in detections if l=="dog")
    n_cat = sum(1 for *_,l,_,_ in detections if l=="cat")
    total = len(detections)

    print(f"\n  {'─'*50}")
    print(f"  Tổng raw detection : {total}")
    print(f"  Dog detections     : {n_dog}")
    print(f"  Cat detections     : {n_cat}")
    print(f"  {'─'*50}")

    all_pass = True

    # Tiêu chí 1: Phải có ít nhất 1 detection
    t1 = total > 0
    print(f"  [{'✓' if t1 else '✗'}] Có ít nhất 1 detection")
    if not t1:
        print(f"       → Lỗi: confidence threshold quá cao "
              f"({CONF_THRESH}) hoặc HOG config sai")
        all_pass = False

    # Tiêu chí 2: Không phủ kín toàn ảnh (< 30% tổng window)
    bh = bw = 800  # ước tính sau resize
    import math
    total_possible = sum(
        (math.ceil((int(round(bw*s))-WIN_SIZE)/STRIDE)+1) *
        (math.ceil((int(round(bh*s))-WIN_SIZE)/STRIDE)+1)
        for s in SCALES
        if int(round(bw*s))>=WIN_SIZE and int(round(bh*s))>=WIN_SIZE
    )
    ratio = total / max(total_possible, 1)
    t2 = ratio < 0.30
    print(f"  [{'✓' if t2 else '✗'}] Không phủ kín ảnh : "
          f"{ratio:.1%} tổng window  ({'OK' if t2 else 'THRESHOLD QUÁ THẤP!'})")
    if not t2:
        all_pass = False

    # Tiêu chí 3: Detection tập trung thành cụm (không rải đều)
    if total > 0:
        xs = [x for x,*_ in detections]
        ys = [d[1] for d in detections]
        std_x = np.std(xs) if len(xs) > 1 else 0
        std_y = np.std(ys) if len(ys) > 1 else 0
        clustered = (std_x < bw * 0.4) or (std_y < bh * 0.4)
        t3 = clustered or total < 20
        print(f"  [{'✓' if t3 else '?'}] Detection tập trung thành cụm")
        print(f"       std_x={std_x:.0f}px  std_y={std_y:.0f}px")

    print(f"\n  KẾT QUẢ: {'✅ PASS' if all_pass else '❌ FAIL'}")
    return all_pass


# ══════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════

def main():
    if len(sys.argv) < 2:
        print("\nCách dùng:")
        print("  python test_step06_sliding_knn.py <ảnh>")
        print("\nVí dụ:")
        print("  python test_step06_sliding_knn.py test_images/2cats.png")
        sys.exit(0)

    img_path = sys.argv[1]
    original = cv2.imread(img_path)
    if original is None:
        print(f"[ERROR] Không đọc được: {img_path}")
        sys.exit(1)

    os.makedirs("debug_output", exist_ok=True)
    img_name = os.path.splitext(os.path.basename(img_path))[0]

    base, _ = smart_resize(original, max_size=800)
    bh, bw  = base.shape[:2]

    print(f"\n{'═'*55}")
    print(f"  TEST BƯỚC 6 — SLIDING WINDOW + KNN (chưa NMS)")
    print(f"  Ảnh : {os.path.basename(img_path)}  ({bw}×{bh})")
    print(f"  Conf threshold : {CONF_THRESH}")
    print(f"  Scales : {SCALES}  |  Stride : {STRIDE}px")
    print(f"{'═'*55}")

    # Load model
    print(f"\n  [1] Load model {MODEL_PATH}...")
    X_train, y_train, k = load_model()
    print(f"  Train set: {len(X_train)} mẫu  |  k={k}")

    # Chạy pipeline
    print(f"\n  [2] Chạy Pyramid → Sliding Window → HOG → KNN...")
    print(f"  (Sẽ mất vài phút...)")
    t0 = time.time()
    detections = run_pyramid_sliding_knn(base, X_train, y_train, k,
                                          conf_thresh=CONF_THRESH)
    elapsed = time.time() - t0
    print(f"  Xong trong {elapsed:.1f}s")

    # Kiểm tra
    print(f"\n  [3] KIỂM TRA TIÊU CHÍ:")
    ok = check_detections(detections, img_path)

    # Lưu ảnh
    # 1. Tất cả raw detection trên ảnh gốc
    vis_raw = draw_raw_detections(base, detections)

    # Thêm thông tin lên góc ảnh
    n_dog = sum(1 for *_,l,_,_ in detections if l=="dog")
    n_cat = sum(1 for *_,l,_,_ in detections if l=="cat")
    cv2.putText(vis_raw,
                f"RAW: {len(detections)} bbox  "
                f"(dog={n_dog} cat={n_cat})  conf>={CONF_THRESH}",
                (8, bh-12), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255,255,0), 2)

    out1 = f"debug_output/step06_{img_name}_raw.jpg"
    cv2.imwrite(out1, vis_raw)

    # 2. Grid 4 scale
    grid = draw_scale_breakdown(base, detections)
    out2 = f"debug_output/step06_{img_name}_scales.jpg"
    cv2.imwrite(out2, grid)

    # Kết quả
    print(f"\n{'═'*55}")
    print(f"  KẾT QUẢ : {'✅ PASS' if ok else '❌ FAIL'}")
    print(f"{'─'*55}")
    print(f"  📁 {out1}")
    print(f"     → Tất cả raw bbox trên ảnh gốc")
    print(f"       (xanh=dog, đỏ=cat, bbox mờ=thấp, đậm=cao nhất)")
    print(f"  📁 {out2}")
    print(f"     → Grid 4 scale: thấy scale nào detect tốt nhất")
    print(f"{'─'*55}")
    print(f"  ⚠️  Đây là RAW detection — CHƯA qua NMS")
    print(f"      Bước 7 sẽ gộp các bbox chồng nhau → 1 bbox/vật thể")

    # Gợi ý nếu detection quá ít hoặc quá nhiều
    if len(detections) == 0:
        print(f"\n  ❌ Không có detection nào!")
        print(f"     Thử giảm CONF_THRESH từ {CONF_THRESH} xuống 0.6")
        print(f"     Đổi dòng: CONF_THRESH = 0.6")
    elif len(detections) > 500:
        print(f"\n  ⚠️  Quá nhiều detection ({len(detections)})")
        print(f"     Thử tăng CONF_THRESH từ {CONF_THRESH} lên 0.9")
        print(f"     Đổi dòng: CONF_THRESH = 0.9")
    else:
        print(f"\n  ✓ Số detection hợp lý ({len(detections)})")
        print(f"    Kiểm tra ảnh: cụm bbox có bao quanh đúng vật thể không?")

    print(f"{'═'*55}\n")


if __name__ == "__main__":
    main()