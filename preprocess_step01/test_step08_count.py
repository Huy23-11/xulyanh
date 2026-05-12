"""
test_step08_count.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Bước 8: Đếm kết quả cuối — End-to-end test

Chạy toàn bộ pipeline trên nhiều ảnh,
so sánh với ground truth, tính MAE + báo cáo.

Cách dùng:
  python test_step08_count.py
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
SCALES      = [1.0, 0.75, 0.5, 0.35, 0.25]
CONF_THRESH = 0.6
IOU_THRESH  = 0.3
COLORS      = {"dog": (0, 200, 0), "cat": (0, 0, 220)}

# ══════════════════════════════════════════════
#  GROUND TRUTH
#  Sửa dict này cho đúng với ảnh của bạn
# ══════════════════════════════════════════════
GROUND_TRUTH = {
    "2cats.png"      : {"dog": 0, "cat": 2},
    "1dog2cats.png"  : {"dog": 1, "cat": 2},
    "2dogs2cats.png" : {"dog": 2, "cat": 2},
    "3dogs1cat.png"  : {"dog": 3, "cat": 1},
    "3dogs2cats.png" : {"dog": 3, "cat": 2},
    "2dogs1cat.png"  : {"dog": 2, "cat": 1},
    "8dogs.png"      : {"dog": 8, "cat": 0},
}
TEST_DIR = "test_images"


# ══════════════════════════════════════════════
#  RESIZE + HOG + KNN + PYRAMID + NMS
# ══════════════════════════════════════════════

def resize_bilinear(image, new_h, new_w):
    old_h, old_w = image.shape[:2]
    is_color = (image.ndim == 3)
    row_src = np.clip((np.arange(new_h)+0.5)*(old_h/new_h)-0.5,0,old_h-1)
    col_src = np.clip((np.arange(new_w)+0.5)*(old_w/new_w)-0.5,0,old_w-1)
    r0=np.floor(row_src).astype(np.int32); c0=np.floor(col_src).astype(np.int32)
    r1=np.minimum(r0+1,old_h-1); c1=np.minimum(c0+1,old_w-1)
    dr=(row_src-r0).reshape(-1,1); dc=(col_src-c0).reshape(1,-1)
    img=image.astype(np.float64)
    if is_color: dr=dr[:,:,np.newaxis]; dc=dc[:,:,np.newaxis]
    Q11=img[r0[:,None],c0[None,:]]; Q21=img[r1[:,None],c0[None,:]]
    Q12=img[r0[:,None],c1[None,:]]; Q22=img[r1[:,None],c1[None,:]]
    return np.clip((1-dr)*(1-dc)*Q11+dr*(1-dc)*Q21+(1-dr)*dc*Q12+dr*dc*Q22,
                   0,255).astype(np.uint8)

def smart_resize(image, max_size=800):
    h,w=image.shape[:2]; ls=max(h,w)
    if ls<=max_size: return image
    s=max_size/ls
    return resize_bilinear(image,int(round(h*s)),int(round(w*s)))

N_BINS=9; CELL_SIZE=8; CPB=2
N_CELLS=WIN_SIZE//CELL_SIZE; N_BLOCKS=N_CELLS-CPB+1

def extract_hog(patch):
    def _g(i):
        if i.ndim==2: return i.astype(np.float64)
        return (0.299*i[:,:,2]+0.587*i[:,:,1]+0.114*i[:,:,0]).astype(np.float64)
    def _grad(g):
        h,w=g.shape; p=np.pad(g,1,mode='reflect')
        Gx=p[1:h+1,2:w+2]-p[1:h+1,0:w]; Gy=p[2:h+2,1:w+1]-p[0:h,1:w+1]
        mag=np.sqrt(Gx**2+Gy**2); ang=np.degrees(np.arctan2(np.abs(Gy),np.abs(Gx)))
        return mag,np.clip(np.where(Gx<0,180-ang,ang),0,179.9)
    def _cells(mag,ang):
        bw=180/N_BINS; ch=np.zeros((N_CELLS,N_CELLS,N_BINS))
        for cy in range(N_CELLS):
            for cx in range(N_CELLS):
                m=mag[cy*CELL_SIZE:(cy+1)*CELL_SIZE,cx*CELL_SIZE:(cx+1)*CELL_SIZE]
                a=ang[cy*CELL_SIZE:(cy+1)*CELL_SIZE,cx*CELL_SIZE:(cx+1)*CELL_SIZE]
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
                b=b/np.sqrt(np.dot(b,b)+eps**2); b=np.clip(b,0,0.2)
                b=b/np.sqrt(np.dot(b,b)+eps**2); feats.append(b)
        return np.concatenate(feats)
    p=resize_bilinear(patch,WIN_SIZE,WIN_SIZE)
    return _norm(_cells(*_grad(_g(p))))

def knn_predict(x,Xt,yt,k):
    d=np.sqrt(np.sum((Xt-x)**2,axis=1)); ki=np.argsort(d)[:k]
    w=1/(d[ki]+1e-6); v=np.zeros(len(CLASSES))
    for l,ww in zip(yt[ki],w): v[l]+=ww
    best=int(np.argmax(v)); return best,v[best]/v.sum()

def sliding_window(image,win_size=WIN_SIZE,stride=STRIDE):
    h,w=image.shape[:2]
    ys=list(range(0,h-win_size+1,stride)); xs=list(range(0,w-win_size+1,stride))
    if ys and ys[-1]!=h-win_size: ys.append(h-win_size)
    if xs and xs[-1]!=w-win_size: xs.append(w-win_size)
    for y in ys:
        for x in xs: yield x,y,image[y:y+win_size,x:x+win_size]

def get_raw_detections(base,Xt,yt,k,conf_thresh=CONF_THRESH):
    dets=[]; bh,bw=base.shape[:2]
    for scale in SCALES:
        nh=max(1,int(round(bh*scale))); nw=max(1,int(round(bw*scale)))
        if nh<WIN_SIZE or nw<WIN_SIZE: continue
        layer=resize_bilinear(base,nh,nw)
        for x,y,patch in sliding_window(layer,WIN_SIZE,STRIDE):
            feat=extract_hog(patch); pred,conf=knn_predict(feat,Xt,yt,k)
            if pred==2 or conf<conf_thresh: continue
            x0=int(round(x/scale)); y0=int(round(y/scale))
            w0=int(round(WIN_SIZE/scale)); h0=int(round(WIN_SIZE/scale))
            dets.append((x0,y0,w0,h0,CLASSES[pred],conf,scale))
    return dets

def nms(detections, iou_threshold=IOU_THRESH):
    """
    NMS đa tỉ lệ (multi-scale aware):
    Dùng min-area IoU để gộp bbox cùng vật thể dù khác kích thước.

    Sau khi greedy NMS, thêm bước MinDist để gộp các bbox
    của cùng 1 vật thể còn sót lại do khác scale quá nhiều.
    """
    if not detections:
        return []

    kept = []
    for cls in ["dog", "cat"]:
        cls_dets = sorted(
            [(x,y,w,h,l,c,s) for x,y,w,h,l,c,s in detections if l==cls],
            key=lambda d: d[5], reverse=True)
        if not cls_dets:
            continue

        # ── Greedy NMS với min-area IoU ──────────────────────────
        remaining = list(cls_dets)
        survivors = []

        while remaining:
            best = remaining[0]
            survivors.append(best)
            remaining.pop(0)

            bx,by,bw_b,bh_b = best[:4]
            to_rm = []
            for i,(ox,oy,ow,oh,*_) in enumerate(remaining):
                # Intersection
                ix = max(0, min(bx+bw_b, ox+ow) - max(bx, ox))
                iy = max(0, min(by+bh_b, oy+oh) - max(by, oy))
                inter = ix * iy
                # Dùng min-area: bbox nhỏ hơn nằm trong bbox lớn → merge
                min_area = min(bw_b*bh_b, ow*oh)
                iou = inter / min_area if min_area > 0 else 0.0
                if iou > iou_threshold:
                    to_rm.append(i)
            remaining = [d for i,d in enumerate(remaining) if i not in to_rm]

        # ── Gộp bbox gần nhau (MinDist post-process) ────────────
        # Hai bbox cùng class có tâm cách nhau < MIN_DIST → giữ bbox to hơn
        MIN_DIST = 150   # px — khoảng cách tối thiểu giữa 2 vật thể
        final = []
        used  = [False] * len(survivors)

        for i in range(len(survivors)):
            if used[i]: continue
            bx,by,bw_b,bh_b = survivors[i][:4]
            cx_i = bx + bw_b/2; cy_i = by + bh_b/2
            group = [survivors[i]]
            used[i] = True

            for j in range(i+1, len(survivors)):
                if used[j]: continue
                ox,oy,ow,oh = survivors[j][:4]
                cx_j = ox + ow/2; cy_j = oy + oh/2
                dist = ((cx_i-cx_j)**2 + (cy_i-cy_j)**2)**0.5
                if dist < MIN_DIST:
                    group.append(survivors[j])
                    used[j] = True

            # Giữ bbox có diện tích lớn nhất trong group
            best_in_group = max(group, key=lambda d: d[2]*d[3])
            final.append(best_in_group)

        kept.extend(final)

    return kept


# ══════════════════════════════════════════════
#  PIPELINE ĐẦY ĐỦ CHO 1 ẢNH
# ══════════════════════════════════════════════
def cluster_and_vote(detections, cluster_dist=200, min_cluster_size=1):
    """
    min_cluster_size: loại bỏ cluster có ít hơn N bbox
    → Lọc false positive đơn lẻ (tủ gỗ, áo, nền)
    Gom các bbox gần nhau thành cluster, bỏ phiếu đa số để xác định nhãn.

    Tại sao cần bước này?
    - Cùng 1 vật thể sinh ra nhiều bbox từ nhiều scale/window
    - Một số bbox bị nhãn sai (cat đọc thành dog và ngược lại)
    - Bỏ phiếu đa số trong cluster giúp sửa nhãn sai

    cluster_dist: khoảng cách tối đa giữa tâm 2 bbox
                  để xem là cùng 1 vật thể (~200px trên ảnh 800px)
    """
    if not detections:
        return []

    # Tính tâm mỗi bbox
    centers = [(x + w/2, y + h/2) for x,y,w,h,*_ in detections]

    used    = [False] * len(detections)
    clusters = []

    for i in range(len(detections)):
        if used[i]: continue
        cx_i, cy_i = centers[i]
        group = [i]
        used[i] = True

        for j in range(i+1, len(detections)):
            if used[j]: continue
            cx_j, cy_j = centers[j]
            dist = ((cx_i - cx_j)**2 + (cy_i - cy_j)**2) ** 0.5
            if dist < cluster_dist:
                group.append(j)
                used[j] = True

        clusters.append(group)

    # Với mỗi cluster: bỏ phiếu đa số → 1 đại diện
    results = []
    for group in clusters:
        if len(group) < min_cluster_size:
            continue
        group_dets = [detections[i] for i in group]

        # Đếm phiếu theo class (có trọng số confidence)
        votes = {"dog": 0.0, "cat": 0.0}
        for x,y,w,h,label,conf,*_ in group_dets:
            if label in votes:
                votes[label] += conf

        winner = max(votes, key=votes.get)

        # Đại diện = bbox có confidence cao nhất trong class thắng
        winner_dets = [(x,y,w,h,l,c,*r)
                       for x,y,w,h,l,c,*r in group_dets if l==winner]
        if not winner_dets:
            continue
        best = max(winner_dets, key=lambda d: d[5])

        # Đổi label thành nhãn thắng
        x,y,w,h,_,conf,*rest = best
        results.append((x, y, w, h, winner, conf, *rest))

    return results
def count_objects(image_path, Xt, yt, k):
    """
    Chạy toàn bộ pipeline, trả về:
      (n_dog, n_cat, final_detections, base_image, elapsed)
    """
    img = cv2.imread(image_path)
    if img is None:
        return None, None, [], None, 0

    t0   = time.time()
    base = smart_resize(img, max_size=800)
    raw  = get_raw_detections(base, Xt, yt, k, CONF_THRESH)
    kept = nms(raw, IOU_THRESH)

    final = cluster_and_vote(kept, cluster_dist=200, min_cluster_size=1)

    n_dog = sum(1 for *_,l,_,_ in final if l=="dog")
    n_cat = sum(1 for *_,l,_,_ in final if l=="cat")
    return n_dog, n_cat, final, base, time.time()-t0


# ══════════════════════════════════════════════
#  VISUALIZE KẾT QUẢ
# ══════════════════════════════════════════════

def draw_result(base, detections, pred_dog, pred_cat,
                gt_dog=None, gt_cat=None):
    """
    Vẽ bbox + nhãn lên ảnh.
    Góc trên trái: số đếm dự đoán vs ground truth.
    """
    vis = base.copy()

    for (x,y,w,h,label,conf,*_) in detections:
        color = COLORS[label]
        cv2.rectangle(vis,(x,y),(x+w,y+h),color,2)
        txt = f"{label} {conf:.0%}"
        (tw,th),_=cv2.getTextSize(txt,cv2.FONT_HERSHEY_SIMPLEX,0.55,2)
        cv2.rectangle(vis,(x,max(0,y-th-8)),(x+tw+4,y),color,-1)
        cv2.putText(vis,txt,(x+2,max(th,y-4)),
                    cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),2)

    # Thanh thông tin phía trên
    bar = np.zeros((50, vis.shape[1], 3), dtype=np.uint8)

    pred_str = f"PRED: dog={pred_dog}  cat={pred_cat}"
    cv2.putText(bar, pred_str, (8,22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,220,80), 2)

    if gt_dog is not None:
        dog_ok = "v" if pred_dog==gt_dog else "x"
        cat_ok = "v" if pred_cat==gt_cat else "x"
        gt_str = f"GT:   dog={gt_dog}[{dog_ok}]  cat={gt_cat}[{cat_ok}]"
        color  = (0,220,0) if pred_dog==gt_dog and pred_cat==gt_cat else (0,80,220)
        cv2.putText(bar, gt_str, (8,42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)

    return np.vstack([bar, vis])


def make_summary_image(results, out_path):
    """
    Tạo 1 ảnh tổng hợp tất cả kết quả để nhìn toàn cảnh.
    Mỗi ô = 1 ảnh test + số đếm + GT.
    """
    CELL_W, CELL_H = 320, 260
    COLS = 3
    n = len(results)
    rows = (n + COLS - 1) // COLS

    canvas = np.ones(
        (rows*(CELL_H+4)+40, COLS*(CELL_W+4), 3),
        dtype=np.uint8) * 25

    # Tiêu đề
    cv2.putText(canvas, "TONG KET — Pipeline Dog/Cat Counter",
                (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,220,80), 2)

    for i, r in enumerate(results):
        row_i = i // COLS
        col_i = i  % COLS
        x_off = col_i * (CELL_W + 4)
        y_off = row_i * (CELL_H + 4) + 40

        base   = r["base"]
        dets   = r["detections"]
        fname  = r["filename"]
        pd, pc = r["pred_dog"], r["pred_cat"]
        gd     = r.get("gt_dog")
        gc     = r.get("gt_cat")

        # Vẽ bbox lên ảnh
        vis = base.copy()
        for (x,y,w,h,label,conf,*_) in dets:
            cv2.rectangle(vis,(x,y),(x+w,y+h),COLORS[label],2)

        # Fit vào ô
        bh,bw = vis.shape[:2]
        fit_s = min(CELL_W/bw, (CELL_H-44)/bh)
        fw=max(1,int(bw*fit_s)); fh=max(1,int(bh*fit_s))
        small = resize_bilinear(vis, fh, fw)

        cell = np.zeros((CELL_H, CELL_W, 3), dtype=np.uint8)
        yo = 44; xo = (CELL_W-fw)//2
        cell[yo:yo+fh, xo:xo+fw] = small

        # Nhãn ô
        exact = (gd is not None and gd==pd and gc is not None and gc==pc)
        color = (0,200,0) if exact else (0,80,220)
        cv2.putText(cell, os.path.splitext(fname)[0],
                    (4,16),cv2.FONT_HERSHEY_SIMPLEX,0.42,(200,200,200),1)
        pred_txt = f"pred: dog={pd} cat={pc}"
        cv2.putText(cell, pred_txt,
                    (4,30),cv2.FONT_HERSHEY_SIMPLEX,0.42,(255,220,80),1)
        if gd is not None:
            gt_txt = f"GT:   dog={gd} cat={gc}  {'OK' if exact else 'FAIL'}"
            cv2.putText(cell, gt_txt,
                        (4,43),cv2.FONT_HERSHEY_SIMPLEX,0.42,color,1)
        cv2.rectangle(cell,(0,0),(CELL_W-1,CELL_H-1),color,2)

        canvas[y_off:y_off+CELL_H, x_off:x_off+CELL_W] = cell

    cv2.imwrite(out_path, canvas)


# ══════════════════════════════════════════════
#  TÍNH METRICS ĐẾM
# ══════════════════════════════════════════════

def compute_count_metrics(results):
    """
    Tính các metric cho bài toán đếm:

    MAE (Mean Absolute Error):
        MAE = mean(|pred - gt|)
        Đo sai lệch trung bình số lượng.
        MAE=0: đếm chính xác hoàn toàn
        MAE=1: trung bình sai 1 con/ảnh

    Exact Match Rate:
        Tỉ lệ ảnh đếm ĐÚNG HOÀN TOÀN cả dog lẫn cat.

    Per-class accuracy:
        Tỉ lệ ảnh đếm đúng số dog / đúng số cat.
    """
    has_gt = [r for r in results if r.get("gt_dog") is not None]
    if not has_gt:
        print("  Không có ground truth để tính metrics")
        return

    n = len(has_gt)
    mae_dog  = sum(abs(r["pred_dog"]-r["gt_dog"]) for r in has_gt) / n
    mae_cat  = sum(abs(r["pred_cat"]-r["gt_cat"]) for r in has_gt) / n
    mae_total= (mae_dog + mae_cat) / 2

    exact = sum(1 for r in has_gt
                if r["pred_dog"]==r["gt_dog"]
                and r["pred_cat"]==r["gt_cat"])
    dog_exact = sum(1 for r in has_gt if r["pred_dog"]==r["gt_dog"])
    cat_exact = sum(1 for r in has_gt if r["pred_cat"]==r["gt_cat"])

    print(f"\n  {'─'*50}")
    print(f"  METRICS TỔNG KẾT  ({n} ảnh có ground truth)")
    print(f"  {'─'*50}")
    print(f"  MAE dog          : {mae_dog:.2f}  "
          f"(sai lệch TB {mae_dog:.1f} con/ảnh)")
    print(f"  MAE cat          : {mae_cat:.2f}")
    print(f"  MAE trung bình   : {mae_total:.2f}")
    print(f"  {'─'*50}")
    print(f"  Đúng số dog      : {dog_exact}/{n}  "
          f"({dog_exact/n*100:.0f}%)")
    print(f"  Đúng số cat      : {cat_exact}/{n}  "
          f"({cat_exact/n*100:.0f}%)")
    print(f"  Exact match      : {exact}/{n}  "
          f"({exact/n*100:.0f}%)  ← đúng cả dog lẫn cat")
    print(f"  {'─'*50}")

    # Nhận xét tự động
    if mae_total <= 0.5:
        print(f"  ✅ MAE = {mae_total:.2f} — Rất tốt!")
    elif mae_total <= 1.0:
        print(f"  ✓  MAE = {mae_total:.2f} — Chấp nhận được")
    else:
        print(f"  ⚠️  MAE = {mae_total:.2f} — Cần cải thiện")
        print(f"     Gợi ý: tăng ảnh train, điều chỉnh CONF_THRESH")

    return {
        "mae_dog": mae_dog,
        "mae_cat": mae_cat,
        "mae_total": mae_total,
        "exact_rate": exact/n,
    }


# ══════════════════════════════════════════════
#  IN BẢNG KẾT QUẢ
# ══════════════════════════════════════════════

def print_result_table(results):
    W = 58
    print(f"\n  {'─'*W}")
    print(f"  {'Ảnh':<22} {'Pred':^14} {'GT':^14} {'Đúng':^6}")
    print(f"  {'─'*W}")

    for r in results:
        fname  = r["filename"][:20]
        pd,pc  = r["pred_dog"], r["pred_cat"]
        pred   = f"dog={pd} cat={pc}"
        gd     = r.get("gt_dog")
        gc     = r.get("gt_cat")

        if gd is not None:
            gt    = f"dog={gd} cat={gc}"
            exact = "✓" if pd==gd and pc==gc else "✗"
            # Chi tiết nếu sai
            note  = ""
            if pd != gd: note += f"dog:{pd}≠{gd} "
            if pc != gc: note += f"cat:{pc}≠{gc}"
        else:
            gt, exact, note = "—", "—", ""

        print(f"  {fname:<22} {pred:^14} {gt:^14} {exact:^6} {note}")

    print(f"  {'─'*W}")


# ══════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════

def main():
    os.makedirs("debug_output", exist_ok=True)
    os.makedirs("debug_output/results", exist_ok=True)

    print(f"\n{'='*58}")
    print(f"  TEST BƯỚC 8 — ĐẾM KẾT QUẢ CUỐI (End-to-end)")
    print(f"  CONF_THRESH={CONF_THRESH}  |  IoU={IOU_THRESH}")
    print(f"{'='*58}")

    # Load model
    if not os.path.exists(MODEL_PATH):
        print(f"\n[ERROR] Không tìm thấy {MODEL_PATH}")
        print("  Chạy test_step05_knn.py trước!")
        sys.exit(1)
    with open(MODEL_PATH,'rb') as f: d=pickle.load(f)
    Xt,yt,k = d['X_train'],d['y_train'],d['k']
    print(f"\n  Model: {len(Xt)} mẫu train  |  k={k}")

    # Tìm ảnh test
    if not os.path.exists(TEST_DIR):
        print(f"\n[ERROR] Không tìm thấy thư mục '{TEST_DIR}'")
        sys.exit(1)

    test_files = sorted([
        f for f in os.listdir(TEST_DIR)
        if f.lower().endswith(('.jpg','.jpeg','.png'))
    ])
    if not test_files:
        print(f"\n[ERROR] Không có ảnh nào trong {TEST_DIR}/")
        sys.exit(1)

    print(f"  Tìm thấy {len(test_files)} ảnh test\n")

    # Chạy pipeline từng ảnh
    results = []
    total_time = 0

    for fname in test_files:
        fpath = os.path.join(TEST_DIR, fname)
        print(f"  [{fname}]", end=" ", flush=True)

        n_dog, n_cat, dets, base, elapsed = count_objects(fpath, Xt, yt, k)
        total_time += elapsed

        if n_dog is None:
            print("  SKIP (không đọc được ảnh)")
            continue

        gt    = GROUND_TRUTH.get(fname, {})
        gt_dog = gt.get("dog")
        gt_cat = gt.get("cat")

        r = {
            "filename"   : fname,
            "pred_dog"   : n_dog,
            "pred_cat"   : n_cat,
            "gt_dog"     : gt_dog,
            "gt_cat"     : gt_cat,
            "detections" : dets,
            "base"       : base,
            "elapsed"    : elapsed,
        }
        results.append(r)

        # In nhanh
        gt_str = ""
        if gt_dog is not None:
            ok = "✓" if n_dog==gt_dog and n_cat==gt_cat else "✗"
            gt_str = f" | GT dog={gt_dog} cat={gt_cat} [{ok}]"
        print(f"dog={n_dog} cat={n_cat}  ({elapsed:.1f}s){gt_str}")

        # Lưu ảnh kết quả từng ảnh
        vis = draw_result(base, dets, n_dog, n_cat, gt_dog, gt_cat)
        out = os.path.join("debug_output","results",
                           f"result_{os.path.splitext(fname)[0]}.jpg")
        cv2.imwrite(out, vis)

    # Bảng tổng kết
    print_result_table(results)

    # Metrics
    metrics = compute_count_metrics(results)

    # Ảnh tổng hợp
    summary_path = "debug_output/step08_summary.jpg"
    make_summary_image(results, summary_path)

    # Thời gian
    print(f"\n  Tổng thời gian : {total_time:.1f}s")
    print(f"  TB mỗi ảnh    : {total_time/max(len(results),1):.1f}s")

    print(f"\n{'='*58}")
    print(f"  📁 debug_output/results/result_*.jpg")
    print(f"     → Kết quả từng ảnh có vẽ bbox + GT")
    print(f"  📁 debug_output/step08_summary.jpg")
    print(f"     → Tổng hợp tất cả ảnh trên 1 grid")
    print(f"{'='*58}\n")


if __name__ == "__main__":
    main()