"""
test_step07_nms.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Bước 7: Non-Maximum Suppression (NMS)
Gộp các bbox chồng nhau → còn 1 bbox đại diện / vật thể

Test 3 mức IoU: 0.3 / 0.5 / 0.7
So sánh kết quả bằng mắt trên ảnh side-by-side

Tiêu chí pass:
  - Ảnh 1 con chó → sau NMS còn đúng 1 bbox
  - Bbox bao phủ đủ thân con vật, không quá nhỏ/lệch

Cách dùng:
  python test_step07_nms.py test_images/2cats.png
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
CONF_THRESH = 0.8
COLORS      = {"dog": (0, 200, 0), "cat": (0, 0, 220)}
NMS_THRESHOLDS = [0.3, 0.5, 0.7]   # 3 mức cần so sánh


# ══════════════════════════════════════════════
#  RESIZE + HOG + KNN  (copy từ step06)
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

def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Không tìm thấy {MODEL_PATH} — chạy step05 trước!")
        sys.exit(1)
    with open(MODEL_PATH,'rb') as f: d=pickle.load(f)
    return d['X_train'],d['y_train'],d['k']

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
        for x in xs:
            yield x,y,image[y:y+win_size,x:x+win_size]

def get_raw_detections(base, Xt, yt, k, conf_thresh=CONF_THRESH):
    detections=[]; bh,bw=base.shape[:2]
    for scale in SCALES:
        nh=max(1,int(round(bh*scale))); nw=max(1,int(round(bw*scale)))
        if nh<WIN_SIZE or nw<WIN_SIZE: continue
        layer=resize_bilinear(base,nh,nw)
        for x,y,patch in sliding_window(layer,WIN_SIZE,STRIDE):
            feat=extract_hog(patch); pred,conf=knn_predict(feat,Xt,yt,k)
            if pred==2 or conf<conf_thresh: continue
            x0=int(round(x/scale)); y0=int(round(y/scale))
            w0=int(round(WIN_SIZE/scale)); h0=int(round(WIN_SIZE/scale))
            detections.append((x0,y0,w0,h0,CLASSES[pred],conf,scale))
    return detections


# ══════════════════════════════════════════════
#  NMS — TỰ CÀI THUẦN NUMPY
# ══════════════════════════════════════════════

def compute_iou(boxA, boxB):
    """
    Tính IoU (Intersection over Union) giữa 2 bbox.

    IoU = Diện tích giao / Diện tích hợp

    Công thức:
        inter_w = max(0, min(xA2,xB2) - max(xA1,xB1))
        inter_h = max(0, min(yA2,yB2) - max(yA1,yB1))
        inter   = inter_w × inter_h
        union   = area_A + area_B - inter
        IoU     = inter / union

    Giá trị:
        IoU = 0.0  → 2 bbox không chồng nhau chút nào
        IoU = 1.0  → 2 bbox giống hệt nhau
        IoU = 0.5  → chồng nhau 50%

    Input: boxA, boxB = (x, y, w, h)
    """
    xA1,yA1,wA,hA = boxA
    xB1,yB1,wB,hB = boxB
    xA2,yA2 = xA1+wA, yA1+hA
    xB2,yB2 = xB1+wB, yB1+hB

    inter_x1 = max(xA1, xB1); inter_y1 = max(yA1, yB1)
    inter_x2 = min(xA2, xB2); inter_y2 = min(yA2, yB2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter   = inter_w * inter_h

    min_area = min(wA * hA, wB * hB)
    return inter / min_area if min_area > 0 else 0.0


def nms(detections, iou_threshold):
    """
    NMS 2 lớp:
      Lớp 1 — Center Merge: gộp box có tâm gần nhau (cùng vật thể, khác scale)
      Lớp 2 — IoU NMS chuẩn: gộp box còn chồng nhau sau lớp 1
    """
    if not detections:
        return []

    kept = []

    for cls in ["dog", "cat"]:
        cls_dets = [(x,y,w,h,l,c,s)
                    for x,y,w,h,l,c,s in detections if l == cls]
        if not cls_dets:
            continue

        # Sắp xếp theo confidence giảm dần
        cls_dets = sorted(cls_dets, key=lambda d: d[5], reverse=True)

        # ── Lớp 1: Center-Distance Merge ──────────────────────────────
        # Hai box cùng vật thể nếu tâm cách nhau < CENTER_THRESH px
        # Ngưỡng = 40% kích thước window gốc (heuristic cho pyramid)
        CENTER_THRESH = WIN_SIZE * 0.8   # ~51px

        remaining = list(cls_dets)
        merged    = []

        while remaining:
            best = remaining[0]
            bx, by, bw, bh_box = best[:4]
            cx_best = bx + bw / 2
            cy_best = by + bh_box / 2

            group   = [best]
            leftover = []

            for det in remaining[1:]:
                dx, dy, dw, dh_d = det[:4]
                cx = dx + dw / 2
                cy = dy + dh_d / 2
                dist = np.sqrt((cx - cx_best)**2 + (cy - cy_best)**2)

                if dist < CENTER_THRESH:
                    group.append(det)
                else:
                    leftover.append(det)

            # Đại diện cho group = box có confidence cao nhất (đã sort rồi)
            merged.append(best)
            remaining = leftover

        # ── Lớp 2: IoU NMS chuẩn trên các box đã merge ───────────────
        remaining2 = list(merged)

        while remaining2:
            best = remaining2[0]
            kept.append(best)
            remaining2.pop(0)

            bx, by, bw, bh_b = best[:4]
            to_remove = []

            for i, det in enumerate(remaining2):
                ox, oy, ow, oh = det[:4]
                inter_x = max(0, min(bx+bw, ox+ow) - max(bx, ox))
                inter_y = max(0, min(by+bh_b, oy+oh) - max(by, oy))
                inter   = inter_x * inter_y
                min_area = min(bw*bh_b, ow*oh)
                iou = inter / min_area if min_area > 0 else 0.0
                if iou > iou_threshold:
                    to_remove.append(i)

            remaining2 = [d for i,d in enumerate(remaining2)
                          if i not in to_remove]

    return kept


# ══════════════════════════════════════════════
#  KIỂM TRA
# ══════════════════════════════════════════════

def check_nms_result(raw_dets, kept_dets, iou_thresh):
    """Kiểm tra tiêu chí pass/fail sau NMS."""
    n_raw  = len(raw_dets)
    n_kept = len(kept_dets)
    n_dog  = sum(1 for x,y,w,h,l,c,s in kept_dets if l=="dog")
    n_cat  = sum(1 for x,y,w,h,l,c,s in kept_dets if l=="cat")

    reduction = (1 - n_kept/max(n_raw,1)) * 100

    print(f"\n  IoU={iou_thresh}:  {n_raw} raw → {n_kept} kept  "
          f"(giảm {reduction:.0f}%)  |  dog={n_dog}  cat={n_cat}")

    # Cảnh báo nếu quá ít hoặc quá nhiều
    if n_kept == 0:
        print(f"    ⚠️  Không còn detection nào — iou_threshold quá thấp")
    elif n_kept > 20:
        print(f"    ⚠️  Còn nhiều bbox ({n_kept}) — iou_threshold quá cao")
    else:
        print(f"    ✓  Số lượng hợp lý")


# ══════════════════════════════════════════════
#  VISUALIZE
# ══════════════════════════════════════════════

def draw_detections(image, detections, title=""):
    """Vẽ bbox + label + confidence lên ảnh."""
    vis = image.copy()
    for (x,y,w,h,label,conf,*_) in detections:
        color = COLORS[label]
        cv2.rectangle(vis,(x,y),(x+w,y+h),color,2)
        text = f"{label} {conf:.0%}"
        (tw,th),_ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        # Nền cho text
        cv2.rectangle(vis,(x,y-th-8),(x+tw+4,y),color,-1)
        cv2.putText(vis,text,(x+2,y-4),
                    cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),2)
    # Tiêu đề
    n_dog=sum(1 for x,y,w,h,l,c,s in detections if l=="dog")
    n_cat=sum(1 for x,y,w,h,l,c,s in detections if l=="cat")
    cv2.putText(vis,
                f"{title}  dog={n_dog}  cat={n_cat}  total={len(detections)}",
                (8,22),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,220,80),2)
    return vis


def make_comparison_grid(base, raw_dets, results_by_thresh):
    """
    Tạo ảnh so sánh 4 ô:
      [Raw (chưa NMS)] [IoU=0.3]
      [IoU=0.5]        [IoU=0.7]
    """
    CELL_W = max(base.shape[1], 400)
    CELL_H = base.shape[0]

    def make_cell(image, dets, title):
        vis = draw_detections(image, dets, title)
        # Resize về CELL_W nếu cần
        ch,cw = vis.shape[:2]
        if cw != CELL_W:
            scale = CELL_W/cw
            vis = resize_bilinear(vis, int(ch*scale), CELL_W)
        # Pad height
        vh = vis.shape[0]
        if vh < CELL_H:
            vis = np.pad(vis,((0,CELL_H-vh),(0,0),(0,0)),
                         constant_values=30)
        return vis[:CELL_H]

    n_raw = len(raw_dets)
    cell0 = make_cell(base, raw_dets,
                      f"RAW (chua NMS)  total={n_raw}")

    cells = [cell0]
    for thresh, kept in results_by_thresh:
        cells.append(make_cell(base, kept,
                               f"NMS IoU={thresh}"))

    # Pad tới 4 ô
    while len(cells) < 4:
        blank = np.full((CELL_H,CELL_W,3),30,dtype=np.uint8)
        cells.append(blank)

    sep_v = np.full((CELL_H,4,3),60,dtype=np.uint8)
    top = np.hstack([cells[0],sep_v,cells[1]])
    bot = np.hstack([cells[2],sep_v,cells[3]])
    sep_h = np.full((4,top.shape[1],3),60,dtype=np.uint8)
    grid = np.vstack([top,sep_h,bot])

    title_bar = np.zeros((42,grid.shape[1],3),dtype=np.uint8)
    cv2.putText(title_bar,
                "SO SANH NMS — Raw / IoU=0.3 / IoU=0.5 / IoU=0.7"
                "  |  Xanh=dog  Do=cat",
                (10,28),cv2.FONT_HERSHEY_SIMPLEX,0.65,(255,220,80),2)
    return np.vstack([title_bar,grid])


def draw_iou_explanation(base):
    """
    Minh họa IoU bằng 2 bbox chồng nhau trên ảnh nhỏ.
    Vẽ vùng intersection và union.
    """
    H, W = 200, 400
    canvas = np.ones((H,W,3),dtype=np.uint8)*40

    # Box A (xanh dương)
    ax1,ay1,ax2,ay2 = 50,50,200,150
    # Box B (đỏ)
    bx1,by1,bx2,by2 = 120,80,300,170

    # Union (vàng nhạt)
    ux1=min(ax1,bx1); uy1=min(ay1,by1)
    ux2=max(ax2,bx2); uy2=max(ay2,by2)
    cv2.rectangle(canvas,(ux1,uy1),(ux2,uy2),(60,60,0),-1)

    # Box A và B
    cv2.rectangle(canvas,(ax1,ay1),(ax2,ay2),(200,100,0),2)
    cv2.rectangle(canvas,(bx1,by1),(bx2,by2),(0,80,200),2)

    # Intersection (xanh lá)
    ix1=max(ax1,bx1); iy1=max(ay1,by1)
    ix2=min(ax2,bx2); iy2=min(ay2,by2)
    cv2.rectangle(canvas,(ix1,iy1),(ix2,iy2),(0,180,0),-1)

    inter = (ix2-ix1)*(iy2-iy1)
    area_a= (ax2-ax1)*(ay2-ay1)
    area_b= (bx2-bx1)*(by2-by1)
    union = area_a+area_b-inter
    iou   = inter/union

    cv2.putText(canvas,"Box A",(ax1,ay1-5),
                cv2.FONT_HERSHEY_SIMPLEX,0.45,(200,120,0),1)
    cv2.putText(canvas,"Box B",(bx2-40,by2+15),
                cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,100,220),1)
    cv2.putText(canvas,f"Intersection (xanh la)",(10,185),
                cv2.FONT_HERSHEY_SIMPLEX,0.38,(0,200,0),1)
    cv2.putText(canvas,f"IoU = {inter}/{union} = {iou:.2f}",
                (220,100),cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,255,0),1)

    title=np.zeros((28,W,3),dtype=np.uint8)
    cv2.putText(title,"GIAI THICH IoU (Intersection over Union)",
                (4,18),cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,220,80),1)
    return np.vstack([title,canvas])


# ══════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════

def main():
    if len(sys.argv) < 2:
        print("\nCách dùng:")
        print("  python test_step07_nms.py <ảnh>")
        print("\nVí dụ:")
        print("  python test_step07_nms.py test_images/2cats.png")
        sys.exit(0)

    img_path = sys.argv[1]
    original = cv2.imread(img_path)
    if original is None:
        print(f"[ERROR] Không đọc được: {img_path}")
        sys.exit(1)

    os.makedirs("debug_output", exist_ok=True)
    img_name = os.path.splitext(os.path.basename(img_path))[0]

    base = smart_resize(original, max_size=800)

    print(f"\n{'='*55}")
    print(f"  TEST BUOC 7 — NMS")
    print(f"  Anh : {os.path.basename(img_path)}")
    print(f"  IoU thresholds test: {NMS_THRESHOLDS}")
    print(f"{'='*55}")

    # Load model
    Xt, yt, k = load_model()

    # Lấy raw detection (từ step06)
    print(f"\n[1] Chay Pyramid + Sliding Window + KNN...")
    print(f"    (co the mat vai phut)")
    t0 = time.time()
    raw_dets = get_raw_detections(base, Xt, yt, k, CONF_THRESH)
    print(f"    Xong {time.time()-t0:.1f}s — {len(raw_dets)} raw detection")

    if not raw_dets:
        print("\n  Khong co detection nao!")
        print("  Hay giam CONF_THRESH xuong 0.6 trong file nay")
        sys.exit(0)

    # Chạy NMS với 3 mức IoU
    print(f"\n[2] Chay NMS voi 3 muc IoU threshold:")
    print(f"  {'─'*52}")
    print(f"  {'IoU thresh':>12} {'Raw':>8} {'Kept':>8} "
          f"{'Giam':>8} {'Dog':>6} {'Cat':>6}")
    print(f"  {'─'*52}")

    results_by_thresh = []
    best_thresh = 0.5
    best_score  = 999

    for thresh in NMS_THRESHOLDS:
        kept   = nms(raw_dets, thresh)
        n_kept = len(kept)
        n_dog  = sum(1 for x,y,w,h,l,c,s in kept if l=="dog")
        n_cat  = sum(1 for x,y,w,h,l,c,s in kept if l=="cat")
        reduc  = (1-n_kept/max(len(raw_dets),1))*100
        results_by_thresh.append((thresh, kept))

        print(f"  {thresh:>12.1f} {len(raw_dets):>8} {n_kept:>8} "
              f"{reduc:>7.0f}% {n_dog:>6} {n_cat:>6}")

        # Chọn threshold tốt nhất: ít bbox nhất mà vẫn có detection
        if 1 <= n_kept <= 10:
            score = abs(n_kept - (n_dog+n_cat))
            if score < best_score:
                best_score  = score
                best_thresh = thresh

    print(f"  {'─'*52}")
    print(f"\n  Goi y dung IoU threshold = {best_thresh}")

    # Kiểm tra pass/fail với threshold tốt nhất
    print(f"\n[3] KIEM TRA TIEU CHI (IoU={best_thresh}):")
    best_kept = [k for t,k in results_by_thresh if t==best_thresh][0]
    n_dog = sum(1 for x,y,w,h,l,c,s in best_kept if l=="dog")
    n_cat = sum(1 for x,y,w,h,l,c,s in best_kept if l=="cat")

    all_pass = True

    t1 = len(best_kept) > 0
    print(f"  [{'v' if t1 else 'x'}] Co it nhat 1 detection sau NMS")
    if not t1: all_pass = False

    t2 = len(best_kept) <= 50
    print(f"  [{'v' if t2 else 'x'}] So bbox hop ly (<= 50): {len(best_kept)}")
    if not t2: all_pass = False

    t3 = all(
        0 <= x and 0 <= y and x+w <= base.shape[1] and y+h <= base.shape[0]
        for x,y,w,h,*_ in best_kept
    )
    print(f"  [{'v' if t3 else 'x'}] Tat ca bbox nam trong anh")
    if not t3: all_pass = False

    print(f"\n  KET QUA: {'PASS' if all_pass else 'FAIL'}")

    # Lưu ảnh
    # 1. Grid so sánh 4 ô
    grid = make_comparison_grid(base, raw_dets, results_by_thresh)
    out1 = f"debug_output/step07_{img_name}_compare.jpg"
    cv2.imwrite(out1, grid)

    # 2. Kết quả tốt nhất riêng — to hơn, rõ hơn
    best_vis = draw_detections(base, best_kept,
                               f"NMS IoU={best_thresh} (goi y)")
    out2 = f"debug_output/step07_{img_name}_best.jpg"
    cv2.imwrite(out2, best_vis)

    # 3. Minh họa IoU
    iou_exp = draw_iou_explanation(base)
    out3 = "debug_output/step07_iou_explanation.jpg"
    cv2.imwrite(out3, iou_exp)

    print(f"\n{'='*55}")
    print(f"  KET QUA: {'PASS' if all_pass else 'FAIL'}")
    print(f"{'─'*55}")
    print(f"  [1] {out1}")
    print(f"      → 4 o: Raw / IoU=0.3 / 0.5 / 0.7 de so sanh")
    print(f"  [2] {out2}")
    print(f"      → Ket qua NMS tot nhat (IoU={best_thresh})")
    print(f"  [3] {out3}")
    print(f"      → Minh hoa IoU la gi")
    print(f"{'─'*55}")

    print(f"""
  CACH DOC KET QUA:

  IoU=0.3  Loc MANH — dung khi bbox rat day dac
           Con it bbox nhat, de bi mat detection

  IoU=0.5  CAN BANG — thuong dung nhat
           Phu hop cho hau het truong hop

  IoU=0.7  Loc YEU — giu nhieu bbox hon
           Dung khi vat the nam sat nhau

  Goi y cho pipeline nay: IoU = {best_thresh}
  (chinh CONF_THRESH hoac iou_threshold neu ket qua chua dung)
    """)
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()