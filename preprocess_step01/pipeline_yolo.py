"""
pipeline_yolo.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Hybrid Pipeline: YOLO detection + HOG+KNN classification

Thay thế: Sliding Window + NMS
Giữ lại : HOG extraction + KNN classify + Count

Cách dùng:
  python pipeline_yolo.py                    # chạy toàn bộ test
  python pipeline_yolo.py --compare          # so sánh vs HOG+KNN
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import numpy as np
import cv2
import os
import sys
import pickle
import time
from ultralytics import YOLO

MODEL_PATH  = "knn_model.pkl"
CLASSES     = ["dog", "cat", "other"]
WIN_SIZE    = 64
TEST_DIR    = "test_images"
COLORS      = {"dog": (0, 200, 0), "cat": (0, 0, 220)}

# COCO class IDs của dog và cat
COCO_DOG = 16
COCO_CAT = 15

GROUND_TRUTH = {
    "2cats.png"      : {"dog": 0, "cat": 2},
    "1dog2cats.png"  : {"dog": 1, "cat": 2},
    "2dogs2cats.png" : {"dog": 2, "cat": 2},
    "3dogs1cat.png"  : {"dog": 3, "cat": 1},
    "3dogs2cats.png" : {"dog": 3, "cat": 2},
    "2dogs1cat.png"  : {"dog": 2, "cat": 1},
    "8dogs.png"      : {"dog": 8, "cat": 0},
}


# ══════════════════════════════════════════════
#  HOG + KNN (dùng lại từ pipeline cũ)
# ══════════════════════════════════════════════

N_BINS=9; CELL_SIZE=8; CPB=2
N_CELLS=WIN_SIZE//CELL_SIZE; N_BLOCKS=N_CELLS-CPB+1

def resize_bilinear(image, new_h, new_w):
    old_h,old_w=image.shape[:2]; ic=(image.ndim==3)
    rs=np.clip((np.arange(new_h)+.5)*(old_h/new_h)-.5,0,old_h-1)
    cs=np.clip((np.arange(new_w)+.5)*(old_w/new_w)-.5,0,old_w-1)
    r0=np.floor(rs).astype(int); c0=np.floor(cs).astype(int)
    r1=np.minimum(r0+1,old_h-1); c1=np.minimum(c0+1,old_w-1)
    dr=(rs-r0).reshape(-1,1); dc=(cs-c0).reshape(1,-1)
    img=image.astype(np.float64)
    if ic: dr=dr[:,:,None]; dc=dc[:,:,None]
    Q11=img[r0[:,None],c0[None,:]]; Q21=img[r1[:,None],c0[None,:]]
    Q12=img[r0[:,None],c1[None,:]]; Q22=img[r1[:,None],c1[None,:]]
    return np.clip((1-dr)*(1-dc)*Q11+dr*(1-dc)*Q21+(1-dr)*dc*Q12+dr*dc*Q22,
                   0,255).astype(np.uint8)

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

def knn_predict(x, Xt, yt, k):
    d=np.sqrt(np.sum((Xt-x)**2,axis=1)); ki=np.argsort(d)[:k]
    w=1/(d[ki]+1e-6); v=np.zeros(len(CLASSES))
    for l,ww in zip(yt[ki],w): v[l]+=ww
    best=int(np.argmax(v)); return best, v[best]/v.sum()


# ══════════════════════════════════════════════
#  BƯỚC MỚI: YOLO DETECTION
# ══════════════════════════════════════════════

def yolo_detect(image_bgr, yolo_model, conf=0.5):
    """
    Dùng YOLO tìm vị trí chó/mèo trong ảnh.
    Trả về list (x, y, w, h, coco_class, confidence)
    chỉ giữ lại class dog (16) và cat (15).
    """
    results = yolo_model(image_bgr, verbose=False,conf=0.5, iou=0.5)[0]
    detections = []

    for box in results.boxes:
        cls_id = int(box.cls[0])
        if cls_id not in (COCO_DOG, COCO_CAT):
            continue   # bỏ qua các class khác

        conf_val = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        w = x2 - x1; h = y2 - y1
        detections.append((x1, y1, w, h, cls_id, conf_val))

    return detections


# ══════════════════════════════════════════════
#  PIPELINE HYBRID
# ══════════════════════════════════════════════
def simple_nms(dets, iou_thresh=0.5):
    """Loại bbox trùng nhau cùng class sau khi YOLO+HOG+KNN."""
    if not dets: return []
    kept = []
    for cls in ["dog", "cat"]:
        cls_dets = sorted([(x,y,w,h,l,c) for x,y,w,h,l,c in dets if l==cls],
                          key=lambda d: d[5], reverse=True)
        remaining = list(cls_dets)
        while remaining:
            best = remaining[0]; kept.append(best); remaining.pop(0)
            bx,by,bw,bh = best[:4]; rm=[]
            for i,(ox,oy,ow,oh,*_) in enumerate(remaining):
                ix=max(0,min(bx+bw,ox+ow)-max(bx,ox))
                iy=max(0,min(by+bh,oy+oh)-max(by,oy))
                inter=ix*iy; min_a=min(bw*bh,ow*oh)
                if min_a>0 and inter/min_a>iou_thresh: rm.append(i)
            remaining=[d for i,d in enumerate(remaining) if i not in rm]
    return kept

def run_hybrid(image_path, yolo_model, knn_data,
               use_hog_knn=True):
    """
    Hybrid pipeline:
      YOLO → bbox → crop → HOG+KNN → count

    use_hog_knn=True : dùng HOG+KNN để phân loại lại bbox của YOLO
    use_hog_knn=False: dùng luôn nhãn của YOLO (nhanh hơn)
    """
    image = cv2.imread(image_path)
    if image is None:
        return None, 0, 0, []

    t0 = time.time()
    Xt, yt, k = knn_data

    # Bước 1: YOLO tìm vị trí
    yolo_dets = yolo_detect(image, yolo_model, conf=0.3)

    if not yolo_dets:
        return image, 0, 0, []

    # Bước 2: Với mỗi bbox, phân loại bằng HOG+KNN
    final_dets = []
    for (x, y, w, h, coco_cls, yolo_conf) in yolo_dets:
        # Đảm bảo bbox trong ảnh
        ih, iw = image.shape[:2]
        x1 = max(0, x); y1 = max(0, y)
        x2 = min(iw, x+w); y2 = min(ih, y+h)
        if x2 <= x1 or y2 <= y1:
            continue

        crop = image[y1:y2, x1:x2]

        YOLO_TRUST = 0.6

        # Nhãn YOLO là cơ sở
        yolo_label = "dog" if coco_cls == COCO_DOG else "cat"

        if use_hog_knn and yolo_conf < YOLO_TRUST:
            # YOLO không chắc → hỏi HOG+KNN
            feat = extract_hog(crop)
            pred, hog_conf = knn_predict(feat, Xt, yt, k)
            hog_label = CLASSES[pred]

            # HOG+KNN chỉ được XÁC NHẬN nhãn YOLO, không được override
            # Logic: nếu HOG+KNN đồng ý → dùng HOG+KNN conf
            #        nếu HOG+KNN không đồng ý → vẫn tin YOLO
            if hog_label == yolo_label:
                label = hog_label
                conf  = (yolo_conf + hog_conf) / 2   # trung bình 2 nguồn
            elif hog_label == "other":
                label = yolo_label   # HOG+KNN không chắc → tin YOLO
                conf  = yolo_conf
            else:
                # HOG+KNN nói khác YOLO → tin YOLO (YOLO tốt hơn HOG+KNN)
                label = yolo_label
                conf  = yolo_conf
        else:
            label = yolo_label
            conf  = yolo_conf

        final_dets.append((x1, y1, x2-x1, y2-y1, label, conf))
    final_dets = simple_nms(final_dets, iou_thresh=0.5)
    
    n_dog = sum(1 for *_,l,_ in final_dets if l=="dog")
    n_cat = sum(1 for *_,l,_ in final_dets if l=="cat")

    return image, n_dog, n_cat, final_dets


# ══════════════════════════════════════════════
#  VISUALIZE + SUMMARY
# ══════════════════════════════════════════════

def draw_result(image, dets, pred_dog, pred_cat, gt_dog=None, gt_cat=None):
    vis = image.copy()
    h_img, w_img = vis.shape[:2]

    # Resize về max 800px để hiển thị
    if w_img > 800:
        s = 800/w_img
        vis = resize_bilinear(vis, int(h_img*s), 800)

    for (x,y,w,h,label,conf) in dets:
        # Scale tọa độ nếu đã resize
        if w_img > 800:
            s = 800/w_img
            x=int(x*s); y=int(y*s); w=int(w*s); h=int(h*s)
        color = COLORS[label]
        cv2.rectangle(vis,(x,y),(x+w,y+h),color,2)
        txt = f"{label} {conf:.0%}"
        (tw,th),_ = cv2.getTextSize(txt,cv2.FONT_HERSHEY_SIMPLEX,0.55,2)
        cv2.rectangle(vis,(x,max(0,y-th-8)),(x+tw+4,y),color,-1)
        cv2.putText(vis,txt,(x+2,max(th,y-4)),
                    cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),2)

    bar = np.zeros((50,vis.shape[1],3),dtype=np.uint8)
    cv2.putText(bar,f"PRED: dog={pred_dog}  cat={pred_cat}",
                (8,22),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,220,80),2)
    if gt_dog is not None:
        ok = "v" if pred_dog==gt_dog and pred_cat==gt_cat else "x"
        gt_color = (0,220,0) if ok=="v" else (0,80,220)
        cv2.putText(bar,f"GT:   dog={gt_dog}  cat={gt_cat}  [{ok}]",
                    (8,42),cv2.FONT_HERSHEY_SIMPLEX,0.6,gt_color,1)
    return np.vstack([bar,vis])


def make_summary(results, out_path):
    CELL_W,CELL_H = 320,270
    COLS = 3
    n = len(results)
    rows=(n+COLS-1)//COLS
    canvas=np.ones((rows*(CELL_H+4)+44,COLS*(CELL_W+4),3),
                   dtype=np.uint8)*25
    cv2.putText(canvas,"HYBRID PIPELINE: YOLO + HOG+KNN",
                (8,30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,220,80),2)

    for i,r in enumerate(results):
        ri=i//COLS; ci=i%COLS
        xo=ci*(CELL_W+4); yo=ri*(CELL_H+4)+44

        vis=r["image"].copy()
        for (x,y,w,h,l,c) in r["dets"]:
            cv2.rectangle(vis,(x,y),(x+w,y+h),COLORS[l],2)
        bh,bw=vis.shape[:2]
        s=min(CELL_W/bw,(CELL_H-44)/bh)
        fw=max(1,int(bw*s)); fh=max(1,int(bh*s))
        small=resize_bilinear(vis,fh,fw)

        cell=np.zeros((CELL_H,CELL_W,3),dtype=np.uint8)
        cell[(44+(CELL_H-44-fh)//2):(44+(CELL_H-44-fh)//2+fh),
             (CELL_W-fw)//2:(CELL_W-fw)//2+fw]=small

        gd=r.get("gt_dog"); gc=r.get("gt_cat")
        pd=r["pred_dog"]; pc=r["pred_cat"]
        exact=(gd==pd and gc==pc) if gd is not None else None
        border=(0,200,0) if exact else (0,80,220) if exact is not None else (100,100,100)
        cv2.rectangle(cell,(0,0),(CELL_W-1,CELL_H-1),border,2)
        cv2.putText(cell,r["filename"][:22],(4,16),
                    cv2.FONT_HERSHEY_SIMPLEX,0.4,(200,200,200),1)
        cv2.putText(cell,f"pred: dog={pd} cat={pc}",(4,30),
                    cv2.FONT_HERSHEY_SIMPLEX,0.4,(255,220,80),1)
        if gd is not None:
            cv2.putText(cell,f"GT:   dog={gd} cat={gc}  {'OK' if exact else 'FAIL'}",
                        (4,43),cv2.FONT_HERSHEY_SIMPLEX,0.4,border,1)
        canvas[yo:yo+CELL_H,xo:xo+CELL_W]=cell
    cv2.imwrite(out_path,canvas)


# ══════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════

def main():
    compare_mode = "--compare" in sys.argv
    use_hog_knn  = "--yolo-only" not in sys.argv  # mặc định dùng HOG+KNN

    os.makedirs("debug_output/yolo_results", exist_ok=True)

    print(f"\n{'='*58}")
    print(f"  HYBRID PIPELINE: YOLO + HOG+KNN")
    mode_str = "YOLO → HOG+KNN" if use_hog_knn else "YOLO only"
    print(f"  Mode: {mode_str}")
    print(f"{'='*58}\n")

    # Load YOLO
    print("  [1] Load YOLOv8 nano...")
    yolo = YOLO("yolov8s.pt")   # tự tải ~6MB nếu chưa có
    print("  ✓ YOLO sẵn sàng")

    # Load KNN model
    if not os.path.exists(MODEL_PATH):
        print(f"\n[ERROR] Không tìm thấy {MODEL_PATH}")
        sys.exit(1)
    with open(MODEL_PATH,'rb') as f: d=pickle.load(f)
    knn_data = (d['X_train'], d['y_train'], d['k'])
    print(f"  ✓ KNN model: {len(d['X_train'])} mẫu train  k={d['k']}")

    # Lấy ảnh test
    test_files = sorted([f for f in os.listdir(TEST_DIR)
                         if f.lower().endswith(('.jpg','.jpeg','.png'))])
    print(f"  Tìm thấy {len(test_files)} ảnh test\n")

    results = []
    total_time = 0

    for fname in test_files:
        fpath = os.path.join(TEST_DIR, fname)
        t0 = time.time()
        image, n_dog, n_cat, dets = run_hybrid(fpath, yolo, knn_data,
                                                use_hog_knn=use_hog_knn)
        elapsed = time.time() - t0
        total_time += elapsed

        gt  = GROUND_TRUTH.get(fname, {})
        gd  = gt.get("dog"); gc = gt.get("cat")
        ok  = "✓" if (gd==n_dog and gc==n_cat) else "✗"
        gt_str = f"| GT dog={gd} cat={gc} [{ok}]" if gd is not None else ""

        print(f"  [{fname}] dog={n_dog} cat={n_cat}  ({elapsed:.1f}s) {gt_str}")

        r = {"filename": fname, "image": image, "dets": dets,
             "pred_dog": n_dog, "pred_cat": n_cat,
             "gt_dog": gd, "gt_cat": gc, "elapsed": elapsed}
        results.append(r)

        # Lưu ảnh kết quả
        vis = draw_result(image, dets, n_dog, n_cat, gd, gc)
        cv2.imwrite(f"debug_output/yolo_results/result_{fname}", vis)

    # Metrics
    has_gt = [r for r in results if r["gt_dog"] is not None]
    if has_gt:
        n = len(has_gt)
        mae_d = sum(abs(r["pred_dog"]-r["gt_dog"]) for r in has_gt)/n
        mae_c = sum(abs(r["pred_cat"]-r["gt_cat"]) for r in has_gt)/n
        exact = sum(1 for r in has_gt
                    if r["pred_dog"]==r["gt_dog"]
                    and r["pred_cat"]==r["gt_cat"])

        print(f"\n{'='*58}")
        print(f"  METRICS — {mode_str}")
        print(f"  {'─'*50}")
        print(f"  MAE dog        : {mae_d:.2f}")
        print(f"  MAE cat        : {mae_c:.2f}")
        print(f"  MAE trung bình : {(mae_d+mae_c)/2:.2f}")
        print(f"  Exact match    : {exact}/{n} ({exact/n*100:.0f}%)")
        print(f"  TB thời gian   : {total_time/len(results):.1f}s/ảnh")

        if (mae_d+mae_c)/2 <= 0.5:
            print(f"  ✅ Rất tốt!")
        elif (mae_d+mae_c)/2 <= 1.0:
            print(f"  ✓  Chấp nhận được")

    # Summary image
    make_summary(results, "debug_output/yolo_summary.jpg")
    print(f"\n  📁 debug_output/yolo_results/  → kết quả từng ảnh")
    print(f"  📁 debug_output/yolo_summary.jpg → tổng hợp")
    print(f"{'='*58}\n")


if __name__ == "__main__":
    main()