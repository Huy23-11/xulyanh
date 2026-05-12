"""
extract_oxford_cropped.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Crop ảnh Oxford Pet theo bounding box annotation
→ mỗi ảnh train là VÙNG CON VẬT, không phải ảnh nguyên

Cần 2 file từ Oxford:
  - images.tar.gz      (ảnh gốc)
  - annotations.tar.gz (file .xml chứa bbox)

Cách dùng:
  python extract_oxford_cropped.py images.tar.gz annotations.tar.gz
  python extract_oxford_cropped.py images.tar.gz annotations.tar.gz --limit 200
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import tarfile
import os
import sys
import xml.etree.ElementTree as ET
import numpy as np
import cv2

TRAIN_DIR = "train"
LIMIT_DEFAULT = 200
PAD_RATIO = 0.15    # padding thêm quanh bbox (15%) để không crop sát quá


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
        dr = dr[:, :, np.newaxis]; dc = dc[:, :, np.newaxis]
    Q11 = img[r0[:, None], c0[None, :]]; Q21 = img[r1[:, None], c0[None, :]]
    Q12 = img[r0[:, None], c1[None, :]]; Q22 = img[r1[:, None], c1[None, :]]
    out = (1-dr)*(1-dc)*Q11 + dr*(1-dc)*Q21 + (1-dr)*dc*Q12 + dr*dc*Q22
    return np.clip(out, 0, 255).astype(np.uint8)


# ══════════════════════════════════════════════
#  ĐỌC BBOX TỪ FILE XML (Pascal VOC format)
# ══════════════════════════════════════════════

def parse_bbox_xml(xml_content):
    """
    Oxford dùng format Pascal VOC XML:
    <annotation>
      <object>
        <bndbox>
          <xmin>100</xmin> <ymin>80</ymin>
          <xmax>300</xmax> <ymax>250</ymax>
        </bndbox>
      </object>
    </annotation>
    Trả về (xmin, ymin, xmax, ymax) hoặc None nếu không parse được.
    """
    try:
        root = ET.fromstring(xml_content)
        obj  = root.find('object')
        if obj is None:
            # Thử tìm trực tiếp bndbox ở root
            bbox = root.find('bndbox')
        else:
            bbox = obj.find('bndbox')
        if bbox is None:
            return None
        xmin = int(float(bbox.find('xmin').text))
        ymin = int(float(bbox.find('ymin').text))
        xmax = int(float(bbox.find('xmax').text))
        ymax = int(float(bbox.find('ymax').text))
        return xmin, ymin, xmax, ymax
    except Exception:
        return None


def classify_name(filename):
    base = os.path.splitext(os.path.basename(filename))[0]
    if not base:
        return None
    return "cat" if base[0].isupper() else "dog"


# ══════════════════════════════════════════════
#  CROP VÀ LƯU
# ══════════════════════════════════════════════

def crop_with_padding(image, bbox, pad_ratio=PAD_RATIO):
    """
    Crop vùng bbox + padding xung quanh.
    Padding giúp model thấy một chút context xung quanh con vật
    → HOG extract được gradient ở viền tốt hơn.
    """
    xmin, ymin, xmax, ymax = bbox
    h, w = image.shape[:2]

    bw = xmax - xmin
    bh = ymax - ymin
    pad_x = int(bw * pad_ratio)
    pad_y = int(bh * pad_ratio)

    x1 = max(0, xmin - pad_x)
    y1 = max(0, ymin - pad_y)
    x2 = min(w, xmax + pad_x)
    y2 = min(h, ymax + pad_y)

    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return crop


# ══════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════

def extract_cropped(images_tar, annot_tar, limit=LIMIT_DEFAULT):
    for p in [images_tar, annot_tar]:
        if not os.path.exists(p):
            print(f"[ERROR] Không tìm thấy: {p}")
            sys.exit(1)

    dog_dir   = os.path.join(TRAIN_DIR, "dog")
    cat_dir   = os.path.join(TRAIN_DIR, "cat")
    os.makedirs(dog_dir, exist_ok=True)
    os.makedirs(cat_dir, exist_ok=True)

    print(f"\n{'═'*55}")
    print(f"  Oxford Pet — Crop theo BBox Annotation")
    print(f"  Images : {images_tar}")
    print(f"  Annot  : {annot_tar}")
    print(f"  Limit  : {limit} ảnh/class")
    print(f"  Padding: {int(PAD_RATIO*100)}% quanh bbox")
    print(f"{'═'*55}\n")

    # ── Bước 1: Đọc tất cả XML annotation vào dict ────────────
    print("  [1/2] Đọc annotations...")
    bboxes = {}    # { "Abyssinian_1": (xmin,ymin,xmax,ymax), ... }

    with tarfile.open(annot_tar, "r:*") as tar:
        for member in tar.getmembers():
            # File xml nằm trong thư mục xmls/ hoặc annotations/xmls/
            if not member.name.lower().endswith('.xml'):
                continue
            basename = os.path.splitext(os.path.basename(member.name))[0]
            f = tar.extractfile(member)
            if f is None:
                continue
            bbox = parse_bbox_xml(f.read().decode('utf-8', errors='ignore'))
            if bbox:
                bboxes[basename] = bbox

    print(f"  Đọc được {len(bboxes)} bounding box\n")

    if len(bboxes) == 0:
        print("  ⚠️  Không đọc được annotation nào!")
        print("  Hãy kiểm tra file annotations.tar.gz có đúng không.")
        sys.exit(1)

    # ── Bước 2: Crop ảnh theo bbox ────────────────────────────
    print("  [2/2] Crop & lưu ảnh...")
    count = {"dog": 0, "cat": 0, "skip_no_bbox": 0, "skip_limit": 0}

    with tarfile.open(images_tar, "r:*") as tar:
        members = [m for m in tar.getmembers()
                   if m.name.lower().endswith(('.jpg','.jpeg','.png'))
                   and not os.path.basename(m.name).startswith('._')]

        for member in members:
            cls = classify_name(member.name)
            if cls is None:
                continue

            if count[cls] >= limit:
                count["skip_limit"] += 1
                continue

            # Lấy tên không có đuôi để tra bbox
            stem = os.path.splitext(os.path.basename(member.name))[0]
            bbox = bboxes.get(stem)

            if bbox is None:
                count["skip_no_bbox"] += 1
                continue

            # Đọc ảnh từ tar
            f = tar.extractfile(member)
            if f is None:
                continue

            img_bytes = np.frombuffer(f.read(), dtype=np.uint8)
            image = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
            if image is None:
                continue

            # Crop theo bbox
            crop = crop_with_padding(image, bbox)
            if crop is None:
                continue

            # Lưu crop
            out_name = f"{stem}_crop.jpg"
            out_path = os.path.join(TRAIN_DIR, cls, out_name)
            cv2.imwrite(out_path, crop)
            count[cls] += 1

            done = count['dog'] + count['cat']
            if done % 50 == 0:
                print(f"  ... dog={count['dog']}  cat={count['cat']}", end='\r')

            if count['dog'] >= limit and count['cat'] >= limit:
                break

    # ── Kết quả ────────────────────────────────────────────────
    print(f"\n\n{'─'*55}")
    print(f"  {'Class':<10} {'Đã lưu':>10}  {'Thư mục'}")
    print(f"  {'─'*55}")
    print(f"  {'dog':<10} {count['dog']:>10}  {dog_dir}")
    print(f"  {'cat':<10} {count['cat']:>10}  {cat_dir}")
    print(f"  {'Thiếu bbox':<10} {count['skip_no_bbox']:>10}")
    print(f"  {'─'*55}")
    total = count['dog'] + count['cat']
    print(f"\n  ✅ Xong! {total} ảnh crop đã lưu vào train/")
    print(f"\n  ⚠️  Lưu ý: thư mục train/dog và train/cat giờ có cả")
    print(f"     ảnh cũ (nguyên con) + ảnh mới (crop bbox).")
    print(f"     Nên XÓA ảnh cũ trước khi train lại:\n")
    print(f"     Chạy lệnh này để xóa ảnh KHÔNG có '_crop' trong tên:")
    print(f"       python clean_non_crop.py")
    print(f"\n  Sau đó train lại:")
    print(f"       python test_step05_knn.py")
    print(f"{'═'*55}\n")


def main():
    if len(sys.argv) < 3:
        print("\nCách dùng:")
        print("  python extract_oxford_cropped.py <images.tar.gz> <annotations.tar.gz>")
        print("  python extract_oxford_cropped.py <images.tar.gz> <annotations.tar.gz> --limit 200")
        print("\nVí dụ:")
        print("  python extract_oxford_cropped.py images.tar.gz annotations.tar.gz")
        print("  python extract_oxford_cropped.py images.tar.gz annotations.tar.gz --limit 300")
        sys.exit(0)

    images_tar = sys.argv[1]
    annot_tar  = sys.argv[2]
    limit = LIMIT_DEFAULT

    if "--limit" in sys.argv:
        idx = sys.argv.index("--limit")
        try:
            limit = int(sys.argv[idx + 1])
        except (IndexError, ValueError):
            print("[ERROR] --limit cần kèm số nguyên")
            sys.exit(1)

    extract_cropped(images_tar, annot_tar, limit=limit)


if __name__ == "__main__":
    main()