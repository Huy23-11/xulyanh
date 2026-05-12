# filter_coco_other.py
# Chạy: python filter_coco_other.py
import json, os, shutil
import numpy as np

COCO_IMG_DIR  = "val2017"           # thư mục ảnh COCO
COCO_ANN_FILE = "instances_val2017.json"
OUT_DIR       = "train/other"
LIMIT         = 600   # số ảnh cần lấy

# Tải annotation file từ:
# http://images.cocodataset.org/annotations/annotations_trainval2017.zip

os.makedirs(OUT_DIR, exist_ok=True)

with open(COCO_ANN_FILE) as f:
    coco = json.load(f)

# Tìm category id của dog và cat
animal_ids = {c['id'] for c in coco['categories']
              if c['name'] in ('dog', 'cat')}

# Tìm ảnh CÓ chó/mèo
has_animal = {ann['image_id'] for ann in coco['annotations']
              if ann['category_id'] in animal_ids}

# Lấy ảnh KHÔNG có chó/mèo
clean_imgs = [img for img in coco['images']
              if img['id'] not in has_animal]

print(f"Tổng ảnh COCO val: {len(coco['images'])}")
print(f"Ảnh có dog/cat   : {len(has_animal)}")
print(f"Ảnh sạch         : {len(clean_imgs)}")
print(f"Sẽ lấy           : {LIMIT} ảnh")

import random
random.seed(42)
random.shuffle(clean_imgs)

copied = 0
for img in clean_imgs[:LIMIT * 2]:   # lấy dư phòng lỗi
    src = os.path.join(COCO_IMG_DIR, img['file_name'])
    if not os.path.exists(src):
        continue
    dst = os.path.join(OUT_DIR, f"coco_{img['file_name']}")
    shutil.copy2(src, dst)
    copied += 1
    if copied >= LIMIT:
        break

print(f"\nĐã copy {copied} ảnh → {OUT_DIR}/")
print("Chạy tiếp: python test_step05_knn.py")