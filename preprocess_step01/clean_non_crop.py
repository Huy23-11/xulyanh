"""
clean_non_crop.py
Xóa ảnh nguyên con (không có '_crop' trong tên)
khỏi train/dog và train/cat.
Chạy SAU extract_oxford_cropped.py, TRƯỚC test_step05_knn.py
"""
import os

TRAIN_DIR = "train"

def clean(cls):
    cls_dir = os.path.join(TRAIN_DIR, cls)
    if not os.path.exists(cls_dir):
        print(f"  Không tìm thấy: {cls_dir}")
        return 0, 0

    files   = [f for f in os.listdir(cls_dir)
               if f.lower().endswith(('.jpg','.jpeg','.png'))]
    removed = 0
    kept    = 0
    for f in files:
        if '_crop' not in f:
            os.remove(os.path.join(cls_dir, f))
            removed += 1
        else:
            kept += 1
    return kept, removed

print("\nXóa ảnh nguyên con (không phải crop)...")
print(f"  {'─'*40}")
for cls in ["dog", "cat"]:
    kept, removed = clean(cls)
    print(f"  {cls}: giữ {kept} crop, xóa {removed} ảnh cũ")
print(f"  {'─'*40}")
print("  Xong! Chạy tiếp: python test_step05_knn.py\n")