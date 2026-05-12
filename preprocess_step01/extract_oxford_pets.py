"""
extract_oxford_pets.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Giải nén images.tar.gz từ Oxford Pet Dataset
và tự động phân loại vào train/dog, train/cat

Quy tắc phân loại (từ Oxford):
  - Tên file bắt đầu chữ HOA  → MÈO  (VD: Abyssinian_1.jpg)
  - Tên file bắt đầu chữ thường → CHÓ  (VD: american_bulldog_1.jpg)

Cách dùng:
  python extract_oxford_pets.py images.tar.gz
  python extract_oxford_pets.py images.tar.gz --limit 150
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import tarfile
import os
import sys
import shutil

TRAIN_DIR = "train"
LIMIT_DEFAULT = 150    # số ảnh tối đa mỗi class


def classify_name(filename):
    """
    Phân loại dựa vào ký tự đầu tiên của tên file:
      Chữ Hoa → cat
      chữ thường → dog
    """
    base = os.path.basename(filename)
    name = os.path.splitext(base)[0]   # bỏ đuôi .jpg
    if not name:
        return None
    return "cat" if name[0].isupper() else "dog"


def extract_and_sort(tar_path, limit=LIMIT_DEFAULT):
    if not os.path.exists(tar_path):
        print(f"[ERROR] Không tìm thấy file: {tar_path}")
        sys.exit(1)

    dog_dir = os.path.join(TRAIN_DIR, "dog")
    cat_dir = os.path.join(TRAIN_DIR, "cat")
    os.makedirs(dog_dir, exist_ok=True)
    os.makedirs(cat_dir, exist_ok=True)

    print(f"\n{'═'*52}")
    print(f"  Oxford Pet Dataset — Giải nén & Phân loại")
    print(f"  File  : {tar_path}")
    print(f"  Limit : {limit} ảnh/class")
    print(f"{'═'*52}\n")

    count = {"dog": 0, "cat": 0, "skip": 0}

    print("  Đang đọc file tar... (có thể mất 1-2 phút)")

    with tarfile.open(tar_path, "r:*") as tar:  # r:* tự nhận .tar và .tar.gz
        members = [m for m in tar.getmembers()
                   if m.name.lower().endswith(('.jpg', '.jpeg', '.png'))
                   and not m.name.startswith('._')]   # bỏ file meta macOS

        total = len(members)
        print(f"  Tổng ảnh trong tar: {total}\n")

        for i, member in enumerate(members):
            cls = classify_name(member.name)
            if cls is None:
                count["skip"] += 1
                continue

            # Đủ số lượng rồi thì bỏ qua
            if count[cls] >= limit:
                continue

            # Đặt tên file đầu ra (chỉ lấy basename, bỏ đường dẫn trong tar)
            out_name = os.path.basename(member.name)
            out_path = os.path.join(TRAIN_DIR, cls, out_name)

            # Giải nén 1 file vào thư mục đích
            member_file = tar.extractfile(member)
            if member_file is None:
                count["skip"] += 1
                continue

            with open(out_path, "wb") as out_f:
                out_f.write(member_file.read())

            count[cls] += 1

            # In tiến độ mỗi 50 ảnh
            if (count["dog"] + count["cat"]) % 50 == 0:
                print(f"  ... dog={count['dog']}  cat={count['cat']}", end='\r')

            # Dừng khi cả 2 class đủ limit
            if count["dog"] >= limit and count["cat"] >= limit:
                break

    print(f"\n\n{'─'*52}")
    print(f"  {'Class':<8} {'Số ảnh':>10}  {'Thư mục'}")
    print(f"  {'─'*52}")
    print(f"  {'dog':<8} {count['dog']:>10}  {dog_dir}")
    print(f"  {'cat':<8} {count['cat']:>10}  {cat_dir}")
    print(f"  {'bỏ qua':<8} {count['skip']:>10}")
    print(f"  {'─'*52}")

    total_ok = count['dog'] + count['cat']
    print(f"\n  ✅ Xong! {total_ok} ảnh đã được phân loại.")

    if count['dog'] < 50 or count['cat'] < 50:
        print(f"\n  ⚠️  Một class có ít hơn 50 ảnh — nên chạy lại với --limit lớn hơn")

    print(f"\n  Bước tiếp theo:")
    print(f"    1. Thu thập ảnh nền : python collect_other.py test_images/2cats.png")
    print(f"    2. Train KNN        : python test_step05_knn.py")
    print(f"{'═'*52}\n")


def main():
    if len(sys.argv) < 2:
        print("\nCách dùng:")
        print("  python extract_oxford_pets.py <file.tar.gz>")
        print("  python extract_oxford_pets.py <file.tar.gz> --limit 200")
        print("\nVí dụ:")
        print("  python extract_oxford_pets.py images.tar.gz")
        print("  python extract_oxford_pets.py images.tar.gz --limit 100")
        sys.exit(0)

    tar_path = sys.argv[1]
    limit    = LIMIT_DEFAULT

    if "--limit" in sys.argv:
        idx = sys.argv.index("--limit")
        try:
            limit = int(sys.argv[idx + 1])
        except (IndexError, ValueError):
            print("[ERROR] --limit cần kèm số nguyên. VD: --limit 200")
            sys.exit(1)

    extract_and_sort(tar_path, limit=limit)


if __name__ == "__main__":
    main()