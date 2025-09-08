import os
import random
from collections import Counter, defaultdict
from torchvision import datasets, transforms
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import DataLoader, random_split, Subset, ConcatDataset
import shutil

def _count_classes_in_folder(folder_path):
    counts = {}
    if not os.path.isdir(folder_path):
        return counts
    for cls in sorted(os.listdir(folder_path)):
        cls_path = os.path.join(folder_path, cls)
        if os.path.isdir(cls_path):
            counts[cls] = len([name for name in os.listdir(cls_path) if os.path.isfile(os.path.join(cls_path, name))])
    return counts

def _print_counts_map(title, counts_map, total=None):
    print(f"\n[{title}]")
    if not counts_map:
        print("  (no folder)")
        return
    total_local = sum(counts_map.values()) if total is None else total
    for k, v in sorted(counts_map.items()):
        pct = 100.0 * v / (total_local if total_local>0 else 1)
        print(f"  {k}: {v} ({pct:.2f}%)")
    print(f"  total: {total_local}")

def make_loaders(data_root,
                 img_size=128,
                 batch_size=64,
                 valid_split=0.125,
                 test_split=0.125,
                 num_workers=2,
                 seed=42):
    random.seed(seed)

    train_dir = os.path.join(data_root, "train")
    val_dir = os.path.join(data_root, "val")
    test_dir = os.path.join(data_root, "test")

    if not os.path.exists(train_dir):
        for alt in ["Data", "TRAIN", "Train"]:
            alt_path = os.path.join(data_root, alt)
            if os.path.exists(alt_path):
                train_dir = alt_path
                break

    train_counts = _count_classes_in_folder(train_dir)
    val_counts = _count_classes_in_folder(val_dir)
    test_counts = _count_classes_in_folder(test_dir)

    total_images = sum(train_counts.values()) + sum(val_counts.values()) + sum(test_counts.values())
    print("\n=== Dataset raw counts ===")
    _print_counts_map("train", train_counts)
    _print_counts_map("val", val_counts)
    _print_counts_map("test", test_counts)
    print(f"\nTotal images found across folders: {total_images}")

    if total_images > 0 and (sum(train_counts.values()) + sum(val_counts.values()) + sum(test_counts.values())) > 0:
        train_total = sum(train_counts.values())
        val_total = sum(val_counts.values())
        test_total = sum(test_counts.values())
        r_train = train_total / total_images if total_images>0 else 0
        r_val = val_total / total_images if total_images>0 else 0
        r_test = test_total / total_images if total_images>0 else 0
        print(f"\nRaw ratios → train: {r_train:.3f}, val: {r_val:.3f}, test: {r_test:.3f}")
    else:
        r_train = r_val = r_test = 0.0

    train_ok = 0.70 <= r_train <= 0.80
    val_ok = 0.10 <= r_val <= 0.15
    test_ok = 0.10 <= r_test <= 0.15

    # Tăng augmentation cho train
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=8, translate=(0.05,0.05), scale=(0.94,1.07)),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.4, scale=(0.02,0.2)),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    if os.path.isdir(train_dir) and os.path.isdir(val_dir) and os.path.isdir(test_dir) and train_ok and val_ok and test_ok:
        print("\nUsing existing train/val/test folders (ratios within target).")
        train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
        val_ds = datasets.ImageFolder(val_dir, transform=eval_tf)
        test_ds = datasets.ImageFolder(test_dir, transform=eval_tf)
    else:
        print("\nCreating in-memory split (train/val/test).")
        available_dirs = []
        if os.path.isdir(train_dir):
            available_dirs.append(train_dir)
        if os.path.isdir(val_dir):
            available_dirs.append(val_dir)
        if os.path.isdir(test_dir):
            available_dirs.append(test_dir)
        if not available_dirs:
            raise FileNotFoundError(f"No image folders found under {data_root}. Expect train/ val/ test subfolders.")
        datasets_list = [datasets.ImageFolder(d, transform=eval_tf) for d in available_dirs]
        combined = ConcatDataset(datasets_list)
        base_classes = datasets_list[0].classes
        num_classes = len(base_classes)

        idxs_by_class = {i: [] for i in range(num_classes)}
        for idx in range(len(combined)):
            cumulative = 0
            for ds in datasets_list:
                if idx < cumulative + len(ds):
                    label = ds[idx - cumulative][1]
                    idxs_by_class[label].append(idx)
                    break
                cumulative += len(ds)

        train_indices = []
        val_indices = []
        test_indices = []
        for c in range(num_classes):
            ids = idxs_by_class[c]
            random.shuffle(ids)
            n = len(ids)
            n_test = int(n * test_split) if n>0 else 0
            n_val = int(n * valid_split) if n>0 else 0
            n_train = n - n_val - n_test
            if n_train < 1 and n>0:
                n_train = max(1, n- n_val - n_test)
            train_indices += ids[:n_train]
            val_indices += ids[n_train:n_train+n_val]
            test_indices += ids[n_train+n_val:n_train+n_val+n_test]

        total_comb = len(combined)
        if total_comb == 0:
            raise RuntimeError("No images found in combined datasets.")
        if len(train_indices) == 0 or len(val_indices) == 0 or len(test_indices) == 0:
            all_indices = list(range(total_comb))
            random.shuffle(all_indices)
            n_test = int(total_comb * test_split)
            n_val = int(total_comb * valid_split)
            n_train = total_comb - n_val - n_test
            train_indices = all_indices[:n_train]
            val_indices = all_indices[n_train:n_train+n_val]
            test_indices = all_indices[n_train+n_val:]

        class SubsetWithTransform(torch.utils.data.Dataset):
            def __init__(self, concat_ds, idxs, transform):
                self.concat = concat_ds
                self.idxs = idxs
                self.transform = transform
            def __len__(self):
                return len(self.idxs)
            def __getitem__(self, i):
                idx = self.idxs[i]
                cumulative = 0
                for ds in datasets_list:
                    if idx < cumulative + len(ds):
                        local_idx = idx - cumulative
                        img, label = ds.dataset[local_idx] if hasattr(ds, "dataset") else ds[local_idx]
                        folder = ds.dataset if hasattr(ds, "dataset") else ds
                        path, lbl = folder.samples[local_idx]
                        from PIL import Image
                        img = Image.open(path).convert("RGB")
                        if self.transform:
                            img = self.transform(img)
                        return img, label
                    cumulative += len(ds)
                raise IndexError("idx out of range")
        train_ds = SubsetWithTransform(combined, train_indices, train_tf)
        val_ds = SubsetWithTransform(combined, val_indices, eval_tf)
        test_ds = SubsetWithTransform(combined, test_indices, eval_tf)

        class_names = base_classes
        num_classes = len(class_names)

        print("\nAfter in-memory re-split:")
        print(f"  train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")
        def count_labels(subset):
            cnt = Counter()
            for _, lbl in [subset[i] for i in range(len(subset))]:
                cnt[lbl] += 1
            return {class_names[k]: v for k, v in cnt.items()}
        _print_counts_map("train (new)", count_labels(train_ds))
        _print_counts_map("val (new)", count_labels(val_ds))
        _print_counts_map("test (new)", count_labels(test_ds))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    valid_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers) if test_ds is not None else None

    try:
        class_names = train_ds.concat.datasets[0].classes if hasattr(train_ds, "concat") else (train_ds.dataset.classes if hasattr(train_ds, "dataset") else None)
    except Exception:
        class_names = None
    if class_names is None:
        try:
            tmp = datasets.ImageFolder(train_dir)
            class_names = tmp.classes
        except Exception:
            class_names = None
    num_classes = len(class_names) if class_names is not None else None

    print(f"\nDetected num_classes={num_classes}, classes={class_names}")

    return train_loader, valid_loader, test_loader, num_classes, class_names
