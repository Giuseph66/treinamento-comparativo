"""Leitura das partições e caixas YOLO usadas por todos os detectores."""

from hashlib import sha256
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
import yaml


def load_config(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    splits = {split: path.parent / config[split] for split in ("train", "val", "test")}
    for folder in splits.values():
        if not folder.is_dir():
            raise FileNotFoundError(f"Partição ausente: {folder}. Disponibilize o dataset preparado.")
    return splits, config["names"]


def dataset_id(path):
    # O manifesto guarda os hashes dos JPEGs e a partição de cada imagem.
    files = [path, path.parent / "manifesto.csv", *sorted(path.parent.glob("labels/*/*.txt"))]
    digest = sha256()
    for file in files:
        digest.update(file.relative_to(path.parent).as_posix().encode())
        digest.update(b"\0" + file.read_bytes() + b"\0")
    return digest.hexdigest()


class DetectionDataset(Dataset):
    def __init__(self, images, image_size):
        self.paths = sorted(images.glob("*.jpg"))
        self.labels = images.parent.parent / "labels" / images.name
        self.image_size = image_size
        if not self.paths:
            raise ValueError(f"Partição sem imagens: {images}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with Image.open(path) as source:
            image = source.convert("RGB")
        scale = self.image_size / max(image.size)
        size = tuple(max(1, round(side * scale)) for side in image.size)
        if image.size != size:
            image = image.resize(size, Image.Resampling.BILINEAR)

        boxes, labels = [], []
        for line in (self.labels / path.with_suffix(".txt").name).read_text(encoding="utf-8").splitlines():
            class_id, x, y, w, h = line.split()
            x, y, w, h = map(float, (x, y, w, h))
            boxes.append(((x - w / 2) * size[0], (y - h / 2) * size[1],
                          (x + w / 2) * size[0], (y + h / 2) * size[1]))
            labels.append(int(class_id))
        return image, {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }


def collate_batch(batch):
    return tuple(zip(*batch, strict=True))


def make_loader(images: Path, args, shuffle=False):
    return DataLoader(
        DetectionDataset(images, args.tamanho), batch_size=args.lote, shuffle=shuffle,
        num_workers=0, collate_fn=collate_batch,
        generator=torch.Generator().manual_seed(args.semente),
    )
