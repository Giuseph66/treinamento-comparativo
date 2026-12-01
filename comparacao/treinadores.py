"""Treino e inferência para os dois detectores da bateria."""

import csv
from pathlib import Path
from time import perf_counter

import torch
from torchvision.transforms.functional import to_tensor

from comparacao.metricas import AP_CONF, MAX_DETECTIONS, NMS_IOU, evaluate
from comparacao.modelos import faster_rcnn


LR = 0.0003
WEIGHT_DECAY = 0.0005


def train_yolo(data, output, cache, args, resume=None):
    from ultralytics import YOLO, settings

    settings.update(dict.fromkeys(("sync", "hub", "wandb", "mlflow", "tensorboard",
                                   "clearml", "comet", "dvc", "neptune", "raytune"), False))
    initial = cache / "pesos" / "yolov8n.pt"
    initial.parent.mkdir(parents=True, exist_ok=True)
    previous_seconds = 0.0
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=False)
        saved_args = state["train_args"]
        expected = {"epochs": args.epocas, "patience": args.paciencia, "batch": args.lote,
                    "imgsz": args.tamanho, "seed": args.semente}
        if any(saved_args[key] != value for key, value in expected.items()):
            raise ValueError("Os parâmetros diferem dos parâmetros do treino interrompido.")
        if Path(saved_args["data"]).resolve() != data.resolve() or state.get("optimizer") is None:
            raise ValueError("Dataset ou estado do otimizador incompatível com a retomada.")
        csv_path = resume.parent.parent / "results.csv"
        with csv_path.open(encoding="utf-8", newline="") as file:
            previous_rows = list(csv.DictReader(file, skipinitialspace=True))
        epochs = [int(row["epoch"]) for row in previous_rows]
        if epochs != list(range(1, state["epoch"] + 2)) or not (resume.parent / "best.pt").is_file():
            raise ValueError("Histórico, checkpoint ou melhor modelo inconsistentes. Revise antes de retomar.")
        previous_time = 0.0
        for row in previous_rows:
            elapsed = float(row["time"])
            if elapsed < previous_time:
                previous_seconds += previous_time
            previous_time = elapsed
        previous_seconds += previous_time
        best_row = max(previous_rows, key=lambda row: float(row["metrics/mAP50-95(B)"]))
        del state

    model = YOLO(str(resume or initial))
    if resume:
        def restore_early_stopping(trainer):
            trainer.stopper.best_epoch = int(best_row["epoch"])
            trainer.stopper.best_fitness = float(best_row["metrics/mAP50-95(B)"])

        model.add_callback("on_train_start", restore_early_stopping)

    start = perf_counter()
    if resume:
        model.train(resume=True, device="cpu")
    else:
        model.train(
            task="detect", data=str(data), project=str(output), name="ultralytics",
            epochs=args.epocas, patience=args.paciencia, imgsz=args.tamanho, batch=args.lote,
            workers=0, device="cpu", seed=args.semente, deterministic=True, cache=False,
            optimizer="AdamW", lr0=LR, weight_decay=WEIGHT_DECAY, nbs=args.lote,
            conf=AP_CONF, iou=NMS_IOU, max_det=MAX_DETECTIONS,
            hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, translate=0.0, scale=0.0,
            fliplr=0.0, mosaic=0.0, close_mosaic=0, plots=False,
        )
    seconds = previous_seconds + perf_counter() - start

    run_dir = model.trainer.save_dir
    with (run_dir / "results.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, skipinitialspace=True))
    history = [
        {"epoca": int(row["epoch"]), "mAP50_95_validacao": float(row["metrics/mAP50-95(B)"])}
        for row in rows
    ]
    checkpoint = run_dir / "weights" / "best.pt"
    if not history or not checkpoint.is_file():
        raise RuntimeError(f"Treino YOLOv8 sem histórico ou checkpoint final em {run_dir}.")
    best = YOLO(str(checkpoint))

    def predict(images):
        results = best.predict(
            list(images), imgsz=args.tamanho, device="cpu", conf=AP_CONF, iou=NMS_IOU,
            max_det=MAX_DETECTIONS, verbose=False,
        )
        return [
            {"boxes": result.boxes.xyxy, "scores": result.boxes.conf, "labels": result.boxes.cls.long()}
            for result in results
        ]

    return predict, checkpoint, history, seconds


def train_faster(model_name, n_classes, train_set, validation_set, output, args):
    model = faster_rcnn(model_name, n_classes, args.tamanho)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    checkpoint = output / "best.pt"
    history = []
    best_score = -1.0
    best_epoch = 0

    def predict(images):
        predictions = model([to_tensor(image) for image in images])
        return [
            {"boxes": item["boxes"], "scores": item["scores"], "labels": item["labels"] - 1}
            for item in predictions
        ]

    start = perf_counter()
    with (output / "historico.csv").open("w", encoding="utf-8", newline="") as file:
        log = csv.DictWriter(file, fieldnames=("epoca", "mAP50_95_validacao"))
        log.writeheader()
        for epoch in range(1, args.epocas + 1):
            model.train()
            for images, annotations in train_set:
                targets = [
                    {"boxes": target["boxes"], "labels": target["labels"] + 1}
                    for target in annotations
                ]
                optimizer.zero_grad(set_to_none=True)
                loss = sum(model([to_tensor(image) for image in images], targets).values())
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Perda não finita na época {epoch}.")
                loss.backward()
                optimizer.step()

            model.eval()
            metrics = evaluate(validation_set, predict)
            score = metrics["mAP50_95"]
            row = {"epoca": epoch, "mAP50_95_validacao": score}
            history.append(row)
            log.writerow(row)
            file.flush()
            print(f"Época {epoch}/{args.epocas} | validação mAP50–95 {score:.4f}", flush=True)
            if score > best_score:
                best_score, best_epoch = score, epoch
                torch.save(model.state_dict(), checkpoint)
            if epoch - best_epoch >= args.paciencia:
                break

    seconds = perf_counter() - start
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    return predict, checkpoint, history, seconds
