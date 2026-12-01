"""Orquestra treino, escolha do checkpoint e avaliação final por modelo."""

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import random
import tempfile

from comparacao.relatorio import MODELS, ROOT, update_readme


def run(model):
    parser = argparse.ArgumentParser(description=f"Treina {MODELS[model][1]} para detecção por caixas.")
    parser.add_argument("--epocas", type=int, default=40)
    parser.add_argument("--paciencia", type=int, default=12)
    parser.add_argument("--lote", type=int, default=2)
    parser.add_argument("--tamanho", type=int, default=512)
    parser.add_argument("--semente", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    if model == "YOLOv8":
        parser.add_argument("--retomar", type=Path, help="Checkpoint last.pt do treino interrompido")
    args = parser.parse_args()
    if min(args.epocas, args.paciencia, args.lote, args.threads) < 1:
        parser.error("Épocas, paciência, lote e threads precisam ser positivos.")
    if not 0 <= args.semente < 2**32:
        parser.error("Use uma semente entre 0 e 4294967295.")
    if args.tamanho < 128 or args.tamanho % 32:
        parser.error("Use resolução de pelo menos 128 pixels e múltipla de 32.")

    cache = ROOT / ".cache"
    for key, relative in {
        "YOLO_CONFIG_DIR": "ultralytics", "MPLCONFIGDIR": "matplotlib",
        "TORCH_HOME": "torch", "HF_HOME": "huggingface",
    }.items():
        location = cache / relative
        location.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(key, str(location))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")

    import numpy as np
    import torch

    from comparacao.dados import dataset_id, load_config, make_loader
    from comparacao.metricas import evaluate
    from comparacao.treinadores import train_faster, train_yolo

    data = ROOT / "dataset" / "preparado" / "data.yaml"
    splits, classes = load_config(data)
    config = {key: value for key, value in vars(args).items() if key != "retomar"}
    config.update(dataset_sha256=dataset_id(data), device="cpu")
    results = ROOT / model / "resultados"
    results.mkdir(exist_ok=True)
    final_report = results / "metricas.json"
    with (results / ".execucao.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"{model} já está em execução.\n")

        if final_report.exists():
            saved = json.loads(final_report.read_text(encoding="utf-8"))
            if saved["configuracao"] != config:
                parser.error(f"Já existe um resultado com outra configuração em {final_report}.")
            update_readme()
            print(f"Resultado já disponível em {final_report}")
            return

        random.seed(args.semente)
        np.random.seed(args.semente)
        torch.manual_seed(args.semente)
        torch.set_num_threads(args.threads)
        torch.use_deterministic_algorithms(True)
        if model == "YOLOv8" and args.retomar:
            checkpoint = args.retomar.resolve(strict=True)
            if checkpoint.name != "last.pt" or checkpoint.parent.name != "weights":
                parser.error("--retomar precisa apontar para weights/last.pt.")
            attempt = checkpoint.parent.parent.parent
            if attempt.parent != results.resolve():
                parser.error("O checkpoint precisa pertencer à pasta de resultados do YOLOv8.")
        else:
            checkpoint = None
            attempt = Path(tempfile.mkdtemp(prefix="treino-", dir=results))
        validation_set = make_loader(splits["val"], args)
        if model == "YOLOv8":
            predict, checkpoint, history, seconds = train_yolo(data, attempt, cache, args, checkpoint)
        else:
            train_set = make_loader(splits["train"], args, shuffle=True)
            predict, checkpoint, history, seconds = train_faster(
                model, len(classes), train_set, validation_set, attempt, args,
            )
        validation = evaluate(validation_set, predict)
        test = evaluate(make_loader(splits["test"], args), predict)
        result = {
            "modelo": model, "detector": MODELS[model][1], "configuracao": config,
            "epocas": len(history), "tempo_treino_segundos": round(seconds, 3),
            "checkpoint": checkpoint.relative_to(results).as_posix(),
            "validacao": validation, "teste": test,
        }

        with (results / "historico.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=("epoca", "mAP50_95_validacao"))
            writer.writeheader()
            writer.writerows(history)
        temporary = final_report.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(final_report)
        update_readme()
        print(f"Resultado salvo em {final_report}", flush=True)
