"""Atualiza a tabela Markdown a partir dos resultados salvos por modelo."""

from collections import Counter
import fcntl
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "YOLOv8": ("YOLOv8", "YOLOv8n"),
    "ResNet": ("ResNet", "Faster R-CNN + ResNet-50"),
    "WideResNet": ("Wide ResNet", "Faster R-CNN + Wide ResNet-50-2"),
    "InceptionV3": ("InceptionV3", "Faster R-CNN + Inception V3"),
    "MnasNet": ("MnasNet", "Faster R-CNN + MNASNet 1.0"),
    "Xception": ("Xception", "Faster R-CNN + Xception"),
}
START = "<!-- comparacao:inicio -->"
END = "<!-- comparacao:fim -->"
METRIC_KEYS = ("iou", "mAP50", "mAP50_95", "accuracy")


def percentage(value):
    return f"{value:.2%}".replace(".", ",")


def duration(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def comparison_table():
    headers = (
        "| Status | Modelo | Detector | Épocas | Tempo (hh:mm:ss) | IoU média | mAP@50 | mAP@50–95 | Acurácia |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    )
    test_rows, validation_rows = [], []
    configurations = Counter()
    for model, (name, detector) in MODELS.items():
        relative = f"{model}/resultados/metricas.json"
        path = ROOT / relative
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            status = f"[Concluído]({relative})"
            metrics = [str(record["epocas"]), duration(record["tempo_treino_segundos"])]
            metrics.extend(percentage(record["teste"][key]) for key in METRIC_KEYS)
            validation = [percentage(record["validacao"][key]) for key in METRIC_KEYS]
            configurations[json.dumps(record["configuracao"], sort_keys=True)] += 1
        else:
            status, metrics = "Pendente", ["—"] * 6
            validation = ["—"] * len(METRIC_KEYS)
        link = f"[{name}]({model}/)"
        test_rows.append("| " + " | ".join([status, link, detector, *metrics]) + " |")
        validation_rows.append("| " + " | ".join([link, *validation]) + " |")

    parts = [
        f"**{sum(configurations.values())} de {len(MODELS)} treinos concluídos**",
        "", "### Resultados no teste", "", *headers, *test_rows,
        "", "### Resultados na validação", "",
        "| Modelo | IoU média | mAP@50 | mAP@50–95 | Acurácia |",
        "| --- | ---: | ---: | ---: | ---: |", *validation_rows,
    ]
    if len(configurations) > 1:
        parts.extend(["", "A tabela reúne configurações diferentes. Confira a configuração em cada resultado."])
    return "\n".join(parts)


def update_readme():
    # Serializa a atualização mesmo quando modelos diferentes terminam juntos.
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    with (cache / "readme.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        readme = ROOT / "README.md"
        original = readme.read_text(encoding="utf-8")
        before, markers, after = original.partition(START)
        _, end, tail = after.partition(END)
        if not markers or not end:
            raise ValueError("Marcadores da tabela ausentes no README.md.")

        updated = f"{before}{START}\n{comparison_table()}\n{END}{tail}"
        if updated != original:
            temporary = readme.with_suffix(".tmp")
            temporary.write_text(updated, encoding="utf-8")
            temporary.replace(readme)


if __name__ == "__main__":
    update_readme()
