# VIDA · Detecção de abelhas

Comparação de seis modelos para localizar e classificar abelhas em imagens com caixas delimitadoras.

[Resultados](#comparação-dos-modelos) · [Dataset](#validação-do-dataset) · [Protocolo](#protocolo-de-avaliação) · [Treinamento](#como-treinar)

## Comparação dos modelos

<!-- comparacao:inicio -->
**1 de 6 treinos concluídos**

### Resultados no teste

| Status | Modelo | Detector | Épocas | Tempo (hh:mm:ss) | IoU média | mAP@50 | mAP@50–95 | Acurácia |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Concluído](YOLOv8/resultados/metricas.json) | [YOLOv8](YOLOv8/) | YOLOv8n | 27 | 04:50:28 | 51,79% | 76,65% | 55,25% | 57,14% |
| Pendente | [ResNet](ResNet/) | Faster R-CNN + ResNet-50 | — | — | — | — | — | — |
| Pendente | [Wide ResNet](WideResNet/) | Faster R-CNN + Wide ResNet-50-2 | — | — | — | — | — | — |
| Pendente | [InceptionV3](InceptionV3/) | Faster R-CNN + Inception V3 | — | — | — | — | — | — |
| Pendente | [MnasNet](MnasNet/) | Faster R-CNN + MNASNet 1.0 | — | — | — | — | — | — |
| Pendente | [Xception](Xception/) | Faster R-CNN + Xception | — | — | — | — | — | — |

### Resultados na validação

| Modelo | IoU média | mAP@50 | mAP@50–95 | Acurácia |
| --- | ---: | ---: | ---: | ---: |
| [YOLOv8](YOLOv8/) | 52,04% | 75,84% | 51,92% | 56,69% |
| [ResNet](ResNet/) | — | — | — | — |
| [Wide ResNet](WideResNet/) | — | — | — | — |
| [InceptionV3](InceptionV3/) | — | — | — | — |
| [MnasNet](MnasNet/) | — | — | — | — |
| [Xception](Xception/) | — | — | — | — |
<!-- comparacao:fim -->

O teste tem 259 imagens e fica reservado para avaliar o checkpoint escolhido na validação. Cada linha concluída vincula o JSON com as métricas completas.

## Validação do dataset

| Partição | Imagens | Caixas | Uso |
| --- | ---: | ---: | --- |
| Treino | 2.059 | 2.066 | Ajuste dos pesos |
| Validação | 254 | 255 | Seleção do checkpoint |
| Teste | 259 | 259 | Comparação final |
| **Total** | **2.572** | **2.580** | **Seis classes** |

O validador de detecção do Ultralytics aceitou todas as imagens e anotações da versão preparada. A divisão mantém juntos os grupos de fotos semelhantes detectados. Os nomes das classes são provisórios. Algumas caixas da amostra cobrem partes da abelha. [Configuração](dataset/preparado/data.yaml) · [Relatório de validação](dataset/preparado/validacao.md) · [Manifesto](dataset/preparado/manifesto.csv)

## Protocolo de avaliação

- **Treino padrão** com CPU, 4 threads, imagens de até 512 px no lado maior, lote 2, semente 42, até 40 épocas e parada após 12 sem melhora. O melhor checkpoint é escolhido pelo mAP@50–95 de caixas na validação.
- **Épocas e tempo** registram os ciclos executados e a duração do treino com sua validação. As passagens finais que geram as métricas de validação e teste ficam fora desse tempo.
- **IoU média** por caixa anotada, com pareamento de mesma classe a partir de confiança 0,25. Uma caixa anotada sem correspondência recebe zero.
- **mAP@50 e mAP@50–95** usam pareamento um a um por confiança e classe. O primeiro usa IoU 0,50. O segundo usa dez limiares entre 0,50 e 0,95. A avaliação usa confiança mínima 0,001 e até 100 detecções por imagem. [Cálculo de AP do Ultralytics](https://docs.ultralytics.com/reference/utils/metrics/)
- **Acurácia por imagem** conta imagens em que todas as caixas detectadas com confiança ≥ 0,25 correspondem às caixas anotadas, com classe correta, IoU ≥ 0,50 e quantidade igual.

O YOLOv8n parte de pesos COCO e seleciona o checkpoint com o validador nativo. Os outros cinco modelos usam uma cabeça Faster R-CNN comum com backbones pré-treinados em ImageNet. As tabelas usam o mesmo avaliador para os seis detectores completos. [YOLOv8](https://docs.ultralytics.com/models/yolov8/) · [Faster R-CNN](https://docs.pytorch.org/vision/0.24/_modules/torchvision/models/detection/faster_rcnn.html) · [Xception](https://huggingface.co/docs/timm/main/models/xception)

## Como treinar

Na raiz, com Linux, Python 3.13 e `uv`, disponibilize as pastas `images/` e `labels/` em `dataset/preparado/`. Os primeiros treinos obtêm os pesos iniciais e os guardam em `.cache/`.

```bash
uv sync --locked
uv run --locked python -m YOLOv8.treinar
uv run --locked python -m ResNet.treinar
uv run --locked python -m WideResNet.treinar
uv run --locked python -m InceptionV3.treinar
uv run --locked python -m MnasNet.treinar
uv run --locked python -m Xception.treinar
```

Cada treino grava `resultados/historico.csv`, `resultados/metricas.json` e o checkpoint em `resultados/treino-*/`. O JSON registra a configuração, a identificação do dataset e as métricas dos dois conjuntos de avaliação. O README atualiza a tabela ao fim de cada treino.

Para reconstruir a tabela a partir dos JSONs, rode `python -m comparacao.relatorio`. O Git acompanha o relatório, o manifesto e os resultados numéricos. As imagens, os rótulos, o cache e os pesos ficam locais. [Arquivos grandes no GitHub](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
