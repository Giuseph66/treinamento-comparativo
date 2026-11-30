# Validação do dataset de detecção

Foram decodificados os 2.618 JPEGs de origem e conferidos os rótulos por imagem. A versão preparada contém 2.572 imagens, 2.580 caixas e seis IDs de classe. Os nomes oficiais das classes precisam ser informados. O arquivo `data.yaml` usa nomes provisórios. O validador de detecção do Ultralytics aceitou todos os pares de imagem e rótulo nas três partições.

| Partição | Imagens | Caixas | Grupos visuais |
| --- | ---: | ---: | ---: |
| Treino | 2.059 | 2.066 | 1.484 |
| Validação | 254 | 255 | 202 |
| Teste | 259 | 259 | 175 |

| ID da classe | Treino | Validação | Teste |
| --- | ---: | ---: | ---: |
| 0 | 302 | 37 | 38 |
| 1 | 429 | 53 | 54 |
| 2 | 326 | 40 | 41 |
| 3 | 285 | 35 | 36 |
| 4 | 398 | 49 | 50 |
| 5 | 319 | 40 | 40 |

## Particionamento

- Divisão aproximada de 80%/10%/10%, estratificada pelas classes e com semente 42. Para atingir os tamanhos por classe mantendo os grupos juntos, 88 imagens elegíveis da validação original foram para treino e 92 do treino original foram para validação ou teste.
- Foram identificados 35 pares idênticos por conteúdo, 14 deles cruzando as pastas originais. A similaridade ≥ 0,965 apontou 308 pares entre as pastas originais, entre eles os 14 idênticos.
- O agrupamento usa componentes conexos pela similaridade cosseno de miniaturas RGB de 40 × 30, centradas por canal, e pela igualdade de SHA-256 dos pixels. Identificadores de espécimes estão ausentes. O agrupamento reduz vazamento entre fotos detectadas como semelhantes, e vistas diferentes do mesmo espécime podem permanecer.
- Use treino para ajuste de pesos, validação para selecionar o checkpoint e teste para a avaliação final.

## Anotações

- Cada linha segue o formato YOLO de detecção, com ID, centro, largura e altura normalizados. Foram corrigidos arredondamentos nas bordas em 220 caixas da versão preparada.
- Na amostra visual, algumas caixas cobrem asas ou outras partes. Oito imagens de origem têm duas caixas. Confira o escopo das anotações caso o alvo seja sempre a abelha inteira.
- A imagem `valid/imagem_1565.jpg` contém uma abelha visível e veio sem rótulo. Foi excluída da versão preparada.
- Para 25 pares idênticos com IoU entre caixas ≥ 0.90, foi escolhida uma cópia, priorizando o treino de origem e, em seguida, o menor número no nome.
- Em 10 pares idênticos com IoU inferior, ambas as cópias foram excluídas (20 arquivos) até revisão. O manifesto registra a IoU e o motivo por arquivo.

O manifesto registra cada origem, sua partição final, o SHA-256, o grupo visual e as exclusões. As imagens preparadas usam hard links para os JPEGs originais. Os rótulos preparados são arquivos próprios. A amostra mostra anotações de origem e a imagem sem rótulo.
