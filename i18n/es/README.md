[English](../../README.md) · [中文](../zh/README.md) · [हिन्दी](../hi/README.md) · **Español** · [العربية](../ar/README.md) · [Português](../pt/README.md) · [Hrvatski](../hr/README.md) · [Български](../bg/README.md) · [Italiano](../it/README.md) · [Deutsch](../de/README.md)

<p align="center"><img src="../../banner.png" alt="Qwen4 Reversed: el modelo abierto en corte, con embedding, PLE, Gated DeltaNet, sparse attention, MoE y LM head" width="100%"></p>

# Qwen4 Reversed

**Abrí Qwen4-35B-A3B desde el primer token hasta el último logit.** Cada tensor tiene una función computacional conocida, las ecuaciones del forward pass están escritas, y en los tokens comparados las cuentas reconstruidas dan los mismos bits que un motor que ya ejecutaba el modelo.

| | |
|---|---|
| **882 de 882** | tensores identificados, 48,992,961,024 bytes |
| **11,593** | módulos internos catalogados |
| **63,326,236** | valores calculados comparados, **0 distintos** |

**[Qwen4 en vista explosionada](https://aero-by-ai.github.io/qwen4-reversed/i18n/es/)**: Vista explosionada de Qwen4-35B-A3B: la torre de 40 capas, una capa desmontada, la ficha de cada módulo con sus ecuaciones y tensores, las cifras por capa y 223 hallazgos: medidos, validados, fallidos y aún abiertos.

<a id="about-the-method"></a>

## Sobre el método: experimentación exploratoria

Los estudios y las pruebas de este repositorio se hacen por *experimentación exploratoria*: parten de un concepto inicial, no de la teoría ya hecha, y siguen lo que muestran los experimentos. No se puede llegar a un lugar completamente nuevo con un manual que ya dice cómo es el camino y cómo funciona.

Por eso encontrarás nombres fantasiosos y analogías en medio de partes científicas, a veces para cosas que ya tienen un nombre técnico. Aquí, por ejemplo, la *memoria en curso* es el estado que decae en las capas Gated DeltaNet. El nombre muestra cómo se exploró la idea. Lo que sostiene cada resultado son las mediciones, los controles y los límites escritos junto a él.

## Qué encontré y cómo lo comprobé

### 1. El forward pass está reconstruido, bit a bit donde se comparó
Las ecuaciones de [QWEN4.md](QWEN4.md) cubren el forward pass, desde el embedding hasta los logits.

**Comprobación:** escribí un motor desde cero, [Demiurge](https://github.com/Aero-by-AI/demiurge), y lo comparé con el código de referencia en CPU de gufo 0.42 sobre el mismo archivo. 24 tokens reales, 63,326,236 valores, ni un solo bit distinto.

### 2. Quita 8 piezas elegidas entre miles y la respuesta cambia en 11 de 24 prompts
El método señala módulos que pesan en la palabra final más que los módulos al azar.

**Comprobación:** quité los 8 módulos que había señalado, en 24 prompts reservados para la prueba. La respuesta cambió en 11. Quitar 8 módulos al azar la cambió en 2 de 120 intentos.

### 3. 16 heads de atención recuperan la mayoría de los datos antiguos mientras el modelo lee
De 160 heads, devolver el contexto antiguo a 16 de ellas recupera la mayoría de los datos antiguos de una conversación, mientras el modelo lee un texto dado.

**Comprobación:** oculté el contexto antiguo a todas las heads y luego se lo devolví solo a esas 16. Los tokens de datos correctos pasaron de 42.1% a 85.5%. El mejor de 3 grupos aleatorios de 16, sorteados en las mismas capas, llegó a 66.9%.

### 4. En la head mediana, la memoria en curso se reduce a la mitad en unos 12 tokens
30 de las 40 capas mantienen una memoria que decae. En el readout medido, los tokens más antiguos llegan sobre todo por la atención de las otras 10.

**Comprobación:** leí en los pesos el decaimiento de las 960 heads de memoria (mediana de 20.8 tokens) y después lo medí en cuatro textos reales de 77 a 211 tokens (de 10.8 a 12.3). En texto, el olvido es más rápido de lo que dicen los pesos por sí solos.

### 5. Poner en cero una sola matriz quita todas las respuestas correctas
`ple_key` es la proyección key del PLE, una tabla de consulta que se usa en una sola capa.

**Comprobación:** la puse en cero. Las respuestas correctas pasaron de 96 de 176 a 0 de 176. Poner en cero `ple_value`, la proyección de al lado, dejó 16.

### 6. Un empujón en el último bit de la capa 0 cambia 1 predicción de cada 6
Mueve el último bit de los valores de la capa 0 y cambia el 16% de las predicciones del siguiente token, en una secuencia de 1,019 tokens.

**Comprobación:** repetí el empujón en diez profundidades (1,019 tokens; las dos últimas en 418). El efecto se reduce con la profundidad y queda registrado como cero en la última capa. Con la elección de experts congelada, baja unas 14 veces en esa ejecución: la mayor parte de la amplificación viene del enrutado de experts.

### 7. Los dígitos se alinean con dimensiones propias en la tabla de salida
En los pesos del vocabulario de salida, cada dígito del 1 al 9 se alinea con una dimensión propia. La misma responde a `6`, `６` y `六百` (seiscientos).

**Comprobación:** comparé las 2,048 dimensiones con un control aleatorio. 774 destacan para tokens concretos. Esto se lee de los pesos; no se probó si el modelo usa esas dimensiones para escribir dígitos.

### 8. Un número que el modelo calculó pero nunca escribió sirve para el cálculo siguiente
Toma el resultado del estado en la capa 36, cámbialo por el más parecido de 27 vectores de números conocidos, devuélvelo en la capa 14 y el modelo lo usa en el paso siguiente.

**Comprobación:** dos pasos seguidos sin escribir nada en medio, en 36 problemas nuevos: 25 correctos, 13 sin el cambio, 0 al saltar el segundo paso. Yo preparé cada paso; el modelo no los encadena solo. Llevar un estado de una capa tardía a una anterior ya se conoce como [back-patching](https://arxiv.org/abs/2406.12775).

### 9. El resultado de una suma pequeña lo escriben los experts de las capas 31 a 33
Ocurre en un solo token: el salto de línea justo después de `assistant`. La resta y el conteo de meses usan el mismo lugar.

**Comprobación:** en ese token intercambié lo que escriben los experts de las capas 32 y 33 entre dos sumas, 68 veces. La probabilidad pasó al resultado de la otra suma en el 79% de los casos, frente al 7% con una dirección aleatoria, y el modelo escribió ese otro resultado en el 37%. Intercambiar la memoria recurrente de las mismas capas dio 10%. Una prueba posterior con números más pequeños mostró que la capa 31 ya hace parte del trabajo.

### 10. Solo con el estado recurrente de una ejecución anterior, un texto nuevo vuelve al mismo tema
El texto nuevo empieza en el token inicial con el estado de Gated DeltaNet y de la convolución de una ejecución anterior: sin texto, sin caché de atención y sin consulta de n-gram.

**Comprobación:** tres lectores ciegos, que eran modelos de lenguaje, emparejaron 15 textos nuevos con las ejecuciones de las que venían. Acertaron 12; el azar es 5. El pasaje copiado más largo tuvo 9 palabras. El estado también atrapa: 7 de 15 se quedaron en un bucle o una lista, frente a 3 de 16 sin él. Una sola ronda.

### 11. Las heads que olvidan al instante tienen una gemela que recuerda
En una capa recurrente, las heads h y h+16 comparten la misma query y la misma key. 25 de las 960 heads conservan menos del 1% en cada token, y en 24 de esos pares la gemela conserva más del 97%.

**Comprobación:** gemelas sorteadas en la misma capa dan 12.8 de media y 20 como máximo, en 4,000 sorteos. Es la parte fija del decaimiento, leída de los pesos. Quitar los pares en el último token de 24 textos no empeoró las respuestas, así que no se sabe para qué sirven.

### 12. Una palabra escrita en binario se convierte en su significado entre las capas 12 y 14
Escribí palabras en inglés solo en bits. En el último bit, el estado queda más cerca de la traducción de la palabra al portugués.

**Comprobación:** ocurre en el 10% de 48 palabras en la capa 12, el 23% en la 13 y el 50% en la 14. Con las letras desordenadas es el 15% en la capa 14; el azar es 2%. Esto lee el estado y no demuestra que el modelo lo use.

### 13. Un texto que oye la memoria de otro deja de repetirlo
Dos listas se escriben lado a lado. Al comienzo de cada palabra, las heads de una leen también la memoria recurrente de la otra.

**Comprobación:** 24 listas nuevas. Elementos que la otra lista ya había dicho: 15 de 136 sin oír, 3 de 132 oyendo, 15 de 134 con las heads barajadas y un empuje parecido. La primera ronda no cumplió, por una palabra mal formada, el límite que yo había fijado; esta es la repetición tras dos arreglos. Solo se probaron listas, y a menudo las dos dicen el mismo elemento al mismo tiempo.

## Las reglas detrás de las afirmaciones causales

1. **Comparar con el azar.** Las piezas que elegí tienen que superar a piezas tomadas al azar.
2. **Quitarlo y mirar.** Una pieza solo cuenta como causa si al sacarla cambia la respuesta o su margen.
3. **Probar con algo nuevo.** Los 24 prompts que juzgaron los 8 módulos no se usaron para construir el método.
4. **Publicarlo.** Las tablas de resultados están aquí (agregadas; no se publica cada resultado por prompt), y el motor que hizo la comparación es público.

## La letra pequeña

- Lo de "los mismos bits" se comprobó en 24 tokens. El indexer de atención no arranca hasta los 2,052, así que esa parte se comparó en modelos de prueba pequeños.
- El 85.5% se mide mientras el modelo lee el texto correcto. Escribiendo libremente, esas 16 heads solas acertaron 15 de 36; todas las heads menos esas 16 acertaron 34 de 36; todas las heads juntas acertaron 36 de 36.
- La prueba de los 8 módulos abarca módulos que actúan sobre el último token. Quitar 8 módulos que actúan sobre tokens anteriores no superó a los sorteos aleatorios.
- Todo esto vale para el archivo GGUF `Q8_0`. `Q8_0` nombra la variante: de sus 882 tensores, 424 son Q8_0, 324 F32, 133 BF16 y 1 IQ4_NL.
- Los hallazgos 8 a 13 vienen de muestras pequeñas, casi siempre con el razonamiento apagado, y sus tablas de resultados aún no están en este repositorio. Busqué y no encontré estos seis resultados publicados en otro lugar; eso no prueba que nadie los tenga.

**Aún abierto:** para qué sirve cada uno de los 4 streams, por qué `ple_key` es tan crítica y el camino completo de un dato desde la pregunta hasta la respuesta. El cálculo está reconstruido y comprobado en los caminos indicados arriba. El significado de cada parte no.

## Qué hay dentro

| Carpeta | Contenido |
|---|---|
| [QWEN4.md](QWEN4.md) | la arquitectura completa, ecuaciones y mediciones |
| [config](../../config), [tokenizer](../../tokenizer) | ajustes, los 882 tensores, vocabulario, chat template |
| [modules](../../modules) | los 11,593 módulos y la función de cada tipo de tensor |
| [weights](../../weights) | router keys originales y parámetros de decaimiento |
| [ssm](../../ssm) | Gated DeltaNet: cómo olvida cada head |
| [attention](../../attention) | qué lee y qué trae de vuelta cada head |
| [moe](../../moe) | los 10,240 experts: pesos, uso y tokens preferidos |
| [hyper_connections](../../hyper_connections) | los 4 streams que cruzan el modelo |
| [lens](../../lens), [embeddings](../../embeddings) | cuándo se puede leer la respuesta y dónde viven los tokens |
| [attribution](../../attribution), [numerics](../../numerics) | quién empuja la respuesta y cómo se propagan los errores |

## Apoya este proyecto

Ayúdame a mejorar mi laboratorio, mis experimentos y estas herramientas. Cada donación se destina a equipos, RAM y la factura de la luz.

[![Donar con PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), solo por la red Bitcoin:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Envía más de 0.000005 BTC: es posible que las cantidades menores no se acrediten.

**USDT, solo por BNB Smart Chain (BEP20):**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Envía más de 0.01 USDT: es posible que las cantidades menores no se acrediten.

**USDT, solo por Tron (TRC20):**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Envía más de 0.01 USDT: es posible que las cantidades menores no se acrediten.

## Licencia

MIT para este trabajo. Los archivos copiados de Qwen4 (tokenizer, chat template, metadatos y pesos originales) conservan su licencia Apache-2.0: ver [NOTICE](../../NOTICE).

Hecho por Josué Iñaki Pico (Aero-by-AI). Trabajo independiente, sin afiliación con el equipo de Qwen.
