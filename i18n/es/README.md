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

## Qué encontré y cómo lo comprobé

### 1. Todo el cálculo está reconstruido, bit a bit
Las ecuaciones de [QWEN4.md](QWEN4.md) cubren cada paso, desde el embedding hasta los logits.

**Comprobación:** escribí un motor desde cero, [Demiurge](https://github.com/Aero-by-AI/demiurge), y lo comparé con el código de referencia en CPU de gufo 0.42 sobre el mismo archivo. 24 tokens reales, 63,326,236 valores, ni un solo bit distinto.

### 2. Quita 8 piezas entre miles y la respuesta cambia
Puedo señalar los módulos que empujan al modelo hacia una palabra.

**Comprobación:** quité los 8 módulos que había señalado, en 24 prompts reservados para la prueba. La respuesta cambió en 11. Quitar 8 módulos al azar la cambió en 2 de 120 intentos.

### 3. 16 heads de atención hacen casi todo el trabajo de recordar
De 160 heads, 16 cargan con la mayoría de los datos antiguos de una conversación.

**Comprobación:** oculté el contexto antiguo a todas las heads y luego se lo devolví solo a esas 16. Los tokens de datos correctos pasaron de 42.1% a 85.5%. El mejor grupo aleatorio de 16 llegó a 66.9%.

### 4. Su memoria en curso se reduce a la mitad en unos 12 tokens
30 de las 40 capas mantienen una memoria que decae. Los datos antiguos sobreviven a través de las otras 10.

**Comprobación:** leí en los pesos el decaimiento de las 960 heads de memoria (mediana de 20.8 tokens) y después lo medí en texto real (de 11.4 a 12.3). El texto acelera el olvido.

### 5. Una sola matriz puede apagar el modelo entero
`ple_key` pertenece a una tabla de consulta que se usa en una sola capa.

**Comprobación:** la puse en cero. Las respuestas correctas pasaron de 96 de 176 a 0 de 176.

### 6. El empujón más pequeño posible cambia 1 predicción de cada 6
Mueve el último bit de los valores de la capa 0 y cambia el 16% de las predicciones del siguiente token.

**Comprobación:** repetí el empujón en diez profundidades (1,019 tokens; las dos últimas en 418). El efecto se reduce capa a capa y llega a cero al final. Con la elección de experts congelada, baja unas 14 veces: el enrutado de experts es lo que lo amplifica.

### 7. Los dígitos tienen su propio lugar en el modelo
Cada dígito del 1 al 9 tiene una dimensión propia en el vocabulario de salida. La misma responde a `6`, `６` y `六百` (seiscientos).

**Comprobación:** comparé las 2,048 dimensiones con un control aleatorio. 774 destacan para tokens concretos.

## Las reglas detrás de cada número

1. **Comparar con el azar.** Las piezas que elegí tienen que superar a piezas tomadas al azar.
2. **Quitarlo y mirar.** Una pieza solo cuenta como causa si al sacarla cambia la respuesta.
3. **Probar con algo nuevo.** Los 24 prompts que juzgaron los 8 módulos no se usaron para construir el método.
4. **Publicarlo.** Las tablas de resultados están aquí, y el motor que hizo la comparación es público.

## La letra pequeña

- Lo de "los mismos bits" se comprobó en 24 tokens. El indexer de atención no arranca hasta los 2,052, así que esa parte se comparó en modelos de prueba pequeños.
- El 85.5% se mide mientras el modelo lee el texto correcto. Escribiendo libremente, esas 16 heads solas acertaron 15 de 36; todas las heads juntas acertaron 36 de 36.
- Todo esto vale para el archivo GGUF `Q8_0`.

**Aún abierto:** para qué sirve cada uno de los 4 streams, por qué `ple_key` es tan crítica y el camino completo de un dato desde la pregunta hasta la respuesta. El cálculo está reconstruido y comprobado en los caminos indicados arriba. El significado de cada parte no, ni en este ni en ningún otro modelo grande.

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
