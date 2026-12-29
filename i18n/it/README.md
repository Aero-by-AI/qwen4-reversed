[English](../../README.md) · [中文](../zh/README.md) · [हिन्दी](../hi/README.md) · [Español](../es/README.md) · [العربية](../ar/README.md) · [Português](../pt/README.md) · [Hrvatski](../hr/README.md) · [Български](../bg/README.md) · **Italiano** · [Deutsch](../de/README.md)

<p align="center"><img src="../../banner.png" alt="Qwen4 Reversed: the model sliced open, showing embedding, PLE, Gated DeltaNet, sparse attention, MoE and LM head" width="100%"></p>

# Qwen4 Reversed

**Ho aperto Qwen4-35B-A3B dal primo token all'ultimo logit.** Ogni tensore ha un ruolo computazionale noto, le equazioni del forward pass sono scritte, e sui token confrontati i calcoli ricostruiti danno gli stessi bit di un engine che eseguiva già il modello.

| | |
|---|---|
| **882 of 882** | tensori identificati, 48,992,961,024 byte |
| **11,593** | moduli interni catalogati |
| **63,326,236** | valori calcolati confrontati, **0 diversi** |

**[Vista esplosa di Qwen4](https://aero-by-ai.github.io/qwen4-reversed/i18n/it/)**: Vista esplosa di Qwen4-35B-A3B: la torre dei 40 layer, un layer smontato, la scheda di ogni modulo con equazioni e tensori, i numeri per layer e 223 risultati: misurati, validati, falliti e ancora aperti.

## Cosa ho trovato e come l'ho verificato

### 1. L'intero calcolo è ricostruito, bit per bit
Le equazioni in [QWEN4.md](QWEN4.md) coprono ogni passo, dall'embedding ai logit.

**Verifica:** ho scritto un engine da zero, [Demiurge](https://github.com/Aero-by-AI/demiurge), e l'ho confrontato con il codice di riferimento su CPU di gufo 0.42 sullo stesso file. 24 token veri, 63,326,236 valori, non un bit diverso.

### 2. Togli 8 parti su migliaia e la risposta cambia
So indicare i moduli che spingono il modello verso una parola.

**Verifica:** ho rimosso gli 8 moduli che avevo indicato, in 24 prompt tenuti da parte per il test. La risposta è cambiata in 11. Rimuovendo 8 moduli a caso è cambiata in 2 tentativi su 120.

### 3. 16 head di attenzione fanno la maggior parte del lavoro di memoria
Su 160 head, 16 portano la maggior parte dei fatti vecchi di una conversazione.

**Verifica:** ho nascosto il contesto vecchio a tutte le head, poi l'ho restituito solo a quelle 16. I token fattuali corretti sono passati da 42.1% a 85.5%. Il miglior gruppo casuale di 16 è arrivato a 66.9%.

### 4. La sua memoria di lavoro si dimezza in circa 12 token
30 dei 40 layer tengono una memoria che decade. I fatti vecchi sopravvivono attraverso gli altri 10.

**Verifica:** ho letto dai pesi il decadimento di tutte le 960 head di memoria (mediana 20.8 token), poi l'ho misurato su testo reale (da 11.4 a 12.3). Il testo accelera l'oblio.

### 5. Una sola matrice può spegnere l'intero modello
`ple_key` appartiene a una tabella di lookup usata in un solo layer.

**Verifica:** l'ho azzerata. Le risposte corrette sono passate da 96 su 176 a 0 su 176.

### 6. La più piccola spinta possibile cambia 1 previsione su 6
Sposta l'ultimo bit dei valori nel layer 0 e cambia il 16% delle previsioni del token successivo.

**Verifica:** ho ripetuto la spinta a dieci profondità (1,019 token; le ultime due su 418). L'effetto si riduce layer dopo layer e arriva a zero alla fine. Con la scelta degli expert congelata, cala di circa 14 volte: è il routing degli expert ad amplificarlo.

### 7. Le cifre hanno un posto tutto loro nel modello
Ogni cifra da 1 a 9 ha una dimensione propria nel vocabolario di output. La stessa risponde a `6`, `６` e `六百` (seicento).

**Verifica:** ho confrontato tutte le 2,048 dimensioni con un controllo casuale. 774 spiccano per token specifici.

## Le regole dietro ogni numero

1. **Confronta con il caso.** Le parti scelte da me devono battere parti prese a caso.
2. **Toglila e guarda.** Una parte conta come causa solo se toglierla cambia la risposta.
3. **Prova su qualcosa di nuovo.** I 24 prompt che hanno giudicato gli 8 moduli non sono stati usati per costruire il metodo.
4. **Pubblica.** Le tabelle dei risultati sono qui, e l'engine che ha fatto il confronto è pubblico.

## Le note in piccolo

- "Stessi bit" è stato verificato su 24 token. L'indexer dell'attenzione parte solo da 2,052, quindi quel pezzo è stato confrontato su piccoli modelli di prova.
- Il valore di 85.5% è misurato mentre il modello legge il testo corretto. Scrivendo liberamente, quelle 16 head da sole hanno ottenuto 15 su 36; tutte le head insieme 36 su 36.
- Tutto questo vale per il file GGUF `Q8_0`.

**Ancora aperto:** a cosa serve ciascuno dei 4 stream, perché `ple_key` è così critica, e il percorso completo di un fatto dalla domanda alla risposta. Il calcolo è ricostruito e verificato sui percorsi elencati sopra. Il significato di ogni parte no, né per questo né per nessun altro modello grande.

## Cosa c'è dentro

| Cartella | Contenuto |
|---|---|
| [QWEN4.md](QWEN4.md) | architettura completa, equazioni e misure |
| [config](../../config), [tokenizer](../../tokenizer) | impostazioni, tutti gli 882 tensori, vocabolario, chat template |
| [modules](../../modules) | gli 11,593 moduli e il compito di ogni tipo di tensore |
| [weights](../../weights) | router key originali e parametri di decadimento |
| [ssm](../../ssm) | Gated DeltaNet: come dimentica ogni head |
| [attention](../../attention) | cosa legge e riporta ogni head |
| [moe](../../moe) | i 10,240 expert: pesi, uso e token preferiti |
| [hyper_connections](../../hyper_connections) | i 4 stream che attraversano il modello |
| [lens](../../lens), [embeddings](../../embeddings) | quando la risposta diventa leggibile e dove stanno i token |
| [attribution](../../attribution), [numerics](../../numerics) | chi spinge la risposta e come si propagano gli errori |

## Sostieni il progetto

Aiutami a migliorare il mio laboratorio, i miei esperimenti e questi strumenti. Ogni donazione va in attrezzatura, RAM e bolletta della luce.

[![Dona con PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), solo rete Bitcoin:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Invia più di 0.000005 BTC: importi inferiori potrebbero non essere accreditati.

**USDT, solo BNB Smart Chain (BEP20):**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Invia più di 0.01 USDT: importi inferiori potrebbero non essere accreditati.

**USDT, solo Tron (TRC20):**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Invia più di 0.01 USDT: importi inferiori potrebbero non essere accreditati.

## Licenza

MIT per questo lavoro. I file copiati da Qwen4 (tokenizer, chat template, metadati e pesi originali) mantengono la loro licenza Apache-2.0: vedi [NOTICE](../../NOTICE).

Realizzato da Josué Iñaki Pico (Aero-by-AI). Lavoro indipendente, non affiliato al team Qwen.
