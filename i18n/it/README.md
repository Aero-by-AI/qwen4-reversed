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

<a id="about-the-method"></a>

## Sul metodo: sperimentazione esplorativa

Gli studi e le prove di questo repository sono fatti per *sperimentazione esplorativa*: partono da un concetto iniziale, non dalla teoria già pronta, e seguono ciò che gli esperimenti mostrano. Non si può arrivare in un posto completamente nuovo con un manuale che dice già com'è la strada e come funziona.

Per questo troverai nomi fantasiosi e analogie in mezzo a parti scientifiche, a volte per cose che hanno già un nome tecnico. Qui, per esempio, la *memoria di lavoro* è lo stato che decade nei layer Gated DeltaNet. Il nome mostra come è stata esplorata l'idea. A sostenere ogni risultato sono le misure, i controlli e i limiti scritti accanto.

## Cosa ho trovato e come l'ho verificato

### 1. Il forward pass è ricostruito, bit per bit dove è stato confrontato
Le equazioni in [QWEN4.md](QWEN4.md) coprono il forward pass, dall'embedding ai logit.

**Verifica:** ho scritto un engine da zero, [Demiurge](https://github.com/Aero-by-AI/demiurge), e l'ho confrontato con il codice di riferimento su CPU di gufo 0.42 sullo stesso file. 24 token veri, 63,326,236 valori, non un bit diverso.

### 2. Togli 8 parti scelte su migliaia e la risposta cambia in 11 prompt su 24
Il metodo indica moduli che pesano sulla parola finale più di moduli presi a caso.

**Verifica:** ho rimosso gli 8 moduli che avevo indicato, in 24 prompt tenuti da parte per il test. La risposta è cambiata in 11. Rimuovendo 8 moduli a caso è cambiata in 2 tentativi su 120.

### 3. 16 head di attenzione recuperano la maggior parte dei fatti vecchi mentre il modello legge
Su 160 head, restituire il contesto vecchio a 16 di esse recupera la maggior parte dei fatti vecchi di una conversazione, mentre il modello legge un testo dato.

**Verifica:** ho nascosto il contesto vecchio a tutte le head, poi l'ho restituito solo a quelle 16. I token fattuali corretti sono passati da 42.1% a 85.5%. Il migliore di 3 gruppi casuali di 16, estratti negli stessi layer, è arrivato a 66.9%.

### 4. Nella head mediana, la memoria di lavoro si dimezza in circa 12 token
30 dei 40 layer tengono una memoria che decade. Nel readout misurato, i token più vecchi arrivano soprattutto attraverso l'attenzione degli altri 10.

**Verifica:** ho letto dai pesi il decadimento di tutte le 960 head di memoria (mediana 20.8 token), poi l'ho misurato su quattro testi reali da 77 a 211 token (da 10.8 a 12.3). Sul testo, l'oblio è più veloce di quanto dicano i soli pesi.

### 5. Azzerare una sola matrice toglie tutte le risposte giuste
`ple_key` è la key projection del PLE, una tabella di lookup usata in un solo layer.

**Verifica:** l'ho azzerata. Le risposte corrette sono passate da 96 su 176 a 0 su 176. Azzerare `ple_value`, la proiezione accanto, ne ha lasciate 16.

### 6. Una spinta sull'ultimo bit nel layer 0 cambia 1 previsione su 6
Sposta l'ultimo bit dei valori nel layer 0 e cambia il 16% delle previsioni del token successivo, su una sequenza di 1,019 token.

**Verifica:** ho ripetuto la spinta a dieci profondità (1,019 token; le ultime due su 418). L'effetto si riduce con la profondità ed è registrato come zero all'ultimo layer. Con la scelta degli expert congelata, in quella run cala di circa 14 volte: la maggior parte dell'amplificazione viene dal routing degli expert.

### 7. Le cifre si allineano con dimensioni proprie nella tabella di output
Nei pesi del vocabolario di output, ogni cifra da 1 a 9 si allinea con una dimensione propria. La stessa risponde a `6`, `６` e `六百` (seicento).

**Verifica:** ho confrontato tutte le 2,048 dimensioni con un controllo casuale. 774 spiccano per token specifici. Questo è letto dai pesi; se il modello usi quelle dimensioni per scrivere cifre non è stato testato.

### 8. Un numero che il modello ha calcolato ma mai scritto serve al calcolo successivo
Prendi il risultato dallo stato al layer 36, sostituiscilo con il più simile fra 27 vettori di numeri noti, rimettilo al layer 14 e il modello lo usa nel passo successivo.

**Verifica:** due passi di fila senza scrivere nulla in mezzo, su 36 problemi nuovi: 25 giusti, 13 senza la sostituzione, 0 saltando il secondo passo. Ho preparato io ogni passo; il modello non li concatena da solo. Portare uno stato da un layer tardo a uno precedente è già noto come [back-patching](https://arxiv.org/abs/2406.12775).

### 9. Il risultato di una piccola somma è scritto dagli expert dei layer da 31 a 33
Succede su un solo token: l'a capo subito dopo `assistant`. La sottrazione e il conteggio dei mesi usano lo stesso punto.

**Verifica:** su quel token ho scambiato fra due somme ciò che scrivono gli expert dei layer 32 e 33, 68 volte. La probabilità è passata al risultato dell'altra somma nel 79% dei casi, contro il 7% con una direzione casuale, e il modello ha scritto quell'altro risultato nel 37%. Scambiare la memoria ricorrente degli stessi layer ha dato il 10%. Un test successivo con numeri più piccoli ha mostrato che il layer 31 fa già parte del lavoro.

### 10. Con il solo stato ricorrente di una run precedente, un testo nuovo torna allo stesso argomento
Il testo nuovo comincia dal token iniziale con lo stato Gated DeltaNet e della convoluzione di una run precedente: niente testo, niente cache dell'attenzione, niente lettura degli n-gram.

**Verifica:** tre lettori alla cieca, che erano modelli linguistici, hanno abbinato 15 testi nuovi alle run da cui venivano. Ne hanno indovinati 12; il caso è 5. Il passaggio copiato più lungo aveva 9 parole. Lo stato trattiene anche: 7 su 15 sono rimasti bloccati in un ciclo o in una lista, contro 3 su 16 senza. Un solo giro.

### 11. Le head che dimenticano subito hanno una gemella che ricorda
In un layer ricorrente, le head h e h+16 condividono la stessa query e la stessa key. 25 delle 960 head conservano meno dell'1% a ogni token, e in 24 di queste coppie la gemella conserva più del 97%.

**Verifica:** gemelle estratte a caso nello stesso layer danno 12.8 in media e 20 al massimo, in 4,000 estrazioni. È la parte fissa del decadimento, letta dai pesi. Togliere le coppie sull'ultimo token di 24 testi non ha peggiorato le risposte, quindi non si sa a cosa servano.

### 12. Una parola scritta in binario diventa il suo significato fra i layer 12 e 14
Ho scritto parole inglesi solo in bit. All'ultimo bit, lo stato è più vicino alla traduzione portoghese della parola.

**Verifica:** succede per il 10% di 48 parole al layer 12, il 23% al layer 13 e il 50% al layer 14. Con le lettere fuori ordine è il 15% al layer 14; il caso è 2%. Questo legge lo stato e non dimostra che il modello lo usi.

### 13. Un testo che ascolta la memoria di un altro smette di ripeterlo
Due liste vengono scritte fianco a fianco. All'inizio di ogni parola, le head di una leggono anche la memoria ricorrente dell'altra.

**Verifica:** 24 liste nuove. Voci che l'altra lista aveva già detto: 15 su 136 senza ascoltare, 3 su 132 ascoltando, 15 su 134 con le head mescolate e una spinta simile. Il primo giro ha mancato per una parola malformata il limite che avevo fissato; questa è la ripetizione dopo due correzioni. Sono state provate solo liste, e spesso le due dicono la stessa voce nello stesso momento.

## Le regole dietro le affermazioni causali

1. **Confronta con il caso.** Le parti scelte da me devono battere parti prese a caso.
2. **Toglila e guarda.** Una parte conta come causa solo se toglierla cambia la risposta o il suo margine.
3. **Prova su qualcosa di nuovo.** I 24 prompt che hanno giudicato gli 8 moduli non sono stati usati per costruire il metodo.
4. **Pubblica.** Le tabelle dei risultati sono qui (aggregate; non tutti i risultati per singolo prompt sono pubblicati), e l'engine che ha fatto il confronto è pubblico.

## Le note in piccolo

- "Stessi bit" è stato verificato su 24 token. L'indexer dell'attenzione parte solo da 2,052, quindi quel pezzo è stato confrontato su piccoli modelli di prova.
- Il valore di 85.5% è misurato mentre il modello legge il testo corretto. Scrivendo liberamente, quelle 16 head da sole hanno ottenuto 15 su 36; tutte le head tranne quelle 16 hanno ottenuto 34 su 36; tutte le head insieme 36 su 36.
- Il test degli 8 moduli copre i moduli che agiscono sull'ultimo token. Rimuovere 8 moduli che agiscono sui token precedenti non ha battuto le estrazioni casuali.
- Tutto questo vale per il file GGUF `Q8_0`. `Q8_0` dà il nome alla variante: dei suoi 882 tensori, 424 sono Q8_0, 324 F32, 133 BF16 e 1 IQ4_NL.
- I risultati da 8 a 13 vengono da campioni piccoli, quasi sempre con il ragionamento spento, e le loro tabelle non sono ancora in questo repository. Ho cercato e non ho trovato questi sei risultati pubblicati altrove; questo non prova che nessuno li abbia.

**Ancora aperto:** a cosa serve ciascuno dei 4 stream, perché `ple_key` è così critica, e il percorso completo di un fatto dalla domanda alla risposta. Il calcolo è ricostruito e verificato sui percorsi elencati sopra. Il significato di ogni parte no.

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
