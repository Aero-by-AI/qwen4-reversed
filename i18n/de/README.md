[English](../../README.md) · [中文](../zh/README.md) · [हिन्दी](../hi/README.md) · [Español](../es/README.md) · [العربية](../ar/README.md) · [Português](../pt/README.md) · [Hrvatski](../hr/README.md) · [Български](../bg/README.md) · [Italiano](../it/README.md) · **Deutsch**

<p align="center"><img src="../../banner.png" alt="Qwen4 Reversed: das aufgeschnittene Modell mit Embedding, PLE, Gated DeltaNet, Sparse Attention, MoE und LM head" width="100%"></p>

# Qwen4 Reversed

**Ich habe Qwen4-35B-A3B geöffnet, vom ersten Token bis zum letzten Logit.** Jeder Tensor hat eine bekannte rechnerische Rolle, die Gleichungen des Forward Pass sind aufgeschrieben, und auf den verglichenen Token liefert die nachgebaute Mathematik dieselben Bits wie eine Engine, die das Modell bereits ausgeführt hat.

| | |
|---|---|
| **882 von 882** | Tensoren identifiziert, 48,992,961,024 Bytes |
| **11,593** | interne Module katalogisiert |
| **63,326,236** | berechnete Werte verglichen, **0 abweichend** |

**[Qwen4 Explosionsansicht](https://aero-by-ai.github.io/qwen4-reversed/i18n/de/)**: Explosionsansicht von Qwen4-35B-A3B: der Turm aus 40 Layern, ein zerlegter Layer, die Karte jedes Moduls mit Gleichungen und Tensoren, die Zahlen pro Layer und 223 Befunde: gemessen, validiert, gescheitert und noch offen.

## Was ich gefunden habe und wie ich es geprüft habe

### 1. Die gesamte Berechnung ist nachgebaut, Bit für Bit
Die Gleichungen in [QWEN4.md](QWEN4.md) decken jeden Schritt ab, vom Embedding bis zu den Logits.

**Prüfung:** Ich habe eine Engine von Grund auf geschrieben, [Demiurge](https://github.com/Aero-by-AI/demiurge), und sie mit dem CPU-Referenzcode von gufo 0.42 auf derselben Datei verglichen. 24 echte Token, 63,326,236 Werte, kein einziges abweichendes Bit.

### 2. Entfernt man 8 Teile von Tausenden, ändert sich die Antwort
Ich kann auf die Module zeigen, die das Modell zu einem Wort schieben.

**Prüfung:** Ich habe die 8 Module entfernt, auf die ich gezeigt hatte, in 24 Prompts, die für den Test zurückgehalten waren. Die Antwort änderte sich in 11. Das Entfernen von 8 zufälligen Modulen änderte sie in 2 von 120 Versuchen.

### 3. 16 Attention-Heads erledigen den Großteil des Erinnerns
Von 160 Heads tragen 16 die meisten alten Fakten eines Gesprächs.

**Prüfung:** Ich habe den alten Kontext vor allen Heads verborgen und ihn dann nur diesen 16 zurückgegeben. Der Anteil korrekter Fakten-Token stieg von 42.1% auf 85.5%. Die beste zufällige Gruppe von 16 erreichte 66.9%.

### 4. Sein laufendes Gedächtnis verblasst in etwa 12 Token auf die Hälfte
30 der 40 Layer halten ein Gedächtnis, das zerfällt. Die alten Fakten überleben über die anderen 10.

**Prüfung:** Ich habe den Zerfall aller 960 Gedächtnis-Heads aus den Gewichten gelesen (Median 20.8 Token) und ihn dann auf echtem Text gemessen (11.4 bis 12.3). Der Text beschleunigt das Vergessen.

### 5. Eine einzige Matrix kann das ganze Modell lahmlegen
`ple_key` gehört zu einer Lookup-Tabelle, die in einem einzigen Layer verwendet wird.

**Prüfung:** Ich habe sie auf null gesetzt. Die korrekten Antworten fielen von 96 von 176 auf 0 von 176.

### 6. Der kleinstmögliche Stoß ändert 1 Vorhersage von 6
Verschiebt man das letzte Bit der Werte in Layer 0, ändern sich 16% der Next-Token-Vorhersagen.

**Prüfung:** Ich habe den Stoß in zehn Tiefen wiederholt (1,019 Token; die letzten zwei auf 418). Der Effekt schrumpft Layer für Layer und erreicht am Ende null. Bei eingefrorener Wahl der Experts sinkt er etwa um den Faktor 14: Das Expert-Routing ist es, was ihn verstärkt.

### 7. Ziffern haben ihren eigenen Platz im Modell
Jede Ziffer von 1 bis 9 hat eine eigene Dimension im Ausgabevokabular. Dieselbe reagiert auf `6`, `６` und `六百` (sechshundert).

**Prüfung:** Ich habe alle 2,048 Dimensionen mit einer Zufallskontrolle verglichen. 774 stechen für bestimmte Token heraus.

## Die Regeln hinter jeder Zahl

1. **Mit dem Zufall vergleichen.** Von mir gewählte Teile müssen zufällig gezogene Teile schlagen.
2. **Entfernen und nachsehen.** Ein Teil zählt nur dann als Ursache, wenn sein Entfernen die Antwort ändert.
3. **An Neuem testen.** Die 24 Prompts, die über die 8 Module geurteilt haben, wurden nicht zum Entwickeln der Methode benutzt.
4. **Veröffentlichen.** Die Ergebnistabellen sind hier, und die Engine, die den Vergleich durchgeführt hat, ist öffentlich.

## Das Kleingedruckte

- „Dieselben Bits“ wurde auf 24 Token geprüft. Der Attention-Indexer startet erst bei 2,052, deshalb wurde dieses Stück auf kleinen Testmodellen verglichen.
- Die 85.5% sind gemessen, während das Modell den korrekten Text liest. Beim freien Schreiben erreichten diese 16 Heads allein 15 von 36; alle Heads zusammen erreichten 36 von 36.
- All das gilt für die `Q8_0`-GGUF-Datei.

**Noch offen:** wofür jeder der 4 Streams da ist, warum `ple_key` so kritisch ist, und der vollständige Weg eines Fakts von der Frage zur Antwort. Die Berechnung ist nachgebaut und auf den oben aufgeführten Pfaden geprüft. Die Bedeutung jedes Teils ist es nicht, weder bei diesem noch bei irgendeinem anderen großen Modell.

## Was drin ist

| Ordner | Inhalt |
|---|---|
| [QWEN4.md](QWEN4.md) | die vollständige Architektur, Gleichungen und Messungen |
| [config](../../config), [tokenizer](../../tokenizer) | Einstellungen, alle 882 Tensoren, Vokabular, Chat-Template |
| [modules](../../modules) | die 11,593 Module und die Aufgabe jedes Tensortyps |
| [weights](../../weights) | originale Router-Keys und Zerfallsparameter |
| [ssm](../../ssm) | Gated DeltaNet: wie jeder Head vergisst |
| [attention](../../attention) | was jeder Head liest und zurückholt |
| [moe](../../moe) | die 10,240 Experts: Gewichte, Nutzung und bevorzugte Token |
| [hyper_connections](../../hyper_connections) | die 4 Streams, die das Modell durchqueren |
| [lens](../../lens), [embeddings](../../embeddings) | wann die Antwort lesbar wird und wo die Token liegen |
| [attribution](../../attribution), [numerics](../../numerics) | wer die Antwort schiebt und wie sich Fehler ausbreiten |

## Dieses Projekt unterstützen

Hilf mir, mein Labor, meine Experimente und diese Tools zu verbessern. Jede Spende fließt in Hardware, RAM und die Stromrechnung.

[![Mit PayPal spenden](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), nur über das Bitcoin-Netzwerk:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Sende mehr als 0.000005 BTC: Kleinere Beträge werden möglicherweise nicht gutgeschrieben.

**USDT, nur über BNB Smart Chain (BEP20):**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Sende mehr als 0.01 USDT: Kleinere Beträge werden möglicherweise nicht gutgeschrieben.

**USDT, nur über Tron (TRC20):**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Sende mehr als 0.01 USDT: Kleinere Beträge werden möglicherweise nicht gutgeschrieben.

## Lizenz

MIT für diese Arbeit. Die aus Qwen4 kopierten Dateien (Tokenizer, Chat-Template, Metadaten und Originalgewichte) behalten ihre Apache-2.0-Lizenz: siehe [NOTICE](../../NOTICE).

Erstellt von Josué Iñaki Pico (Aero-by-AI). Unabhängige Arbeit, ohne Verbindung zum Qwen-Team.
