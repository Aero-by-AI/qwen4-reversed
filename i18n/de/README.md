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

<a id="about-the-method"></a>

## Zur Methode: exploratives Experimentieren

Die Studien und Tests in diesem Repository entstehen durch *exploratives Experimentieren*: Sie gehen von einem ersten Konzept aus, nicht von fertiger Theorie, und folgen dem, was die Experimente zeigen. Man kann keinen völlig neuen Ort erreichen, wenn man ein Handbuch hat, das schon sagt, wie der Weg aussieht und wie er funktioniert.

Deshalb findest du mitten in wissenschaftlichen Teilen fantasievolle Namen und Analogien, manchmal für Dinge, die bereits einen Fachbegriff haben. Hier zum Beispiel: Das *laufende Gedächtnis* ist der abklingende Zustand der Gated-DeltaNet-Schichten. Der Name zeigt, wie die Idee erkundet wurde. Was jedes Ergebnis trägt, sind die Messungen, Kontrollen und Grenzen, die daneben stehen.

## Was ich gefunden habe und wie ich es geprüft habe

### 1. Der Forward Pass ist nachgebaut, Bit für Bit, wo verglichen
Die Gleichungen in [QWEN4.md](QWEN4.md) decken den Forward Pass ab, vom Embedding bis zu den Logits.

**Prüfung:** Ich habe eine Engine von Grund auf geschrieben, [Demiurge](https://github.com/Aero-by-AI/demiurge), und sie mit dem CPU-Referenzcode von gufo 0.42 auf derselben Datei verglichen. 24 echte Token, 63,326,236 Werte, kein einziges abweichendes Bit.

### 2. Entfernt man 8 ausgewählte Teile von Tausenden, ändert sich die Antwort in 11 von 24 Prompts
Die Methode zeigt auf Module, die stärker auf das endgültige Wort wirken als zufällige.

**Prüfung:** Ich habe die 8 Module entfernt, auf die ich gezeigt hatte, in 24 Prompts, die für den Test zurückgehalten waren. Die Antwort änderte sich in 11. Das Entfernen von 8 zufälligen Modulen änderte sie in 2 von 120 Versuchen.

### 3. 16 Attention-Heads holen die meisten alten Fakten zurück, während das Modell liest
Gibt man von 160 Heads den alten Kontext an 16 zurück, werden die meisten alten Fakten eines Gesprächs zurückgeholt, während das Modell einen vorgegebenen Text liest.

**Prüfung:** Ich habe den alten Kontext vor allen Heads verborgen und ihn dann nur diesen 16 zurückgegeben. Der Anteil korrekter Fakten-Token stieg von 42.1% auf 85.5%. Die beste von 3 zufälligen Gruppen von 16, in denselben Layern gezogen, erreichte 66.9%.

### 4. Im Median-Head verblasst das laufende Gedächtnis in etwa 12 Token auf die Hälfte
30 der 40 Layer halten ein Gedächtnis, das zerfällt. Im gemessenen Readout kommen ältere Token überwiegend über die Attention der anderen 10.

**Prüfung:** Ich habe den Zerfall aller 960 Gedächtnis-Heads aus den Gewichten gelesen (Median 20.8 Token) und ihn dann auf vier echten Texten mit 77 bis 211 Token gemessen (10.8 bis 12.3). Auf Text geht das Vergessen schneller, als die Gewichte allein sagen.

### 5. Das Nullsetzen einer einzigen Matrix nimmt jede richtige Antwort weg
`ple_key` ist die Key-Projektion des PLE, einer Lookup-Tabelle, die in einem einzigen Layer verwendet wird.

**Prüfung:** Ich habe sie auf null gesetzt. Die korrekten Antworten fielen von 96 von 176 auf 0 von 176. Das Nullsetzen von `ple_value`, der Projektion daneben, ließ 16 übrig.

### 6. Ein Stoß am letzten Bit in Layer 0 ändert 1 Vorhersage von 6
Verschiebt man das letzte Bit der Werte in Layer 0, ändern sich 16% der Next-Token-Vorhersagen, auf einer Sequenz von 1,019 Token.

**Prüfung:** Ich habe den Stoß in zehn Tiefen wiederholt (1,019 Token; die letzten zwei auf 418). Der Effekt schrumpft mit der Tiefe und ist beim letzten Layer als null verzeichnet. Bei eingefrorener Wahl der Experts sinkt er in diesem Lauf etwa um den Faktor 14: Der größte Teil der Verstärkung kommt vom Expert-Routing.

### 7. Ziffern richten sich in der Ausgabetabelle an eigenen Dimensionen aus
In den Gewichten des Ausgabevokabulars richtet sich jede Ziffer von 1 bis 9 an einer eigenen Dimension aus. Dieselbe reagiert auf `6`, `６` und `六百` (sechshundert).

**Prüfung:** Ich habe alle 2,048 Dimensionen mit einer Zufallskontrolle verglichen. 774 stechen für bestimmte Token heraus. Das ist aus den Gewichten gelesen; ob das Modell diese Dimensionen nutzt, um Ziffern zu schreiben, wurde nicht getestet.

### 8. Eine Zahl, die das Modell berechnet, aber nie geschrieben hat, trägt die nächste Rechnung
Man nimmt das Ergebnis aus dem Zustand in Layer 36, ersetzt es durch den ähnlichsten von 27 bekannten Zahlenvektoren, setzt es in Layer 14 wieder ein, und das Modell benutzt es im nächsten Schritt.

**Prüfung:** zwei Schritte hintereinander, ohne dass dazwischen etwas geschrieben wird, an 36 neuen Aufgaben: 25 richtig, 13 ohne den Ersatz, 0 bei übersprungenem zweitem Schritt. Jeden Schritt habe ich aufgebaut; das Modell verkettet sie nicht von selbst. Einen späten Zustand in einen früheren Layer zu setzen ist bereits als [Back-Patching](https://arxiv.org/abs/2406.12775) bekannt.

### 9. Das Ergebnis einer kleinen Summe schreiben die Experts der Layer 31 bis 33
Es geschieht auf einem einzigen Token: dem Zeilenumbruch direkt nach `assistant`. Subtraktion und das Zählen von Monaten nutzen dieselbe Stelle.

**Prüfung:** Auf diesem Token habe ich 68-mal zwischen zwei Summen vertauscht, was die Experts der Layer 32 und 33 schreiben. Die Wahrscheinlichkeit wechselte in 79% der Fälle zum Ergebnis der anderen Summe, gegenüber 7% mit einer zufälligen Richtung, und in 37% schrieb das Modell dieses andere Ergebnis. Das Vertauschen des rekurrenten Gedächtnisses derselben Layer ergab 10%. Ein späterer Test mit kleineren Zahlen zeigte, dass Layer 31 schon einen Teil der Arbeit leistet.

### 10. Allein mit dem rekurrenten Zustand eines früheren Laufs kehrt ein neuer Text zum selben Thema zurück
Der neue Text beginnt am Start-Token mit dem Gated-DeltaNet- und Faltungszustand eines früheren Laufs: kein Text, kein Attention-Cache, kein N-Gramm-Zugriff.

**Prüfung:** Drei blinde Leser, und zwar Sprachmodelle, ordneten 15 neue Texte den Läufen zu, aus denen sie stammen. 12 waren richtig; Zufall wären 5. Die längste kopierte Passage hatte 9 Wörter. Der Zustand hält auch fest: 7 von 15 blieben in einer Schleife oder Liste hängen, gegenüber 3 von 16 ohne ihn. Nur ein Durchgang.

### 11. Heads, die sofort vergessen, haben einen Zwilling, der sich erinnert
In einem rekurrenten Layer teilen sich die Heads h und h+16 dieselbe Query und denselben Key. 25 der 960 Heads behalten pro Token weniger als 1%, und in 24 dieser Paare behält der Zwilling mehr als 97%.

**Prüfung:** Zufällig im selben Layer gezogene Zwillinge ergeben im Mittel 12.8 und höchstens 20, bei 4,000 Ziehungen. Das ist der feste Teil des Abklingens, aus den Gewichten gelesen. Das Entfernen der Paare am letzten Token von 24 Texten verschlechterte die Antworten nicht; wozu sie dienen, ist also unbekannt.

### 12. Ein binär geschriebenes Wort wird zwischen Layer 12 und 14 zu seiner Bedeutung
Ich habe englische Wörter nur in Bits geschrieben. Beim letzten Bit liegt der Zustand am nächsten an der portugiesischen Übersetzung des Wortes.

**Prüfung:** Das gilt für 10% von 48 Wörtern in Layer 12, 23% in Layer 13 und 50% in Layer 14. Mit vertauschter Buchstabenfolge sind es 15% in Layer 14; Zufall wären 2%. Das liest den Zustand und zeigt nicht, dass das Modell ihn benutzt.

### 13. Ein Text, der das Gedächtnis eines anderen hört, hört auf, ihn zu wiederholen
Zwei Listen werden nebeneinander geschrieben. Am Anfang jedes Wortes lesen die Heads der einen auch das rekurrente Gedächtnis der anderen.

**Prüfung:** 24 neue Listen. Einträge, die die andere Liste schon genannt hatte: 15 von 136 ohne Hören, 3 von 132 mit Hören, 15 von 134 mit vertauschten Heads und ähnlich starkem Stoß. Der erste Durchgang verfehlte meine vorab gesetzte Grenze um ein fehlgebildetes Wort; dies ist die Wiederholung nach zwei Korrekturen. Getestet wurden nur Listen, und oft nennen beide denselben Eintrag im selben Moment.

## Die Regeln hinter den kausalen Aussagen

1. **Mit dem Zufall vergleichen.** Von mir gewählte Teile müssen zufällig gezogene Teile schlagen.
2. **Entfernen und nachsehen.** Ein Teil zählt nur dann als Ursache, wenn sein Entfernen die Antwort oder ihre Margin ändert.
3. **An Neuem testen.** Die 24 Prompts, die über die 8 Module geurteilt haben, wurden nicht zum Entwickeln der Methode benutzt.
4. **Veröffentlichen.** Die Ergebnistabellen sind hier (aggregiert; nicht jedes Ergebnis pro Prompt ist veröffentlicht), und die Engine, die den Vergleich durchgeführt hat, ist öffentlich.

## Das Kleingedruckte

- „Dieselben Bits“ wurde auf 24 Token geprüft. Der Attention-Indexer startet erst bei 2,052, deshalb wurde dieses Stück auf kleinen Testmodellen verglichen.
- Die 85.5% sind gemessen, während das Modell den korrekten Text liest. Beim freien Schreiben erreichten diese 16 Heads allein 15 von 36; alle Heads außer diesen 16 erreichten 34 von 36; alle Heads zusammen erreichten 36 von 36.
- Der Test mit 8 Modulen deckt Module ab, die auf das letzte Token wirken. Das Entfernen von 8 Modulen, die auf frühere Token wirken, schlug die Zufallsziehungen nicht.
- All das gilt für die `Q8_0`-GGUF-Datei. `Q8_0` benennt die Variante: Von ihren 882 Tensoren sind 424 Q8_0, 324 F32, 133 BF16 und 1 IQ4_NL.
- Die Funde 8 bis 13 beruhen auf kleinen Stichproben, meist mit ausgeschaltetem Reasoning, und ihre Ergebnistabellen sind noch nicht in diesem Repository. Ich habe gesucht und diese sechs Ergebnisse nirgends sonst veröffentlicht gefunden; das beweist nicht, dass niemand sie hat.

**Noch offen:** wofür jeder der 4 Streams da ist, warum `ple_key` so kritisch ist, und der vollständige Weg eines Fakts von der Frage zur Antwort. Die Berechnung ist nachgebaut und auf den oben aufgeführten Pfaden geprüft. Die Bedeutung jedes Teils ist es nicht.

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
