[English](../../README.md) · [中文](../zh/README.md) · [हिन्दी](../hi/README.md) · [Español](../es/README.md) · [العربية](../ar/README.md) · [Português](../pt/README.md) · **Hrvatski** · [Български](../bg/README.md) · [Italiano](../it/README.md) · [Deutsch](../de/README.md)

<p align="center"><img src="../../banner.png" alt="Qwen4 Reversed: the model sliced open, showing embedding, PLE, Gated DeltaNet, sparse attention, MoE and LM head" width="100%"></p>

# Qwen4 Reversed

**Otvorio sam Qwen4-35B-A3B od prvog tokena do zadnjeg logita.** Svaki tenzor ima poznatu računsku ulogu, jednadžbe forward passa su zapisane, a na uspoređenim tokenima rekonstruirana matematika daje iste bitove kao engine koji je već izvodio model.

| | |
|---|---|
| **882 of 882** | identificiranih tenzora, 48,992,961,024 bajtova |
| **11,593** | katalogiziranih internih modula |
| **63,326,236** | uspoređenih izračunatih vrijednosti, **0 različitih** |

**[Qwen4: rastavljeni prikaz](https://aero-by-ai.github.io/qwen4-reversed/i18n/hr/)**: Rastavljeni prikaz modela Qwen4-35B-A3B: toranj od 40 slojeva, jedan rastavljen sloj, kartica svakog modula s jednadžbama i tenzorima, brojevi po sloju i 223 nalaza: izmjerenih, potvrđenih, neuspjelih i još otvorenih.

## Što sam pronašao i kako sam to provjerio

### 1. Cijeli je izračun rekonstruiran, bit po bit
Jednadžbe u [QWEN4.md](QWEN4.md) pokrivaju svaki korak, od embeddinga do logita.

**Provjera:** napisao sam engine od nule, [Demiurge](https://github.com/Aero-by-AI/demiurge), i usporedio ga s referentnim CPU kodom iz gufo 0.42 na istoj datoteci. 24 stvarna tokena, 63,326,236 vrijednosti, nijedan različit bit.

### 2. Ukloni 8 dijelova od više tisuća i odgovor se promijeni
Mogu pokazati na module koji guraju model prema nekoj riječi.

**Provjera:** uklonio sam 8 modula na koje sam pokazao, u 24 prompta ostavljena sa strane za test. Odgovor se promijenio u njih 11. Uklanjanje 8 nasumičnih modula promijenilo ga je u 2 od 120 pokušaja.

### 3. 16 attention headova obavlja većinu pamćenja
Od 160 headova, njih 16 nosi većinu starih činjenica iz razgovora.

**Provjera:** sakrio sam stari kontekst od svih headova, a zatim ga vratio samo tim 16. Udio točnih tokena s činjenicama porastao je s 42.1% na 85.5%. Najbolja nasumična skupina od 16 dosegnula je 66.9%.

### 4. Njegova tekuća memorija izblijedi napola za otprilike 12 tokena
30 od 40 slojeva drži memoriju koja slabi. Stare činjenice preživljavaju kroz preostalih 10.

**Provjera:** iz težina sam očitao slabljenje svih 960 memorijskih headova (medijan 20.8 tokena), a zatim ga izmjerio na stvarnom tekstu (11.4 do 12.3). Tekst ubrzava zaboravljanje.

### 5. Jedna matrica može ugasiti cijeli model
`ple_key` pripada lookup tablici koja se koristi u samo jednom sloju.

**Provjera:** postavio sam ga na nulu. Broj točnih odgovora pao je s 96 od 176 na 0 od 176.

### 6. Najmanji mogući pomak mijenja 1 predikciju od 6
Pomakni zadnji bit vrijednosti u sloju 0 i promijeni se 16% predikcija sljedećeg tokena.

**Provjera:** ponovio sam pomak na deset dubina (1,019 tokena; zadnje dvije na 418). Učinak se smanjuje sloj po sloj i na kraju dosegne nulu. Uz zamrznut izbor experta pada otprilike 14 puta: upravo ga usmjeravanje na experte pojačava.

### 7. Znamenke imaju vlastito mjesto u modelu
Svaka znamenka od 1 do 9 ima vlastitu dimenziju u izlaznom vokabularu. Ista se odaziva na `6`, `６` i `六百` (šeststo).

**Provjera:** usporedio sam svih 2,048 dimenzija s nasumičnom kontrolom. Njih 774 ističe se za određene tokene.

## Pravila iza svakog broja

1. **Usporedi sa slučajem.** Dijelovi koje sam ja odabrao moraju nadmašiti nasumično odabrane.
2. **Ukloni i pogledaj.** Dio se računa kao uzrok samo ako njegovo uklanjanje mijenja odgovor.
3. **Testiraj na nečem novom.** 24 prompta koja su ocijenila 8 modula nisu korištena za izradu metode.
4. **Objavi.** Tablice s rezultatima su ovdje, a engine koji je napravio usporedbu je javan.

## Sitna slova

- "Isti bitovi" provjereni su na 24 tokena. Attention indexer kreće tek od 2,052, pa je taj dio uspoređen na malim testnim modelima.
- Onih 85.5% izmjereno je dok model čita točan tekst. Pri slobodnom pisanju tih 16 headova samo za sebe dobilo je 15 od 36; svi headovi zajedno dobili su 36 od 36.
- Sve ovo vrijedi za GGUF datoteku `Q8_0`.

**Još otvoreno:** čemu služi svaki od 4 streama, zašto je `ple_key` toliko kritičan i koji je puni put neke činjenice od pitanja do odgovora. Izračun je rekonstruiran i provjeren na gore navedenim putovima. Značenje svakog dijela nije, ni za ovaj ni za bilo koji drugi veliki model.

## Što je unutra

| Mapa | Sadržaj |
|---|---|
| [QWEN4.md](QWEN4.md) | cijela arhitektura, jednadžbe i mjerenja |
| [config](../../config), [tokenizer](../../tokenizer) | postavke, sva 882 tenzora, vokabular, chat template |
| [modules](../../modules) | 11,593 modula i uloga svakog tipa tenzora |
| [weights](../../weights) | izvorni router keyevi i parametri slabljenja |
| [ssm](../../ssm) | Gated DeltaNet: kako svaki head zaboravlja |
| [attention](../../attention) | što svaki head čita i vraća |
| [moe](../../moe) | 10,240 experta: težine, korištenje i preferirani tokeni |
| [hyper_connections](../../hyper_connections) | 4 streama koji prolaze kroz model |
| [lens](../../lens), [embeddings](../../embeddings) | kada odgovor postaje čitljiv i gdje se nalaze tokeni |
| [attribution](../../attribution), [numerics](../../numerics) | tko gura odgovor i kako se šire pogreške |

## Podržite ovaj projekt

Pomozite mi da poboljšam svoj laboratorij, svoje eksperimente i ove alate. Svaka donacija ide za opremu, RAM i račun za struju.

[![Donirajte putem PayPala](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), samo mreža Bitcoin:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Pošaljite više od 0.000005 BTC: manji iznosi možda neće biti pripisani.

**USDT, samo BNB Smart Chain (BEP20):**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Pošaljite više od 0.01 USDT: manji iznosi možda neće biti pripisani.

**USDT, samo Tron (TRC20):**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Pošaljite više od 0.01 USDT: manji iznosi možda neće biti pripisani.

## Licenca

MIT za ovaj rad. Datoteke kopirane iz Qwen4 (tokenizer, chat template, metapodaci i izvorne težine) zadržavaju svoju licencu Apache-2.0: vidi [NOTICE](../../NOTICE).

Izradio Josué Iñaki Pico (Aero-by-AI). Neovisan rad, nije povezan s Qwen timom.
