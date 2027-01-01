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

<a id="about-the-method"></a>

## O metodi: istraživačko eksperimentiranje

Studije i testovi u ovom repozitoriju rade se *istraživačkim eksperimentiranjem*: polaze od početnog koncepta, a ne od gotove teorije, i slijede ono što eksperimenti pokažu. Ne može se stići na potpuno novo mjesto s priručnikom koji već govori kakav je put i kako funkcionira.

Zato ćete usred znanstvenih dijelova naći maštovite nazive i analogije, ponekad za stvari koje već imaju stručni naziv. Ovdje, na primjer, *tekuća memorija* je stanje koje slabi u slojevima Gated DeltaNet. Naziv pokazuje kako se ideja istraživala. Svaki rezultat počiva na mjerenjima, kontrolama i ograničenjima zapisanima uz njega.

## Što sam pronašao i kako sam to provjerio

### 1. Forward pass je rekonstruiran, bit po bit gdje je uspoređen
Jednadžbe u [QWEN4.md](QWEN4.md) pokrivaju forward pass, od embeddinga do logita.

**Provjera:** napisao sam engine od nule, [Demiurge](https://github.com/Aero-by-AI/demiurge), i usporedio ga s referentnim CPU kodom iz gufo 0.42 na istoj datoteci. 24 stvarna tokena, 63,326,236 vrijednosti, nijedan različit bit.

### 2. Ukloni 8 odabranih dijelova od više tisuća i odgovor se promijeni u 11 od 24 prompta
Metoda pokazuje na module koji na konačnu riječ utječu više nego nasumični.

**Provjera:** uklonio sam 8 modula na koje sam pokazao, u 24 prompta ostavljena sa strane za test. Odgovor se promijenio u njih 11. Uklanjanje 8 nasumičnih modula promijenilo ga je u 2 od 120 pokušaja.

### 3. 16 attention headova vraća većinu starih činjenica dok model čita
Od 160 headova, vraćanje starog konteksta u njih 16 vraća većinu starih činjenica iz razgovora, dok model čita zadani tekst.

**Provjera:** sakrio sam stari kontekst od svih headova, a zatim ga vratio samo tim 16. Udio točnih tokena s činjenicama porastao je s 42.1% na 85.5%. Najbolja od 3 nasumične skupine od 16, izvučenih u istim slojevima, dosegnula je 66.9%.

### 4. U medijalnom headu tekuća memorija izblijedi napola za otprilike 12 tokena
30 od 40 slojeva drži memoriju koja slabi. U izmjerenom readoutu stariji tokeni uglavnom dolaze kroz attention preostalih 10.

**Provjera:** iz težina sam očitao slabljenje svih 960 memorijskih headova (medijan 20.8 tokena), a zatim ga izmjerio na četiri stvarna teksta od 77 do 211 tokena (10.8 do 12.3). Na tekstu je zaboravljanje brže nego što kažu same težine.

### 5. Nuliranje jedne matrice oduzima svaki točan odgovor
`ple_key` je key projekcija PLE-a, lookup tablice koja se koristi u samo jednom sloju.

**Provjera:** postavio sam ga na nulu. Broj točnih odgovora pao je s 96 od 176 na 0 od 176. Nuliranje `ple_value`, projekcije pokraj nje, ostavilo ih je 16.

### 6. Pomak zadnjeg bita u sloju 0 mijenja 1 predikciju od 6
Pomakni zadnji bit vrijednosti u sloju 0 i promijeni se 16% predikcija sljedećeg tokena, na nizu od 1,019 tokena.

**Provjera:** ponovio sam pomak na deset dubina (1,019 tokena; zadnje dvije na 418). Učinak se smanjuje s dubinom i na zadnjem je sloju zabilježen kao nula. Uz zamrznut izbor experta u tom pokretanju pada otprilike 14 puta: većina pojačanja dolazi od usmjeravanja na experte.

### 7. Znamenke se poravnavaju s vlastitim dimenzijama u izlaznoj tablici
U težinama izlaznog vokabulara svaka se znamenka od 1 do 9 poravnava s vlastitom dimenzijom. Ista se odaziva na `6`, `６` i `六百` (šeststo).

**Provjera:** usporedio sam svih 2,048 dimenzija s nasumičnom kontrolom. Njih 774 ističe se za određene tokene. To je očitano iz težina; koristi li model te dimenzije za pisanje znamenki nije testirano.

### 8. Broj koji je model izračunao, ali ga nikad nije napisao, služi za sljedeći račun
Uzmi rezultat iz stanja u sloju 36, zamijeni ga najsličnijim od 27 poznatih vektora brojeva, vrati ga u sloj 14 i model ga koristi u sljedećem koraku.

**Provjera:** dva koraka zaredom bez ičega napisanog između, na 36 novih zadataka: 25 točnih, 13 bez zamjene, 0 kad se drugi korak preskoči. Svaki sam korak postavio ja; model ih ne povezuje sam. Premještanje kasnog stanja u raniji sloj već je poznato kao [back-patching](https://arxiv.org/abs/2406.12775).

### 9. Rezultat malog zbroja pišu experti slojeva 31 do 33
Događa se na jednom tokenu: prijelomu retka odmah nakon `assistant`. Oduzimanje i brojanje mjeseci koriste isto mjesto.

**Provjera:** na tom sam tokenu 68 puta između dva zbroja zamijenio ono što pišu experti slojeva 32 i 33. Vjerojatnost je prešla na rezultat drugog zbroja u 79% slučajeva, prema 7% s nasumičnim smjerom, a model je taj drugi rezultat napisao u 37%. Zamjena rekurentne memorije istih slojeva dala je 10%. Kasniji test s manjim brojevima pokazao je da sloj 31 već obavlja dio posla.

### 10. Samo s rekurentnim stanjem ranijeg pokretanja novi se tekst vraća na istu temu
Novi tekst počinje od početnog tokena sa stanjem Gated DeltaNeta i konvolucije iz ranijeg pokretanja: bez teksta, bez attention cachea i bez n-gram tablice.

**Provjera:** tri slijepa čitatelja, a to su bili jezični modeli, spojila su 15 novih tekstova s pokretanjima iz kojih potječu. Pogodili su 12; slučaj daje 5. Najduži prepisani odlomak imao je 9 riječi. Stanje i sputava: 7 od 15 zapelo je u petlji ili popisu, prema 3 od 16 bez njega. Samo jedan krug.

### 11. Headovi koji odmah zaboravljaju imaju blizanca koji pamti
U rekurentnom sloju headovi h i h+16 dijele isti query i isti key. 25 od 960 headova po tokenu zadržava manje od 1%, a u 24 od tih parova blizanac zadržava više od 97%.

**Provjera:** blizanci nasumično izvučeni u istom sloju daju prosječno 12.8 i najviše 20, u 4,000 izvlačenja. To je stalni dio slabljenja, očitan iz težina. Uklanjanje parova na zadnjem tokenu 24 teksta nije pogoršalo odgovore, pa se ne zna čemu služe.

### 12. Riječ napisana binarno pretvara se u svoje značenje između slojeva 12 i 14
Engleske sam riječi pisao samo u bitovima. Na zadnjem bitu stanje je najbliže portugalskom prijevodu riječi.

**Provjera:** to se događa za 10% od 48 riječi u sloju 12, 23% u sloju 13 i 50% u sloju 14. S ispremiješanim slovima to je 15% u sloju 14; slučaj daje 2%. Ovo očitava stanje i ne pokazuje da ga model koristi.

### 13. Tekst koji čuje memoriju drugoga prestaje ga ponavljati
Dva se popisa pišu usporedno. Na početku svake riječi headovi jednoga čitaju i rekurentnu memoriju drugoga.

**Provjera:** 24 nova popisa. Stavke koje je drugi popis već rekao: 15 od 136 bez slušanja, 3 od 132 sa slušanjem, 15 od 134 s izmiješanim headovima i sličnim pomakom. Prvi je krug za jednu pogrešno složenu riječ promašio granicu koju sam zadao; ovo je ponavljanje nakon dva popravka. Testirani su samo popisi, a oba često kažu istu stavku u istom trenutku.

## Pravila iza uzročnih tvrdnji

1. **Usporedi sa slučajem.** Dijelovi koje sam ja odabrao moraju nadmašiti nasumično odabrane.
2. **Ukloni i pogledaj.** Dio se računa kao uzrok samo ako njegovo uklanjanje mijenja odgovor ili njegovu marginu.
3. **Testiraj na nečem novom.** 24 prompta koja su ocijenila 8 modula nisu korištena za izradu metode.
4. **Objavi.** Tablice s rezultatima su ovdje (agregirane; nije objavljen svaki rezultat po promptu), a engine koji je napravio usporedbu je javan.

## Sitna slova

- "Isti bitovi" provjereni su na 24 tokena. Attention indexer kreće tek od 2,052, pa je taj dio uspoređen na malim testnim modelima.
- Onih 85.5% izmjereno je dok model čita točan tekst. Pri slobodnom pisanju tih 16 headova samo za sebe dobilo je 15 od 36; svi headovi osim tih 16 dobili su 34 od 36; svi headovi zajedno dobili su 36 od 36.
- Test s 8 modula pokriva module koji djeluju na zadnjem tokenu. Uklanjanje 8 modula koji djeluju na ranijim tokenima nije nadmašilo nasumična izvlačenja.
- Sve ovo vrijedi za GGUF datoteku `Q8_0`. `Q8_0` je naziv varijante: od njezina 882 tenzora 424 su Q8_0, 324 F32, 133 BF16 i 1 IQ4_NL.
- Nalazi 8 do 13 dolaze iz malih uzoraka, uglavnom s isključenim razmišljanjem, a njihove tablice s rezultatima još nisu u ovom repozitoriju. Tražio sam i nisam našao ovih šest rezultata objavljenih drugdje; to ne dokazuje da ih nitko nema.

**Još otvoreno:** čemu služi svaki od 4 streama, zašto je `ple_key` toliko kritičan i koji je puni put neke činjenice od pitanja do odgovora. Izračun je rekonstruiran i provjeren na gore navedenim putovima. Značenje svakog dijela nije.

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
