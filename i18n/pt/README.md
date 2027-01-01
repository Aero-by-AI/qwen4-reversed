[English](../../README.md) · [中文](../zh/README.md) · [हिन्दी](../hi/README.md) · [Español](../es/README.md) · [العربية](../ar/README.md) · **Português** · [Hrvatski](../hr/README.md) · [Български](../bg/README.md) · [Italiano](../it/README.md) · [Deutsch](../de/README.md)

<p align="center"><img src="../../banner.png" alt="Qwen4 Reversed: o modelo aberto ao meio, mostrando embedding, PLE, Gated DeltaNet, sparse attention, MoE e LM head" width="100%"></p>

# Qwen4 Reversed

**Abri o Qwen4-35B-A3B do primeiro token ao último logit.** Cada tensor tem papel conhecido na conta, as equações do forward pass estão escritas, e nos tokens comparados a conta refeita dá os mesmos bits de um motor que já rodava o modelo.

| | |
|---|---|
| **882 de 882** | tensores identificados, 48.992.961.024 bytes |
| **11.593** | módulos internos catalogados |
| **63.326.236** | valores calculados comparados, **0 diferentes** |

**[Qwen4 em vista explodida](https://aero-by-ai.github.io/qwen4-reversed/i18n/pt/)**: Vista explodida do Qwen4-35B-A3B: a torre de 40 camadas, uma camada desmontada, a ficha de cada peça com as equações e os tensores, os números por camada e 223 fatos: medidos, validados, reprovados e em aberto.

<a id="about-the-method"></a>

## Sobre o método: experimentação exploratória

Os estudos e testes deste repositório são feitos por *experimentação exploratória*: partem de um conceito inicial, não da teoria pronta, e seguem o que os experimentos mostram. Não dá para chegar a um lugar completamente novo com um manual que já diz como é o caminho e como ele funciona.

Por isso você vai encontrar nomes fantasiosos e analogias no meio de partes científicas, às vezes para coisas que já têm nome técnico. Aqui, por exemplo, a *memória corrente* é o estado que decai nas camadas Gated DeltaNet. O nome mostra como a ideia foi explorada. O que sustenta cada resultado são as medidas, os controles e os limites escritos junto dele.

## O que eu achei e como conferi

### 1. A conta do modelo foi refeita, bit a bit onde foi comparada
As equações do [QWEN4.md](QWEN4.md) cobrem a passagem do modelo, do embedding aos logits.

**Prova:** escrevi um motor do zero, o [Demiurge](https://github.com/Aero-by-AI/demiurge), e comparei com o código de referência em CPU do gufo 0.42, no mesmo arquivo. 24 tokens reais, 63.326.236 valores, nenhum bit diferente.

### 2. Tire 8 peças escolhidas entre milhares e a resposta muda em 11 de 24 prompts
O método aponta módulos que pesam na palavra final mais que módulos sorteados.

**Prova:** tirei os 8 módulos que eu tinha apontado, em 24 prompts separados só para o teste. A resposta mudou em 11. Tirar 8 módulos sorteados mudou em 2 de 120 tentativas.

### 3. 16 attention heads recuperam a maior parte dos fatos antigos enquanto o modelo lê
De 160 heads, devolver o contexto antigo a 16 deles recupera a maior parte dos fatos antigos da conversa, com o modelo lendo um texto dado.

**Prova:** escondi o contexto antigo de todos os heads e devolvi só a esses 16. Os acertos nos tokens de fatos foram de 42,1% para 85,5%. O melhor de 3 grupos sorteados de 16, nas mesmas camadas, chegou a 66,9%.

### 4. No head mediano, a memória corrente cai à metade em uns 12 tokens
30 das 40 camadas guardam uma memória que decai. Na leitura medida, os tokens mais antigos chegam principalmente pela atenção das outras 10.

**Prova:** li o decaimento dos 960 heads de memória nos pesos (mediana de 20,8 tokens) e depois medi em quatro textos reais de 77 a 211 tokens (10,8 a 12,3). Em texto, o esquecimento é mais rápido do que os pesos sozinhos dizem.

### 5. Zerar uma única matriz tira todos os acertos
`ple_key` é a projeção da chave do PLE, uma tabela de consulta usada em uma só camada.

**Prova:** zerei essa matriz. Os acertos foram de 96 em 176 para 0 em 176. Zerar `ple_value`, a projeção ao lado, deixou 16.

### 6. Um empurrão de último bit na camada 0 muda 1 previsão em cada 6
Mexa no último bit dos valores da camada 0 e 16% das previsões do próximo token mudam, em uma sequência de 1.019 tokens.

**Prova:** repeti o empurrão em dez profundidades (1.019 tokens; as duas últimas em 418). O efeito diminui com a profundidade e foi registrado como zero na última camada. Com a escolha dos experts congelada, cai cerca de 14 vezes nesse ensaio: a maior parte da amplificação vem do roteamento.

### 7. Os dígitos se alinham a dimensões próprias na tabela de saída
Nos pesos do vocabulário de saída, cada dígito de 1 a 9 se alinha a uma dimensão só dele. A mesma responde a `6`, `６` e `六百` (seiscentos).

**Prova:** comparei as 2.048 dimensões com um controle aleatório. 774 se destacam para tokens específicos. Isso é lido nos pesos; não foi testado se o modelo usa essas dimensões para escrever dígitos.

### 8. Um número que o modelo calculou e não escreveu serve para a conta seguinte
Tire o resultado do estado na camada 36, troque pelo mais parecido entre 27 vetores de números conhecidos, devolva na camada 14, e o modelo usa esse número no passo seguinte.

**Prova:** dois passos seguidos sem escrever nada no meio, em 36 contas novas: 25 certas, 13 sem a troca, 0 pulando o segundo passo. Eu montei cada passo; o modelo não os encadeia sozinho. Levar um estado de camada tarde para uma camada anterior já é conhecido como [back-patching](https://arxiv.org/abs/2406.12775).

### 9. O resultado de uma soma pequena é escrito pelos experts das camadas 31 a 33
Acontece em um token só: a quebra de linha logo depois de `assistant`. Subtração e contagem de meses usam o mesmo lugar.

**Prova:** nesse token, troquei o que os experts das camadas 32 e 33 escrevem entre duas somas, 68 vezes. A chance passou para o resultado da outra soma em 79% dos casos, contra 7% com uma direção sorteada, e o modelo escreveu esse outro resultado em 37%. Trocar a memória recorrente das mesmas camadas deu 10%. Um teste posterior, com números menores, mostrou que a camada 31 já faz parte do trabalho.

### 10. Só com o estado recorrente de uma rodada anterior, um texto novo volta ao mesmo assunto
O texto novo começa no token de partida com o estado do Gated DeltaNet e da convolução de uma rodada anterior: sem texto, sem cache da atenção e sem a consulta de n-gram.

**Prova:** três leitores cegos, que eram modelos de linguagem, ligaram 15 textos novos às rodadas de onde vieram. Acertaram 12; o acaso é 5. O maior trecho copiado teve 9 palavras. O estado também prende: 7 de 15 travaram em círculo ou em lista, contra 3 de 16 sem ele. Uma rodada só.

### 11. Heads que esquecem na hora têm um gêmeo que lembra
Em uma camada recorrente, os heads h e h+16 usam a mesma query e a mesma key. 25 dos 960 heads guardam menos de 1% a cada token, e em 24 desses pares o gêmeo guarda mais de 97%.

**Prova:** gêmeos sorteados na mesma camada dão 12,8 em média e 20 no máximo, em 4.000 sorteios. Isto é a parte fixa do decaimento, lida nos pesos. Tirar os pares no último token de 24 textos não piorou as respostas, então não se sabe para que servem.

### 12. Uma palavra escrita em binário vira o sentido dela entre as camadas 12 e 14
Escrevi palavras em inglês só em bits. No último bit, o estado fica mais perto da tradução da palavra em português.

**Prova:** isso acontece em 10% de 48 palavras na camada 12, 23% na 13 e 50% na 14. Com as letras fora de ordem, são 15% na camada 14; o acaso é 2%. Isto lê o estado e não mostra que o modelo o usa.

### 13. Um texto que ouve a memória de outro para de repeti-lo
Duas listas são escritas lado a lado. No começo de cada palavra, os heads de uma leem também a memória recorrente da outra.

**Prova:** 24 listas novas. Itens que a outra lista já tinha dito: 15 de 136 sem ouvir, 3 de 132 ouvindo, 15 de 134 com os heads embaralhados e um empurrão parecido. A primeira rodada perdeu, por uma palavra malformada, o limite que eu tinha fixado; esta é a repetição depois de dois consertos. Só listas foram testadas, e muitas vezes as duas dizem o mesmo item ao mesmo tempo.

## As regras por trás das afirmações de causa

1. **Comparar com o acaso.** A peça que eu escolhi tem de ganhar da sorteada.
2. **Tirar e olhar.** Uma peça só conta como causa se tirá-la muda a resposta ou a margem dela.
3. **Testar em coisa nova.** Os 24 prompts que julgaram os 8 módulos não foram usados para montar o método.
4. **Publicar.** As tabelas de resultado estão aqui (agregadas; nem todo resultado por prompt está publicado), e o motor que fez a comparação é público.

## As letras miúdas

- "Mesmos bits" foi conferido em 24 tokens. O indexador da atenção só entra a partir de 2.052, então essa parte foi comparada em modelos pequenos de teste.
- Os 85,5% são medidos com o modelo lendo o texto correto. Escrevendo livremente, só esses 16 heads acertaram 15 de 36; todos menos esses 16, 34 de 36; com todos, 36 de 36.
- O teste dos 8 módulos cobre módulos que agem no último token. Tirar 8 módulos que agem em tokens anteriores não ganhou dos sorteios.
- Tudo vale para o arquivo GGUF em `Q8_0`. `Q8_0` é o nome da variante: dos 882 tensores, 424 são Q8_0, 324 F32, 133 BF16 e 1 IQ4_NL.
- Os achados 8 a 13 vêm de amostras pequenas, quase sempre com o raciocínio desligado, e as tabelas de resultado deles ainda não estão neste repositório. Procurei e não encontrei esses seis resultados publicados em outro lugar; isso não prova que ninguém os tenha.

**Ainda em aberto:** para que serve cada um dos 4 streams, por que `ple_key` é tão crítico e o caminho completo de um fato da pergunta até a resposta. A conta está refeita e conferida nos caminhos listados acima. O significado de cada peça não está.

## O que tem aqui

| Pasta | Conteúdo |
|---|---|
| [QWEN4.md](QWEN4.md) | arquitetura, equações e medidas completas |
| [config](../../config), [tokenizer](../../tokenizer) | configuração, os 882 tensores, vocabulário, chat template |
| [modules](../../modules) | os 11.593 módulos e a função de cada tipo de tensor |
| [weights](../../weights) | router keys e parâmetros de decay originais |
| [ssm](../../ssm) | Gated DeltaNet: como cada head esquece |
| [attention](../../attention) | o que cada head lê e traz de volta |
| [moe](../../moe) | os 10.240 experts: pesos, uso e tokens preferidos |
| [hyper_connections](../../hyper_connections) | os 4 streams que atravessam o modelo |
| [lens](../../lens), [embeddings](../../embeddings) | quando a resposta fica legível e onde moram os tokens |
| [attribution](../../attribution), [numerics](../../numerics) | quem empurra a resposta e como os erros se espalham |

## Apoie este projeto

Me ajude a melhorar meu laboratório, meus experimentos e estas ferramentas. Cada doação vai para equipamento, memória RAM e conta de luz.

[![Doar com PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), só pela rede Bitcoin:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Envie mais de 0,000005 BTC: valores menores podem não ser creditados.

**USDT, só pela BNB Smart Chain (BEP20):**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Envie mais de 0,01 USDT: valores menores podem não ser creditados.

**USDT, só pela Tron (TRC20):**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Envie mais de 0,01 USDT: valores menores podem não ser creditados.

## Licença

MIT para este trabalho. Os arquivos copiados do Qwen4 (tokenizer, chat template, metadados e pesos originais) mantêm a licença Apache-2.0 deles: veja o [NOTICE](../../NOTICE).

Feito por Josué Iñaki Pico (Aero-by-AI). Trabalho independente, sem ligação com a equipe do Qwen.
