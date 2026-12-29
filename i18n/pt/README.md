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

## O que eu achei e como conferi

### 1. A conta inteira foi refeita, bit a bit
As equações do [QWEN4.md](QWEN4.md) cobrem todos os passos, do embedding aos logits.

**Prova:** escrevi um motor do zero, o [Demiurge](https://github.com/Aero-by-AI/demiurge), e comparei com o código de referência em CPU do gufo 0.42, no mesmo arquivo. 24 tokens reais, 63.326.236 valores, nenhum bit diferente.

### 2. Tire 8 peças entre milhares e a resposta muda
Consigo apontar os módulos que empurram o modelo para uma palavra.

**Prova:** tirei os 8 módulos que eu tinha apontado, em 24 prompts separados só para o teste. A resposta mudou em 11. Tirar 8 módulos sorteados mudou em 2 de 120 tentativas.

### 3. 16 attention heads fazem a maior parte da lembrança
De 160 heads, 16 carregam a maior parte dos fatos antigos da conversa.

**Prova:** escondi o contexto antigo de todos os heads e devolvi só a esses 16. Os acertos nos tokens de fatos foram de 42,1% para 85,5%. O melhor grupo sorteado de 16 chegou a 66,9%.

### 4. A memória corrente cai à metade em uns 12 tokens
30 das 40 camadas guardam uma memória que decai. Os fatos antigos sobrevivem pelas outras 10.

**Prova:** li o decaimento dos 960 heads de memória nos pesos (mediana de 20,8 tokens) e depois medi em texto real (11,4 a 12,3). O texto acelera o esquecimento.

### 5. Uma única matriz derruba o modelo inteiro
`ple_key` faz parte de uma tabela de consulta usada em uma só camada.

**Prova:** zerei essa matriz. Os acertos foram de 96 em 176 para 0 em 176.

### 6. O menor empurrão possível muda 1 previsão em cada 6
Mexa no último bit dos valores da camada 0 e 16% das previsões do próximo token mudam.

**Prova:** repeti o empurrão em dez profundidades (1.019 tokens; as duas últimas em 418). O efeito diminui camada a camada e zera no fim. Com a escolha dos experts congelada, cai cerca de 14 vezes: quem amplifica é o roteamento.

### 7. Os dígitos têm lugar próprio no modelo
Cada dígito de 1 a 9 tem uma dimensão só dele no vocabulário de saída. A mesma responde a `6`, `６` e `六百` (seiscentos).

**Prova:** comparei as 2.048 dimensões com um controle aleatório. 774 se destacam para tokens específicos.

## As regras por trás de cada número

1. **Comparar com o acaso.** A peça que eu escolhi tem de ganhar da sorteada.
2. **Tirar e olhar.** Uma peça só conta como causa se tirá-la muda a resposta.
3. **Testar em coisa nova.** Os 24 prompts que julgaram os 8 módulos não foram usados para montar o método.
4. **Publicar.** As tabelas de resultado estão aqui, e o motor que fez a comparação é público.

## As letras miúdas

- "Mesmos bits" foi conferido em 24 tokens. O indexador da atenção só entra a partir de 2.052, então essa parte foi comparada em modelos pequenos de teste.
- Os 85,5% são medidos com o modelo lendo o texto correto. Escrevendo livremente, só esses 16 heads acertaram 15 de 36; com todos, 36 de 36.
- Tudo vale para o arquivo GGUF em `Q8_0`.

**Ainda em aberto:** para que serve cada um dos 4 streams, por que `ple_key` é tão crítico e o caminho completo de um fato da pergunta até a resposta. A conta está refeita e conferida nos caminhos listados acima. O significado de cada peça não está, nem neste nem em nenhum outro modelo grande.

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
