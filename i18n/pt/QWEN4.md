[English](../../QWEN4.md) · [中文](../zh/QWEN4.md) · [हिन्दी](../hi/QWEN4.md) · [Español](../es/QWEN4.md) · [العربية](../ar/QWEN4.md) · **Português** · [Hrvatski](../hr/QWEN4.md) · [Български](../bg/QWEN4.md) · [Italiano](../it/QWEN4.md) · [Deutsch](../de/QWEN4.md)

# Qwen4-35B-A3B (`qwen4exp`, Q8_0): arquitetura e medidas

*Feito por experimentação exploratória: espere analogias e nomes inventados ao lado dos termos técnicos. [Sobre o método](README.md#about-the-method)*

882 tensores, 48.992.961.024 bytes. Índices de camada, head, expert e stream a partir de 0.

## Arquitetura

| Componente | Configuração |
|---|---|
| Blocos | 40, padrão 3:1. Sparse attention em 3, 7, 11, …, 39 e Gated DeltaNet (linear attention) nos outros 30 |
| Residual | hyper-connections: 4 streams × d_model 2048 |
| HC mixer | low-rank 256, dois por bloco e um antes do lm_head |
| Sparse attention | GQA: 16 query heads, 2 KV heads, d_head 256, output gating, QK-norm |
| Block indexer | 4 heads × 128, blocos de 4 tokens, top-512 blocos (2048 tokens). Ativo a partir de 2.052 tokens pela regra do código; não medido nesse regime |
| Gated DeltaNet | 32 value heads, 16 QK heads, estado 128 × 128 por value head, conv1d causal de kernel 4 |
| MoE | 256 experts por bloco, top-8, mais 1 shared expert. SwiGLU, d_ff 512 |
| PLE | embedding de bigramas e trigramas por hashing, injetado só no bloco 1. 16 hash heads × 128 |
| RoPE | 64 dimensões por head, θ = 10⁷ |
| Vocabulário | 248.320, BPE byte-level |
| Limite de contexto (configurado) | 1.048.576 tokens |

## Forward pass

`σ` = sigmoid. `SiLU(x) = x·σ(x)`. `RMS(x; γ) = γ ⊙ x / √(mean(x²) + ε)`. `L2(x) = x / √(Σx² + ε)`. `ε = 10⁻⁶`.

**Embedding.** `E[token]` replicado nos 4 streams.

**HC mixer** (antes do attention/DeltaNet e antes do MoE)

```
n_s = RMS(r_s; γ_s)                          s = 0..3, γ próprio por stream
l   = SiLU( W_down · concat(n) / 4 )         8192 → 256
G   = σ( W_up · l )                          256 → 8192, um gate por coordenada e stream
x   = ¼ · Σ_s ( n_s ⊙ G_s )
y   = block(x)
r_s += y · 2σ( (W_inject · concat(n))_s / 4 )   um escalar por stream
```

Tensores fundidos: `hc_*_down_inject` = 256 linhas de `W_down` + 4 de `W_inject`.

**PLE** (bloco 1, antes do HC mixer). `c₀` = token atual, `c₁`, `c₂` = anteriores. Token inexistente ou EOS anterior (248044) vira EOS, junto com todos os mais antigos. EOS no token atual não corta o histórico. Aqui EOS é o id de fronteira próprio do PLE, 248044 (`<|endoftext|>`, `qwen4exp.ple.eos_token_id`, também o id de padding do tokenizer). O EOS do tokenizer é outro: 248046 (`<|im_end|>`).

```
B = (c₀·m₀) xor (c₁·m₁)        T = B xor (c₂·m₂)          uint64 com overflow
row[h] = offset[h] + (B mod size[h])     h = 0..7   bigrama
row[h] = offset[h] + (T mod size[h])     h = 8..15  trigrama
e = concat(table[row[h]])                                 2048
K = RMS(W_key · e; γ_K)       Q = RMS(r; γ_Q)             8192, RMS por stream
a_s = ⟨K_s, Q_s⟩ / √2048
U_s = (W_value · e) · σ( sign(a_s) · √max(|a_s|, 10⁻⁶) )  W_value: 2048 → 2048, comum aos streams
Z   = RMS(U; γ_C)
r  += U + SiLU( Σ_k w[k] ⊙ Z[t − 3(3−k)] )               k = 0..3, depthwise, dilation 3, histórico inicial 0
```

`m = (23703573157769, 20109073645365, 8052911324071)`. `offset` e `size` em `config/gguf_metadata.json` (`qwen4exp.ple.head_offsets`, `head_vocab_sizes`). A tabela tem 160.003.584 linhas, das quais 160.003.086 dentro das faixas de hash. As 498 últimas são padding.

**Gated DeltaNet.** Value head `h` usa o QK head `h mod 16`. Estado `S_h` inicial 0.

```
P = W_qkv · x                                            2048 + 2048 + 4096
[q | k | v] = SiLU( w₀⊙P[t−3] + w₁⊙P[t−2] + w₂⊙P[t−1] + w₃⊙P[t] )   depthwise, histórico inicial 0
z = W_gate · x      α = W_α · x      β = W_β · x
λ = exp( A · softplus(α + dt) )                          A < 0
q, k = L2(q), L2(k)
S ← λS
S ← S + σ(β) · (v − S·k) · kᵀ                            delta rule
o = RMS( S·q / √128; γ ) ⊙ σ(z)                          γ comum aos heads
y = W_out · concat(o)                                    4096 → 2048
```

Tensores fundidos: `attn_qkv_gate` = 8192 linhas QKV + 4096 de gate. `ssm_beta_alpha` = 32 linhas de β, depois 32 de α. Half-life estático (α = 0): `ln 2 / (−A · softplus(dt))`.

**Sparse attention.** Query head `h` usa o KV head `⌊h/8⌋`. `W_q` sai intercalado por head: 256 de query, 256 de gate.

```
q = RoPE(RMS(q; γ_q))     k = RoPE(RMS(k; γ_k))          gate e v sem norm e sem RoPE
A = softmax( q·kᵀ / √256 )                               causal, só nos blocos do indexer
o = (A · v) ⊙ σ(gate)
y = W_out · concat(o)                                    4096 → 2048
```

RoPE nos pares `(i, i+32)`, `i = 0..31`, ângulo `pos · θ^(−2i/64)`. Demais dimensões intactas.

**Block indexer**

```
u_h = RoPE(RMS(W_iq · x))_h                              4 heads
b_j = RoPE(RMS( mean(W_ik · x sobre os 4 tokens do bloco j) ), pos = 4j)
score_j = Σ_h ReLU(⟨u_h, b_j⟩)
```

Mantém os 512 blocos de maior score, com desempate pelo menor índice, mais o bloco final incompleto.

**MoE**

```
p = softmax(W_router · x)                                256
w = top8(p) / max(Σ top8(p), 2⁻¹⁴)
expert_e(x) = W_down,e · ( SiLU(W_gate,e · x) ⊙ (W_up,e · x) )
y = Σ w_e · expert_e(x) + σ(w_shared · x) · shared(x)
```

**Saída.** HC mixer final sem inject, `logits = W_lm_head · x`, `W_lm_head` separado do embedding.

**Aritmética de inferência em Q8_0 (resumo).** Antes de cada produto com matriz Q8_0, a ativação é quantizada em blocos de 32: `d = max|x|/127`, `x̂ = fp16(d) · round(x/d)`. KV, chaves de bloco do indexer, `W_router` e `w_shared` em FP16 na execução (os dois últimos estão guardados em F32). Tabela do PLE em IQ4_NL.

**Tokenizer.** NFC, pre-tokenização por regex, mapa byte→Unicode do GPT-2 e BPE por rank de merge. A regex separa cada dígito em um pedaço próprio:

```
'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

## Medidas

**Gated DeltaNet**
- Half-life mediano dos 960 heads: 20,8 tokens pelos pesos e 10,8 a 12,3 em quatro textos de 77 a 211 tokens.
- Retenção no head mediano após 20 tokens: 21% a 24% nesses textos (os pesos sozinhos dão 51%).
- Fração do readout vinda de 20 ou mais tokens atrás: 14% a 18%, contra 47% a 55% na sparse attention, em três textos de até 99 tokens. No texto de 211 tokens das tabelas: 18% e 64%.
- 25 heads têm λ estático abaixo de 0,01. Em 24 deles, o value head que divide o mesmo QK retém mais de 97% por token. Zerar esses pares não degradou a predição além do controle aleatório (a resposta mudou em 3 de 24 casos, igual ao sorteio).
- Energia do kernel da conv1d, média dos pesos: q concentra 90% no lag 0. k e v têm 58% e 60% no lag 1.

**Sparse attention**
- Retrieval heads: devolver o contexto antigo a 16 dos 160 heads, todos da camada 19 em diante, leva o acerto de tokens factuais de 42,1% a 85,5% com teacher forcing (melhor de 3 grupos sorteados nas mesmas camadas: 66,9%). Em geração livre, 15 de 36 só com esses 16, 34 de 36 com todos os heads menos esses 16, e 36 de 36 com todos.
- Block indexer, avaliado em textos abaixo de 2.048 posições, onde ele ainda não descarta nada: 1/8 dos blocos captura 58,3% da massa de atenção (oracle 68,2%, recência 30,8%, aleatório 11,0%). O mesmo ranking captura 50,6% quatro camadas à frente.

**MoE**
- 10.142 dos 10.240 experts ativados em 10.500 tokens de 37 textos.
- Overlap do top-8 entre tokens consecutivos: 43,4%, média das 40 camadas (29% a 52% por camada).
- Entre camadas adjacentes, 36% dos experts (mediana) têm router key correspondente, quase sempre em outro índice (9 dos 3.199 pares correspondentes ficam no mesmo índice). Cai com a distância: mediana zero a 24 camadas ou mais, com 258 pares isolados.

**Hyper-connections**
- O gate de escrita do MoE no stream 3 fica perto de zero entre as camadas 19 e 36 (média 0,06, máximo possível 2) e volta a abrir em 37 a 39 (1,20). O gate é lido nos pesos; o que é de fato escrito também depende do vetor que ele multiplica.

**PLE**
- A projeção direta do vetor de valor pelo unembedding não é legível: 775 posições, igual ao controle aleatório.
- Zerar `ple_key` leva os acertos de 96 para 0 em 176. Zerar `ple_value`, de 96 para 16.

**Lens e atribuição**
- Tuned lens: o top-1 fica acima do da camada 0 com 95% de confiança a partir da 21, com margem clara a partir da 26. Metade do top-1 final é alcançada na 33, e metade do ganho sobre a camada 0 na 34.
- Direct logit attribution: 82% do efeito direto absoluto vem das camadas 31 a 39. É atribuição somada em 48 prompts, não a parcela causal das decisões.
- Ablar os 8 módulos de maior path attribution muda o argmax em 11 de 24 prompts. Módulos aleatórios: 2 em 120 sorteios. Só foram testados módulos que agem na última posição; 8 módulos de posições anteriores não ganharam dos sorteios.

**Embeddings**
- 774 das 2.048 dimensões do unembedding têm pico de token acima do controle aleatório (218 no embedding). Cada dígito de 1 a 9 se alinha a uma dimensão própria. É alinhamento nos pesos, não um teste de causa.
- O limiar de percolação de uma categoria semântica fica perto do cosseno médio intracategoria + 0,025. É um ajuste empírico em 32 categorias; não detecta a mistura de dois temas.

**Estabilidade numérica**
- Perturbar 1 LSB numa camada dá KL de 0,26 na camada 0, 0,020 na 21 e 0 depois da 39. As camadas 0 a 29 foram medidas em 1.019 tokens, as camadas 34 e 39 em 418.
- Nesse ensaio, o roteamento amplifica: com os experts fixados, a KL cai de 0,32 para 0,023.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `config/gguf_metadata.json`, `config/tensors.tsv` | hiperparâmetros, nomes, shapes e dtypes |
| `tokenizer/tokenizer.gguf` | vocabulário e merges originais, byte a byte |
| `tokenizer/vocab_readable.tsv`, `tokenizer/merges_readable.tsv` | versão para leitura, com perda nos tokens que não são UTF-8 válido |
| `tokenizer/special_tokens.tsv`, `tokenizer/chat_template.jinja` | tokens de controle e chat template |
| `weights/moe_router_keys/` | os 40 `ffn_gate_inp` originais |
| `weights/ssm_decay_params.gguf` | `ssm_a`, `ssm_dt` e `ssm_beta_alpha` das 30 camadas |
| `modules/modules.jsonl` | 11.593 módulos com seus tensores; estatísticas de peso para 11.310 deles |
| `tensor_roles.tsv` | função de cada tipo de tensor |
| `ssm/head_half_life.tsv` | decay estático dos 960 heads |
| `ssm/head_dynamics.tsv` | decay, β, retenção e idade do readout num texto de 211 tokens |
| `ssm/conv1d_lag_energy.tsv` | energia do kernel por lag |
| `attention/retrieval_heads.tsv` | KL recuperada por head e ranking dos 32 melhores |
| `attention/head_readout_age.tsv` | idade dos tokens lidos por head |
| `attention/attention_patterns.json` | matrizes de atenção dos 160 heads numa frase |
| `attention/indexer_recall_by_layer.tsv`, `attention/indexer_recall_by_head.tsv` | massa de atenção capturada pelo indexer |
| `moe/layer_summary.tsv` | estatísticas de peso por camada |
| `moe/expert_ffn_down_svd/` | SVD de `ffn_down`: ranks e vetores singulares à esquerda |
| `moe/expert_weight_distribution/`, `moe/expert_quant_sqnr/` | distribuição dos pesos e SQNR em INT8, INT4 e FP8 |
| `moe/expert_logit_lens/`, `moe/expert_token_index.sqlite` | tokens promovidos e suprimidos por expert, e o índice inverso |
| `moe/expert_activation_counts.tsv`, `moe/routing_by_layer.tsv` | frequência de ativação e overlap de roteamento |
| `moe/router_key_geometry.npz`, `moe/write_subspace_overlap.npz` | geometria das router keys e overlap dos subespaços de escrita |
| `moe/cross_layer_router_key_matches.tsv` | 25.914 pares de router keys correspondentes entre camadas |
| `hyper_connections/stream_injection_gates.tsv` | gate médio de escrita por stream |
| `hyper_connections/stream_norm_gain_rms.tsv` | ganho da norm por stream, camadas 19 a 39 |
| `lens/tuned_lens_by_layer.tsv` | tuned lens e logit lens por camada |
| `embeddings/basis_token_alignment.tsv` | tokens alinhados a cada dimensão do embedding e do unembedding |
| `embeddings/semantic_cluster_percolation.tsv` | limiar de percolação de 32 categorias |
| `attribution/direct_logit_attribution.tsv` | efeito direto e por caminho, na margem de logits, dos 3.457 módulos que aparecem nos 48 prompts |
| `attribution/zero_ablation.tsv` | acertos antes e depois de zerar cada tipo de tensor |
| `numerics/lsb_perturbation_kl.tsv` | KL por camada perturbada em 1 LSB |
