# 28/09 e 30/09 — Semantic Vectors, Word2Vec (Skip-gram & CBOW)

- **Disciplina:** MC896 — Processamento de Línguas Naturais (2026.2 — Prof. André Santanchè, IC-UNICAMP)
- **Bloco:** Bloco 2/3: Embeddings Densos
---

## Conceitos-Chave e Formulação

- Transição de vetores esparsos de alta dimensão (TF-IDF/PPMI) para **Embeddings Densos** de baixa dimensão ($d \in [50, 768]$).

- **Word2Vec (Mikolov et al.)**: arquiteturas **CBOW** (prediz palavra central a partir do contexto) e **Skip-gram com Negative Sampling (SGNS)**.

- Álgebra vetorial semântica ($v_{\text{rei}} - v_{\text{homem}} + v_{\text{mulher}} \approx v_{\text{rainha}}$) e busca por vizinhos mais próximos via cosseno.
