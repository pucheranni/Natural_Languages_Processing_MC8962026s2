# 02/09 — Vector Space Model (TF-IDF e BM25)

- **Disciplina:** MC896 — Processamento de Línguas Naturais (2026.2 — Prof. André Santanchè, IC-UNICAMP)
- **Bloco:** Bloco 2: Espaços Vetoriais & Recuperação Algébrica (`nlp-060-vector-space-v2026.pptx`)
---

## Conceitos-Chave e Formulação

- Representação de documentos e consultas como vetores em $\mathbb{R}^{|V|}$: Term Frequency ($tf_{t,d}$), Inverse Document Frequency ($idf_t = \log(N / df_t)$) e peso **TF-IDF**.

- Evolução para **Okapi BM25**: saturação não-linear de frequência de termos ($k_1$) e normalização pelo comprimento do documento ($b$, penalizando clipes longos de 60s cheios de enrolação em favor de clipes densos de 30s).

- Similaridade por Cosseno: $\cos(\theta) = \frac{q \cdot d}{\|q\|_2 \|d\|_2}$.

- Aplicação direta no GTAVI Cuts: Implementação do **BM25 Viral Query Scorer** + **TF-IDF IDF-Weighted Cosine Deduplicator** no `src/nlp/santanche-nlp-engine.ts`!
