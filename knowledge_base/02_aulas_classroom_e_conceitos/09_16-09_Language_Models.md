# 16/09 — Statistical Language Models (N-Grams, Markov, Perplexidade e Suavização)

- **Disciplina:** MC896 — Processamento de Línguas Naturais (2026.2 — Prof. André Santanchè, IC-UNICAMP)
- **Bloco:** Bloco 2: Modelos Estatísticos de Linguagem
---

## Conceitos-Chave e Formulação

- Probabilidade de sequências de palavras via Regra da Cadeia e Suposição de Markov de ordem $n-1$: $P(w_1, \dots, w_m) \approx \prod_i P(w_i \mid w_{i-n+1}^{i-1})$.

- Suavização (*Laplace / Add-$k$*, *Good-Turing*, *Kneser-Ney* / *Interpolation*) para lidar com n-gramas não vistos (zeros de probabilidade).

- Avaliação intrínseca via **Entropia Cruzada e Perplexidade ($PP = 2^{H(W)}$)**.

- Aplicação direta no GTAVI Cuts: Medir a **Entropia de Shannon / Diversidade Lexical e Surpresa informacional** dos primeiros 5 segundos do corte (evitando ganchos repetitivos ou gagueiras sem conteúdo).
