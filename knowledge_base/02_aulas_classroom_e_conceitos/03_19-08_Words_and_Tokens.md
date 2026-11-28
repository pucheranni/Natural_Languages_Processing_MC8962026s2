# 19/08 — Words and Tokens (Tokenização, Normalização, Lei de Zipf)

- **Disciplina:** MC896 — Processamento de Línguas Naturais (2026.2 — Prof. André Santanchè, IC-UNICAMP)
- **Bloco:** Bloco 1: Recuperação de Informação & Morfologia
---

## Conceitos-Chave e Formulação

- Segmentação de texto em tokens (*word tokenization*, subwords/BPE), normalização (remoção de acentos, *case folding*), *stemming* vs. *lemmatization* e remoção de *stopwords*.

- Lei de Zipf ($f \propto 1/r$): poucas palavras funcionais dominam a frequência bruta, enquanto os termos de cauda média carregam o poder discriminativo.

- Aplicação direta no GTAVI Cuts: Normalização morfológica PT-BR e ponderação sublinear de frequência para que bordões repetitivos do streamer ('mano', 'tipo', 'cara') não inflem artificialmente a similaridade entre dois cortes diferentes.
