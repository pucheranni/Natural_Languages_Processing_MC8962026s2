# 21/09 — Machine Learning and Text Classification I (`nlp-080-ml-text-classification-v2026.pptx`)

- **Disciplina:** MC896 — Processamento de Línguas Naturais (2026.2 — Prof. André Santanchè, IC-UNICAMP)
- **Bloco:** Bloco 2: Classificação de Texto & Análise de Sentimentos
---

## Conceitos-Chave e Formulação

- Classificação supervisionada de texto: **Naive Bayes Multinomial** (log-verossimilhanças $\log P(c) + \sum_k \log P(w_k \mid c)$ com suavização de Laplace) e Regressão Logística.

- Engenharia de features textuais (unigramas, bigramas, léxicos de sentimento/emoção, pontuação de exclamação/interrogação).

- Aplicação direta no GTAVI Cuts: Classificador Naive Bayes + Léxico de Polaridade/Ação para separar automaticamente: `(1) Reação Explosiva / Gameplay Viral`, `(2) Cutscene Passiva em Inglês`, `(3) Risco de Brand Safety / Reclamação Financeira`.
