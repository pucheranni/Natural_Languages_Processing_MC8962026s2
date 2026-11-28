# 31/08 — Information Extraction (Métricas Precision, Recall, F1)

- **Disciplina:** MC896 — Processamento de Línguas Naturais (2026.2 — Prof. André Santanchè, IC-UNICAMP)
- **Bloco:** Bloco 1: Avaliação de Extração de Informação
---

## Conceitos-Chave e Formulação

- Avaliação rigorosa de extratores: Matriz de confusão, **Precision** ($P = TP / (TP + FP)$), **Recall** ($R = TP / (TP + FN)$) e **F1-Score** ($2PR / (P + R)$).

- Trade-off Precision vs. Recall: quando a capacidade de publicação é limitada (3 cortes/dia no TikTok), **Precision@K** é muito mais crítica que Recall.

- Aplicação direta no GTAVI Cuts: Calibrar nossos filtros para maximizar `Precision@3` (garantir que os 3 clipes postados no dia sejam 100% livres de filler, livres de conflito com patrocinador e com gancho PT-BR nos primeiros 3s).
