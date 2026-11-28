# 04/11 e 09-11/11 — Attention, Transformers & NER Lab

- **Disciplina:** MC896 — Processamento de Línguas Naturais (2026.2 — Prof. André Santanchè, IC-UNICAMP)
- **Bloco:** Bloco 3: Arquitetura Transformer
---

## Conceitos-Chave e Formulação

- Gargalo do vetor de contexto fixo no Seq2Seq e mecanismo de **Atenção**: $\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$.

- **Self-Attention, Multi-Head Attention, Positional Encoding**, conexões residuais e LayerNorm (*'Attention Is All You Need'*).

- Modelos **Encoder-only (BERT / RoBERTa)**: *Masked Language Modeling (MLM)* e fine-tuning para **NER (Token Classification)** e classificação de sentenças (`[CLS]`).
