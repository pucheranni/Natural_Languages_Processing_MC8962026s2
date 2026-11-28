# 26/10 — Recurrent Neural Networks (RNNs, LSTMs, GRUs)

- **Disciplina:** MC896 — Processamento de Línguas Naturais (2026.2 — Prof. André Santanchè, IC-UNICAMP)
- **Bloco:** Bloco 3: Modelos Sequenciais
---

## Conceitos-Chave e Formulação

- Processamento sequencial estado-a-estado $h_t = f(W h_{t-1} + U x_t)$, desvanecimento/explosão do gradiente (*vanishing/exploding gradients*).

- Mecanismos de portas em **LSTMs** (forget, input, output gates) e **GRUs**, RNNs Bidirecionais (BiLSTM) para marcação de sequência (POS Tagging / NER) e arquitetura Encoder-Decoder (Seq2Seq).
