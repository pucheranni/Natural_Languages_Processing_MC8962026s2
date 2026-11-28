# 17/08 — Boolean and Ranked Retrieval (Índice Invertido)

- **Disciplina:** MC896 — Processamento de Línguas Naturais (2026.2 — Prof. André Santanchè, IC-UNICAMP)
- **Bloco:** Bloco 1: Recuperação de Informação
---

## Conceitos-Chave e Formulação

- Recuperação Booleana (`AND`, `OR`, `NOT`) e construção de **Índice Invertido** (dicionário de termos -> *postings lists* com `doc_id`, frequência e posições).

- Transição para Recuperação Ranqueada: por que consultas booleanas puras falham (ou retornam 0 documentos ou milhares sem ordem de relevância).

- Aplicação direta no GTAVI Cuts: Indexação invertida instantânea das legendas de vídeos longos para localizar em milissegundos onde o streamer mencionou termos-chave (`bug`, `polícia`, `voando`, `missão`) e filtro booleano estrito `NOT` para palavras proibidas pelo patrocinador (`conta.vc`).
