# 26/08 — Extração de Informação (IE) e Grafos de Conhecimento (KG)

- **Disciplina:** MC896 — Processamento de Línguas Naturais (2026.2 — Prof. André Santanchè, IC-UNICAMP)
- **Bloco:** Bloco 1: Information Extraction & Knowledge Graphs (Base do Projeto 1)
---

## Conceitos-Chave e Formulação

- Pipeline clássico de Extração de Informação: Reconhecimento de Entidades Nomeadas (NER), Extração de Relações `(Sujeito, Predicado, Objeto)` e construção de **Knowledge Graphs (KG)**.

- Padrões léxico-sintáticos (Hearst patterns), expressões regulares estruturadas, dicionários controlados e resolução de correferência/negação (Assertion Status: *presente*, *ausente/negado*, *condicional*).

- Aplicação direta no GTAVI Cuts: Extrair triplas de evento de cada corte `(Streamer/NPC, Ação/Reação, Objeto/Cenário)` — ex: `(Cokinha, Reagiu_Com_Grito, Bug_Moto_Voando)` vs `(NPC_Inglês, Falou_Cutscene, Diálogo_Missão)` — para separar gameplay/reação autêntica de cutscenes passivas.
