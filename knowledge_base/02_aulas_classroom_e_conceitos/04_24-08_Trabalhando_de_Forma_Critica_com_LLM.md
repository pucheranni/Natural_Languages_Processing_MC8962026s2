# 24/08 — Trabalhando de Forma Crítica com um LLM

- **Disciplina:** MC896 — Processamento de Línguas Naturais (2026.2 — Prof. André Santanchè, IC-UNICAMP)
- **Bloco:** Bloco Transversal: Engenharia & Auditoria de LLMs
---

## Conceitos-Chave e Formulação

- Alucinações, viés de confirmação, fragilidade a prompts mal especificados e necessidade de **validação determinística externa (Guardrails & Verificadores)**.

- Como avaliar criticamente saídas geradas por modelos generativos em tarefas de extração e sumarização.

- Aplicação direta no GTAVI Cuts: Não confiar cegamente no `virality_score` ou no título gerado pela IA da Real Oficial (ex: o caso real `'O crédito é uma merda'` que a IA pontuou com 81/100 mas violava o patrocinador `conta.vc`, além dos 4 clipes de preenchimento `'Corte automático para completar a cobertura'`).
