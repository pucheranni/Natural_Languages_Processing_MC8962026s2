# 23/11 — Post-Training, Instruction Following, Prompting e PEFT (LoRA)

- **Disciplina:** MC896 — Processamento de Línguas Naturais (2026.2 — Prof. André Santanchè, IC-UNICAMP)
- **Bloco:** Bloco 3: Alinhamento Pós-Treinamento, Adaptação Eficiente e Projeto 3 (`techniques/instructions/` & `techniques/prompt/`)
- **Prazo Oficial Atualizado (Mural 21/11):** Entrega Escrita e Apresentação do Projeto 3 em **30/11/2026**

---

## Conceitos-Chave e Formulação

- **Pré-treinamento vs. Pós-treinamento (*Post-Training*):**
  - Modelos base (*base models* como `gpt2`, `distilgpt2`, `SmolLM2-135M`) são treinados apenas para prever o próximo token ($P(w_t \mid w_{<t})$): ao receber uma pergunta, continuam o documento ou entram em loop sem saber parar.
  - **Supervised Fine-Tuning (SFT / Instruction Tuning):** Ajuste fino supervisionado em pares `(instrução, resposta)` calculando a Cross-Entropy Loss apenas nos tokens da resposta, ensinando formato conversacional e parada explícita (`<|endoftext|>` / `<|im_end|>`), como demonstrado em `LaMini-GPT-124M` vs `distilgpt2` (redução de loss de `2.68` para `0.75`).
  - **Alinhamento por Preferência (RLHF / DPO — Direct Preference Optimization):** Alinha o modelo a preferências humanas (`chosen` vs `rejected`), como no par `SmolLM2-135M` $\to$ `SmolLM2-135M-Instruct` (SFT + DPO no UltraFeedback).
- ** Adaptação sem Alterar Pesos (*Prompt Engineering & In-Context Learning* — `Qwen3-0.6B` e `Qwen3-1.7B`):**
  - **Zero-shot, One-shot e Few-shot Learning:** Condicionamento da distribuição preditiva apenas pelo contexto de entrada (ex.: 1 exemplo muda $\log P(\text{fromage})$ de $-15.77$ para $-1.34$).
  - **Chain-of-Thought (CoT) & Thinking Mode:** Geração de passos intermediários de raciocínio (*"Let's think step by step"* / `<think>...</think>` no Qwen3) antes da decisão estruturada.
  - **Vulnerabilidade a Prompt Injection:** Necessidade de guardrails simbólicos/NLI na validação do grafo extraído.
- **PEFT (*Parameter-Efficient Fine-Tuning* — LoRA / QLoRA / Adapters):**
  - Congela a matriz pré-treinada $W_0 \in \mathbb{R}^{d \times k}$ e aprende apenas matrizes de posto baixo $B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times k}$ com $r \ll \min(d, k)$:
    $$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} B A$$
  - Viabiliza especializar Transformers/SLMs para NER clínico, Extração de Relações ou *Breaking Sentences* com $<1\%$ dos parâmetros treináveis!
