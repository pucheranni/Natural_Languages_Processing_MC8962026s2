# Slides Extraídos: `nlp-105-neural-networks-learning-v2026.pptx`

- **Total de Slides:** 62
---

## Slide 1: André Santanchè

- Laboratory of Information Systems - LIS
- Instituto de Computação - UNICAMP
- NATURAL LANGUAGE PROCESSING
- Neural Networks for NLP
- Learning
- October 2026

## Slide 2: Logistic Regression

- Revision

## Slide 3: Model

- Classification Function
- Objective Function
- Optimization
- Algorithm
- Feature Representation
- Classification
- Summary

## Slide 4: Label Probability

- (Bernoulli Probability Mass Function - PMF)

## Slide 5: Probability becomes Cross-Entropy Loss


## Slide 6: Loss Slope as Derivative


## Slide 7: Decent: opposite direction to the slope with a learning rate η


## Slide 8: Learning: updating weights with the descent


## Slide 9: Gradient Descent


## Slide 10: Let's first visualize for a single scalar w

- (Jurafsky, 2026)

## Slide 11: Gradient Descent

- by Gemini

## Slide 12: Let's first visualize for a single scalar w

- So we'll move positive
- (Jurafsky, 2026)

## Slide 13: Imagine 2 dimensions, w and b

- Visualizing the gradient vector at the red point
- It has two dimensions shown in the x-y plane
- (Jurafsky, 2026)

## Slide 14: 5

- 10
- 2
- [5,10,2]

## Slide 15: The gradient

- We’ll represent ŷ as f (x; θ) to make the dependence of θ more obvious:
- The final equation for updating θ based on the gradient is thus
- (Jurafsky, 2026)

## Slide 16: Computation Graphs

- x
- v=x²
- u=-v
- f(x)=-x²

## Slide 17: Why Computation Graphs

- For training, we need the derivative of the loss with respect to each weight in every layer of the network
- But the loss is computed only at the very end of the network!
- Solution: error backpropagation (Rumelhart, Hinton, Williams, 1986)
- Backprop is a special case of backward differentiation
- Which relies on computation graphs.
- ‹#›
- (Jurafsky, 2026)

## Slide 18: Computation Graphs

- A computation graph represents the process of computing a mathematical expression
- ‹#›
- (Jurafsky, 2026)

## Slide 19: Function

- f(x)=-x²

## Slide 20: Derivative

- df
- —-=-2x
- dx
- f(x)=-x²

## Slide 21: Functions

- v(x) = x²
- u(y) = -y
- f(x) = u(v(x))

## Slide 22: Derivatives

- dv
- —- = 2x
- dx
- v(x) = x²
- u(y) = -y
- f(x) = u(v(x))
- df     du  dv
- —- = —- . —- = -1.2.x = -2.x
- dx    dv   dx
- du
- —- = -1
- dy

## Slide 23: Computation Graph

- dv
- —- = 2x
- dx
- v(x) = x²
- f(x) = u(v(x))
- df     du  dv
- —- = —- . —- = -1.2.a = -2.a
- dx    dv   dx
- du
- —- = -1
- dy
- u(y) = -y
- x
- v=x²
- u=-v

## Slide 24: Forward Pass

- dv
- —- = 2x
- dx
- v(x) = x²
- f(x) = u(v(x))
- df     du  dv
- —- = —- . —- = -1.2.a = -2.a
- dx    dv   dx
- du
- —- = -1
- dy
- u(y) = -y
- x
- v=x²
- u=-v
- x=2

## Slide 25: Forward Pass

- dv
- —- = 2x
- dx
- v(x) = x²
- f(x) = u(v(x))
- df     du  dv
- —- = —- . —- = -1.2.a = -2.a
- dx    dv   dx
- du
- —- = -1
- dy
- u(y) = -y
- x
- v=x²
- u=-v
- x=2
- v=4

## Slide 26: Forward Pass

- dv
- —- = 2x
- dx
- v(x) = x²
- f(x) = u(v(x))
- df     du  dv
- —- = —- . —- = -1.2.a = -2.a
- dx    dv   dx
- du
- —- = -1
- dy
- u(y) = -y
- x
- v=x²
- u=-v
- x=2
- v=4
- u=-4

## Slide 27: Backward Pass

- dv
- —- = 2x
- dx
- v(x) = x²
- f(x) = u(v(x))
- df     du  dv
- —- = —- . —- = -1.2.a = -2.a
- dx    dv   dx
- du
- —- = -1
- dy
- u(y) = -y
- x
- v=x²
- u=-v
- x=2
- v=4
- u=-4
- du
- —-=1
- du

## Slide 28: Backward Pass

- dv
- —- = 2x
- dx
- v(x) = x²
- f(x) = u(v(x))
- df     du  dv
- —- = —- . —- = -1.2.a = -2.a
- dx    dv   dx
- du
- —- = -1
- dy
- u(y) = -y
- x
- v=x²
- u=-v
- x=2
- v=4
- u=-4
- du
- —-=-1
- dv
- du
- —-=1
- du

## Slide 29: Backward Pass

- dv
- —- = 2x
- dx
- v(x) = x²
- f(x) = u(v(x))
- df     du  dv
- —- = —- . —- = -1.2.a = -2.a
- dx    dv   dx
- du
- —- = -1
- dy
- u(y) = -y
- x
- v=x²
- u=-v
- x=2
- v=4
- u=-4
- du
- —-=-1
- dv
- du
- —-=-1
- dv
- du
- —-=1
- du

## Slide 30: Backward Pass

- dv
- —- = 2x
- dx
- v(x) = x²
- f(x) = u(v(x))
- df     du  dv
- —- = —- . —- = -1.2.a = -2.a
- dx    dv   dx
- du
- —- = -1
- dy
- u(y) = -y
- x
- v=x²
- u=-v
- x=2
- v=4
- u=-4
- du
- —-=-1
- dv
- du
- —-=-1
- dv
- dv
- —-=4
- dx
- du
- —-=1
- du

## Slide 31: Backward Pass

- dv
- —- = 2x
- dx
- v(x) = x²
- f(x) = u(v(x))
- df     du  dv
- —- = —- . —- = -1.2.a = -2.a
- dx    dv   dx
- du
- —- = -1
- dy
- u(y) = -y
- x
- v=x²
- u=-v
- x=2
- v=4
- u=-4
- du
- —-=-1
- dv
- du
- —-=-1
- dv
- dv
- —-=4
- dx
- du
- —-=-4
- dx
- du
- —-=1
- du

## Slide 32: Computation Graphs

- more complex example

## Slide 33: Task 1

- Produce the computation graph for:

## Slide 34: Example:

- ‹#›
- Computations:
- (Jurafsky, 2026)

## Slide 35: Task 2

- Compute the forward pass considering: a=3, b=1, and c=-2.

## Slide 36: Example:

- ‹#›
- Computations:
- (Jurafsky, 2026)

## Slide 37: Backwards differentiation in computation graphs

- The importance of the computation graph comes from the backward pass
- This is used to compute the derivatives that we’ll need for the weight update.
- (Jurafsky, 2026)

## Slide 38: Example

- ‹#›
- We want:
- (Jurafsky, 2026)

## Slide 39: The chain rule

- Computing the derivative of a composite function:
- f (x) = u(v(x))
- f (x) = u(v(w(x)))
- (Jurafsky, 2026)

## Slide 40: Example

- ‹#›
- (Jurafsky, 2026)

## Slide 41: Example

- ‹#›
- (Jurafsky, 2026)

## Slide 42: Example

- (Jurafsky, 2026)

## Slide 43: Task 3

- Compute the backward pass for the graph:

## Slide 44: Example

- (Jurafsky, 2026)

## Slide 45: Two-Layer Network with scalar output

- input layer
- (vector x)
- hidden units
- (σ nodes)
- output layer
- (σ node)
- adapted from (Jurafsky, 2026)
- could be a ReLU or tanh
- x1
- x2
- xn
- x0=1
- σ2
- σ1
- σ3
- h0=1
- σ

## Slide 46: Multi-layer Notation

- adapted from (Jurafsky, 2026)
- x1
- x2
- xn
- x0=1
- σ2
- W[1]
- σ1
- σ3
- σ
- W[2]
- a[0]
- a[1]
- a[2]
- b[1]
- b[2]
- h0=1

## Slide 47: adapted from (Jurafsky, 2026)

- x1
- x2
- xn
- x0=1
- σ2
- W[1]
- σ1
- σ3
- σ
- W[2]
- a[0]
- a[1]
- a[2]
- b[1]
- b[2]
- h0=1
- a[0]

## Slide 48: adapted from (Jurafsky, 2026)

- x1
- x2
- xn
- x0=1
- σ2
- W[1]
- σ1
- σ3
- σ
- W[2]
- a[0]
- a[1]
- a[2]
- b[1]
- b[2]
- h0=1
- a[0]
- a[1]=g[1](z[1])
- z[1]=W[1]a[0]+b[1]
- e.g., ReLU

## Slide 49: adapted from (Jurafsky, 2026)

- x1
- x2
- xn
- x0=1
- σ2
- W[1]
- σ1
- σ3
- σ
- W[2]
- a[0]
- a[1]
- a[2]
- b[1]
- b[2]
- h0=1
- a[0]
- a[1]=g[1](z[1])
- z[1]=W[1]a[0]+b[1]
- e.g., ReLU
- y=a[2]
- a[2]=g[2](z[2])
- z[2]=W[2]a[1]+b[2]
- e.g., sigmoid or sofmax

## Slide 50: Recognizing Images

- https://www.3blue1brown.com/lessons/neural-networks/

## Slide 51: What is backpropagation really doing?

- https://www.3blue1brown.com/lessons/backpropagation

## Slide 52: Cost vs Loss

- Loss Function (or Error Function): Quantifies how wrong a model's prediction is on a single training example.
- Cost Function (or Objective Function): Quantifies the average (or total) error across the entire dataset or mini-batch.

## Slide 53: Cost


## Slide 54: How Weight Affects Cost

- see animation: https://www.3blue1brown.com/lessons/backpropagation

## Slide 55: x1

- x2
- xn
- x0=1
- σ
- W[1]
- σ
- σ
- σ
- W[2]
- a[0]
- a[1]
- a[2]
- b[1]
- b[2]
- Multi-layer Notation

## Slide 56: x1

- x2
- xn
- x0=1
- σ
- W[1]
- σ
- σ
- σ
- W[2]
- a[0]
- a[1]
- a[2]
- b[1]
- b[2]
- Multi-layer Notation

## Slide 57: How Weight Affects Cost

- see animation: https://www.3blue1brown.com/lessons/backpropagation

## Slide 58: Cost vs Computation Graph

- dv
- —-
- dx
- v(x) = x²
- f(x) = u(v(x))
- df     du  dv
- —- = —- . —-
- dx    dv   dx
- du
- —-
- dy
- u(y) = -y
- x
- v=x²
- u=-v
- C0(a[L](z[L](w[L]))

## Slide 59: Computation Graph


## Slide 60: André Santanchè

- https://www.ic.unicamp.br/~santanche/

## Slide 61: Acknowledgement

- By Jacopo Bertolotti - https://twitter.com/j_bertolotti/status/1121054414066810881, CC0, https://commons.wikimedia.org/w/index.php?curid=78332649

## Slide 62: Licença

- Estes slides são concedidos sob uma Licença Creative Commons. Sob as seguintes condições: Atribuição, Uso Não-Comercial e Compartilhamento pela mesma Licença.
- Mais detalhes sobre a referida licença Creative Commons veja no link:http://creativecommons.org/licenses/by-nc-sa/3.0/
