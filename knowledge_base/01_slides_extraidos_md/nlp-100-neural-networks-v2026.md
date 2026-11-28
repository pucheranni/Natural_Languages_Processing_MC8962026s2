# Slides Extraídos: `nlp-100-neural-networks-v2026.pptx`

- **Total de Slides:** 92
---

## Slide 1: André Santanchè

- Laboratory of Information Systems - LIS
- Instituto de Computação - UNICAMP
- NATURAL LANGUAGE PROCESSING
- Neural Networks for NLP
- October 2026

## Slide 2: Acknowledgments

- https://pessoal.dainf.ct.utfpr.edu.br/lcjunior/
- This course took the slides of my colleague Luiz Celso Gomes-Jr—to whom I extend my thanks—as a starting point. Slides that have been reused and/or adapted will bear the seal shown here.

## Slide 3: Acknowledgments

- CS 124: From Languages to Information
- Dan Jurafsky
- Winter 2026
- https://web.stanford.edu/class/cs124/
- Jurafsky, D. and Martin, J. H. (2025). Speech and Language Processing: An Introduction to Natural Language Processing, Computational Linguistics, and Speech Recognition with Language Models. 3rd edition. https://web.stanford.edu/~jurafsky/slp3/

## Slide 4: Logistic Regression

- Revision

## Slide 5: Model

- Classification Function
- Objective Function
- Optimization
- Algorithm
- Feature Representation
- Classification
- Summary

## Slide 6: Label Probability

- (Bernoulli Probability Mass Function - PMF)

## Slide 7: Probability becomes Cross-Entropy Loss


## Slide 8: Loss Slope as Derivative


## Slide 9: Decent: opposite direction to the slope with a learning rate η


## Slide 10: Learning: updating weights with the descent


## Slide 11: Short Summary


## Slide 12: Simulator

- https://santanche.github.io/nlp2learn/machine-learning/logistic-regression/simulation/

## Slide 13: Two Essential Videos

- https://youtu.be/aircAruvnKk?si=dXsjeYu0sFc-eoFv
- https://youtu.be/CqOfi41LfDw?si=KkASDA7PCG6RRldr

## Slide 14: Neural Network Unit

- x1
- x2
- xn
- Z
- w1
- w2
- wn
- y
- x0=1
- b
- f
- inspiration

## Slide 15: Neural Network Unit

- x1
- x2
- xn
- Z
- w1
- w2
- wn
- y
- f
- output
- inputs
- linear
- function
- activation
- function
- output
- linear combination of inputs
- non-linear activation function

## Slide 16: Neural Network Unit

- x1
- x2
- xn
- Z
- w1
- w2
- wn
- y
- x0=1
- f
- output
- inputs
- linear
- function
- activation
- function
- output
- linear combination of inputs
- non-linear activation function
- bias
- w0
- bias

## Slide 17: Zombie Logistic Regression

- GBC - Green Blood Cells

## Slide 18: Linear

- Logistic

## Slide 19: Logistic Regression

- Probability
- p(X)
- 0.5
- technological
- chemical

## Slide 20: Logistic Regression

- 0.5
- technological
- chemical
- 7.6
- 0.91
- x=[x1]
- w=[w1]
- b

## Slide 21: x=[7.6]

- w=[2.42]
- b=-16.11
- Logistic Regression
- 0.5
- technological
- chemical
- 7.6
- 0.91

## Slide 22: Sigmoid Activation Function

- x=[7.6]
- w=[2.42]
- b=-16.11
- x1
- Z
- y
- x0=1
- f
- b
- w1

## Slide 23: Logistic Regression

- x=[7.6]
- w=[2.42]
- b=-16.11
- x1
- Z
- y
- x0=1
- f
- 7.6
- 1
- b
- w1

## Slide 24: Logistic Regression

- x1
- Z
- y
- x0=1
- f
- 7.6
- 1
- -16.11
- x=[7.6]
- w=[2.42]
- b=-16.11
- 2.42

## Slide 25: Logistic Regression

- x1
- Z
- y
- x0=1
- f
- 7.6
- 1
- -16.11
- x=[7.6]
- w=[2.42]
- b=-16.11
- 2.42
- z=-16.11+2.42x7.6=2.82

## Slide 26: Logistic Regression

- x1
- Z
- 0.91
- x0=1
- f
- 7.6
- 1
- -16.11
- x=[7.6]
- w=[2.42]
- b=-16.11
- 2.42
- z=-16.11+2.42x7.6=2.82
- 0.5
- technological
- chemical
- 7.6
- 0.91

## Slide 27: Sigmoid Activation Function

- X=[7.6]
- w=[2.42]
- b=-16.11
- x1
- Z
- y
- x0=1
- f
- w1
- w0
- X=[1,7.6]
- w=[-16.11,2.42]

## Slide 28: Two Features

- GBC - Green Blood Cells
- GS - Green Substance

## Slide 29: Sigmoid Activation Function

- Two Features
- x1
- Z
- y
- x0=1
- f
- w1
- w0
- x=[1,5.6,46]
- w=[-33.19,1.60,0.47]
- x2
- w2

## Slide 30: x=[1,5.6,46]

- w=[-33.19,1.60,0.47]
- x1
- Z
- y
- x0=1
- f
- w1
- w0
- x2
- w2
- Sigmoid Activation Function
- Two Features

## Slide 31: x=[1,5.6,46]

- w=[-33.19,1.60,0.47]
- x1
- Z
- y
- x0=1
- f
- w1
- w0
- x2
- w2
- 5.6
- 1
- 46
- Sigmoid Activation Function
- Two Features

## Slide 32: x=[1,5.6,46]

- w=[-33.19,1.60,0.47]
- x1
- Z
- y
- x0=1
- f
- 1.6
- -33.19
- x2
- 0.47
- 5.6
- 1
- 46
- Sigmoid Activation Function
- Two Features

## Slide 33: x=[1,5.6,46]

- w=[-33.19,1.60,0.47]
- y=0.94
- x1
- Z
- 0.94
- x0=1
- f
- 1.6
- -33.19
- x2
- 0.47
- 5.6
- 1
- 46
- Sigmoid Activation Function
- Two Features

## Slide 34: Vector Representation


## Slide 35: Perceptrons

- A very simple neural unit
- Binary output  (0 or 1)
- No non-linear activation function
- (Jurafsky, 2026)

## Slide 36: x1

- perceptron
- x2
- 1
- 1
- y
- x0=1
- -1
- x1
- x2
- y
- 0
- 0
- 0
- 1
- 1
- 0
- 1
- 1
- Task 1
- Compute the value of y for each input.

## Slide 37: Task 1

- x1
- perceptron
- x2
- 1
- 1
- y
- x0=1
- -1
- x1
- x2
- y
- 0
- 0
- 0
- 0
- 1
- 0
- 1
- 0
- 0
- 1
- 1
- 1
- Compute the value of y for each input.
- AND

## Slide 38: Task 2

- x1
- perceptron
- x2
- ?
- ?
- y
- x0=1
- ?
- x1
- x2
- y
- 0
- 0
- 0
- 0
- 1
- 1
- 1
- 0
- 1
- 1
- 1
- 1
- What are the weights for computing the OR?
- OR

## Slide 39: Task 2

- x1
- perceptron
- x2
- 1
- 1
- y
- x0=1
- 0
- x1
- x2
- y
- 0
- 0
- 0
- 0
- 1
- 1
- 1
- 0
- 1
- 1
- 1
- 1
- What are the weights for computing the OR?
- OR

## Slide 40: Task 3

- x1
- x2
- y
- 0
- 0
- 0
- 0
- 1
- 1
- 1
- 0
- 1
- 1
- 1
- 0
- Set up a network to compute the XOR.
- XOR

## Slide 41: Not possible to capture XOR with a single perceptron

- adapted from (Jurafsky, 2026)

## Slide 42: Why? Perceptrons are linear classifiers

- Perceptron equation given x1 and x2, is the equation of a line
- w1x1 + w2x2 + b = 0
- (in standard linear format:     x2 = (−w1/w2)x1 + (−b/w2)    )
- This line acts as a decision boundary
- 0 if input is on one side of the line
- 1 if on the other side of the line
- (Jurafsky, 2026)

## Slide 43: Decision boundaries

- XOR is not a linearly separable function!
- (Jurafsky, 2026)

## Slide 44: Task 3

- x1
- x2
- y
- 0
- 0
- 0
- 0
- 1
- 1
- 1
- 0
- 1
- 1
- 1
- 0
- XOR
- x1
- x2
- x0=1
- -0.5
- -1.5
- 1
- 1
- 1
- 1
- 1
- -1
- OR
- AND
- XOR
- h0=1
- 0

## Slide 45: Task 3

- x1
- x2
- y
- 0
- 0
- 0
- 0
- 1
- 1
- 1
- 0
- 1
- 1
- 1
- 0
- XOR
- x0=1
- -0.5
- -1.5
- 1
- 1
- 1
- 1
- 1
- -1
- x1=0
- x2=0
- OR
- AND
- h1=0
- h2=0
- y=0
- XOR
- h0=1
- 0

## Slide 46: Task 3

- x1
- x2
- y
- 0
- 0
- 0
- 0
- 1
- 1
- 1
- 0
- 1
- 1
- 1
- 0
- XOR
- x0=1
- -0.5
- -1.5
- 1
- 1
- 1
- 1
- 1
- -1
- x1=0
- x2=1
- OR
- AND
- h1=1
- h2=0
- y=1
- XOR
- h0=1
- 0

## Slide 47: Task 3

- x1
- x2
- y
- 0
- 0
- 0
- 0
- 1
- 1
- 1
- 0
- 1
- 1
- 1
- 0
- XOR
- x0=1
- -0.5
- -1.5
- 1
- 1
- 1
- 1
- 1
- -1
- x1=1
- x2=0
- OR
- AND
- h1=1
- h2=0
- y=1
- XOR
- h0=1
- 0

## Slide 48: Task 3

- x1
- x2
- y
- 0
- 0
- 0
- 0
- 1
- 1
- 1
- 0
- 1
- 1
- 1
- 0
- XOR
- x0=1
- -0.5
- -1.5
- 1
- 1
- 1
- 1
- 1
- -1
- x1=1
- x2=1
- OR
- AND
- h1=1
- h2=1
- y=0
- XOR
- h0=1
- 0

## Slide 49: ReLU

- Rectified Linear Unit
- 0
- 1
- 1
- g(z)=max(0,z)

## Slide 50: XOR with ReLU

- x1
- x2
- y
- 0
- 0
- 0
- 0
- 1
- 1
- 1
- 0
- 1
- 1
- 1
- 0
- XOR
- x1
- x2
- x0=1
- σ
- σ
- σ
- 0
- -1
- 1
- 1
- 1
- 1
- 1
- -2
- ReLU
- adapted from (Jurafsky, 2026)
- ReLU
- h0=1
- 0

## Slide 51: XOR with ReLU

- x1
- x2
- y
- 0
- 0
- 0
- 0
- 1
- 1
- 1
- 0
- 1
- 1
- 1
- 0
- XOR
- x0=1
- 0
- -1
- 1
- 1
- 1
- 1
- 1
- -2
- x1=0
- x2=0
- h1=0
- h1=0
- h0=1
- 0
- y=0

## Slide 52: XOR with ReLU

- x1
- x2
- y
- 0
- 0
- 0
- 0
- 1
- 1
- 1
- 0
- 1
- 1
- 1
- 0
- XOR
- x0=1
- 0
- -1
- 1
- 1
- 1
- 1
- 1
- -2
- x1=0
- x2=1
- h1=1
- h1=0
- h0=1
- 0
- y=1

## Slide 53: XOR with ReLU

- x1
- x2
- y
- 0
- 0
- 0
- 0
- 1
- 1
- 1
- 0
- 1
- 1
- 1
- 0
- XOR
- x0=1
- 0
- -1
- 1
- 1
- 1
- 1
- 1
- -2
- x1=1
- x2=0
- h1=1
- h1=0
- h0=1
- 0
- y=1

## Slide 54: XOR with ReLU

- x1
- x2
- y
- 0
- 0
- 0
- 0
- 1
- 1
- 1
- 0
- 1
- 1
- 1
- 0
- XOR
- x0=1
- 0
- -1
- 1
- 1
- 1
- 1
- 1
- -2
- x1=1
- x2=1
- h1=2
- h1=1
- h0=1
- 0
- y=0

## Slide 55: Neural Network


## Slide 56: Complexity Problem

- Linearly Separable

## Slide 57: Complexity Problem

- Linearly Separable

## Slide 58: Task 4

- Given the following sample distribution comparing the temperature and germination rate of a seed type, propose a function capable of predicting the germination rate based on the temperature.
- _________
- Dada a seguinte distribuição de amostras, que confronta a temperatura e taxa de germinação de um tipo de semente. Proponha uma função capaz de predizer a taxa de germinação a partir da temperatura.

## Slide 59: Composing Functions

- https://santanche.github.io/nlp2learn/machine-learning/neural-network/essential/simulation/index.html

## Slide 60: Selecting a Sample


## Slide 61: Functions connected as “neurons”


## Slide 62: Softplus Activation Function


## Slide 63: Entering a sample value


## Slide 64: Computing Weight and Bias (path a)


## Slide 65: Computing the Softplus (path a)


## Slide 66: Computing Weight and Bias (path b)


## Slide 67: Computing the Softplus (path b)


## Slide 68: Adding both with their weights


## Slide 69: Side by Side


## Slide 70: Curves Contribution


## Slide 71: Selecting a Sample


## Slide 72: Network Perspective


## Slide 73: Activation Functions


## Slide 74: Feedforward Neural Networks

- Can also be called multi-layer perceptrons (or MLPs)  for historical reasons
- (Jurafsky, 2026)

## Slide 75: Returning to the Neural Network Unit

- x1
- x2
- xn
- Z
- w1
- w2
- wn
- y
- x0=1
- w0
- f

## Slide 76: Binary Logistic Regression as a 1-layer Network

- (we don't count the input layer in counting layers!)
- x1
- x2
- xn
- w1
- w2
- wn
- x0=1
- w0
- σ
- adapted from (Jurafsky, 2026)
- input layer
- (vector x)
- output layer
- (σ node)
- y is a scalar
- w is a vector
- y

## Slide 77: Binary Logistic Regression as a 1-layer Network

- (we don't count the input layer in counting layers!)
- x1
- x2
- xn
- x0=1
- S
- input layer
- (vector x)
- output layer
- (σ node)
- W is a vector
- y is a scalar
- w1
- w2
- wn
- w0
- adapted from (Jurafsky, 2026)

## Slide 78: Multinomial Logistic Regression as a 1-layer Network

- x1
- x2
- xn
- x0=1
- S
- input layer
- (vector x)
- output layer
- (softmax nodes)
- y is a vector
- W is a matrix
- S
- S
- adapted from (Jurafsky, 2026)

## Slide 79: Softmax Function

- One component:
- Proportion of the component relative to the vector.

## Slide 80: Softmax Function

- Reminder: softmax: a generalization of sigmoid
- For a vector z of dimensionality k, the softmax is:
- Example:
- z = [0.6,   1.1,  -1.5,   1.2,   3.2, -1.1]
- softmax(z) = [0.055, 0.090, 0.006, 0.099, 0.74, 0.010]
- (Jurafsky, 2026)

## Slide 81: Two-Layer Network with scalar output

- x1
- x2
- xn
- x0=1
- σ
- input layer
- (vector x)
- hidden units
- (σ nodes)
- W
- σ
- σ
- σ
- U
- output layer
- (σ node)
- adapted from (Jurafsky, 2026)
- could be a ReLU or tanh

## Slide 82: Two-Layer Network with scalar output

- x1
- x2
- xn
- x0=1
- σ
- input layer
- (vector x)
- hidden units
- (σ nodes)
- W
- σ
- σ
- σ
- U
- output layer
- (σ nodes)
- adapted from (Jurafsky, 2026)
- could be a ReLU or tanh
- σ

## Slide 83: Recognizing Images

- https://www.3blue1brown.com/lessons/neural-networks/

## Slide 84: Task 5

- Putting together everything you have learned, how would you use a multilayer network to classify words?
- __________
- Combinando tudo o que você aprendeu, como você utilizaria uma rede multicamadas para classificar palavras?

## Slide 85: André Santanchè

- https://www.ic.unicamp.br/~santanche/

## Slide 86: Acknowledgement

- Most used activation functions in Neural Networks
- AI ML – Artificial Intelligence and Machine Learning https://ai-artificial-intelligence.webyes.com.br/most-used-activation-functions-in-neural-networks/

## Slide 87: Acknowledgement

- By Nbarth - This vector image includes elements that have been taken or adapted from this file:, CC0, https://commons.wikimedia.org/w/index.php?curid=150411524

## Slide 88: Acknowledgement

- By BruceBlaus - Own work, CC BY 3.0, https://commons.wikimedia.org/w/index.php?curid=28761830

## Slide 89: Acknowledgement

- By User:Wiso - from en:Image:Neural network example.svg, vetorialization of en:Image:Neural network example.png, Public Domain, https://commons.wikimedia.org/w/index.php?curid=5084582

## Slide 90: Acknowledgement

- By Sebastian Raschka - http://sebastianraschka.com/Articles/2014_naive_bayes_1.html, CC BY-SA 4.0, https://commons.wikimedia.org/w/index.php?curid=60535469

## Slide 91: Acknowledgement

- Scikit Learn
- Examples/Classification
- Classifier Comparison
- https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html

## Slide 92: Licença

- Estes slides são concedidos sob uma Licença Creative Commons. Sob as seguintes condições: Atribuição, Uso Não-Comercial e Compartilhamento pela mesma Licença.
- Mais detalhes sobre a referida licença Creative Commons veja no link:http://creativecommons.org/licenses/by-nc-sa/3.0/
