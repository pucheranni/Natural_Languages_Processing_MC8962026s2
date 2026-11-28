# Slides Extraídos: `nlp-110-deep-learning-v2026.pptx`

- **Total de Slides:** 48
---

## Slide 1: André Santanchè

- Laboratory of Information Systems - LIS
- Instituto de Computação - UNICAMP
- NATURAL LANGUAGE PROCESSING
- Deep Learning for NLP
- October 2026

## Slide 2: Acknowledgments

- https://pessoal.dainf.ct.utfpr.edu.br/lcjunior/
- This course took the slides of my colleague Luiz Celso Gomes-Jr—to whom I extend my thanks—as a starting point. Slides that have been reused and/or adapted will bear the seal shown here.

## Slide 3: Acknowledgments

- CS 242: Information Retrieval & Web Search
- Vagelis Hristidis
- Spring 2015
- https://web.archive.org/web/20180520170332/http://www.cs.ucr.edu/%7Evagelis/classes/CS242/

## Slide 4: Neural Network Design Patterns


## Slide 5: Níveis de Abstração


## Slide 6: Feedforward Neural Network

- Presentation Approach

## Slide 7: Two-Layer Network with scalar output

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

## Slide 8: adapted from (Jurafsky, 2026)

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

## Slide 9: x1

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
- a[2]
- b[1]
- b[2]
- h0=1
- 1
- n+1
- a[1]
- n+1
- 3
- 4

## Slide 10: x1

- x2
- xn
- σ2
- σ1
- σ3
- σ
- 1
- n+1
- n+1
- 3
- 4
- Simplified Representation
- (hiding bias)

## Slide 11: Word2Vec as a Neural Network


## Slide 12: Word2Vec

- Popular embedding method
- Very fast to train
- (Jurafsky, 2026)

## Slide 13: Two Matrices

- embedding size
- e.g., 300
- number of words
- e.g., 30.000
- Target
- Context
- embedding size
- e.g., 300

## Slide 14: Word2Vec

- Target and Context
- (Jurafsky, 2026)

## Slide 15: Skip-Gram Training data

- ‹#›
- …lemon, a [tablespoon of  apricot  jam,   a]  pinch…
- c1     c2           c3    c4
- [target]
- (Jurafsky, 2026)

## Slide 16: Word2vec: how to learn vectors

- Given the set of positive and negative training instances, and an initial set of embedding vectors
- The goal of learning is to adjust those word vectors such that we:
- Maximize the similarity of the target word, context word pairs (w , cpos) drawn from the positive data
- Minimize the similarity of the (w , cneg) pairs drawn from the negative data.
- (Jurafsky, 2026)

## Slide 17: Intuition of one step of gradient descent

- (Jurafsky, 2026)

## Slide 18: Task 1

- Draw a neural network diagram for Word2Vec that, upon training, yields the same Target and Context matrices.
- ___________
- Escreva um diagrama de uma rede neural para o Word2Vec que, ao ser treinada, resulte nas mesmas matrizes Target e Context.
- embedding size
- e.g., 300
- number of words
- e.g., 30.000
- Target
- Context
- embedding size
- e.g., 300

## Slide 19: Subtask 1.1

- Autoencoder inspired mapping.

## Slide 20: Autoencoder

- Proposed by (LeCun, 1987)
- Reconstruct d-dimensional input (i.e., observation) vectors as d-dimensional output vectors (Bourlard & Kabil, 2022)
- Two parts: an encoder and a decoder
- (Lopez Pinaya et al., 2020)

## Slide 21: Autoencoder Architecture

- (Lopez Pinaya et al., 2020)
- (Li et al., 2020)

## Slide 22: Autoencoder Applications

- (Lopez Pinaya et al., 2020)
- Undercomplete autoencoder
- Denoising autoencoder

## Slide 23: Subtask 1.1

- Consider the labels for the cardinal directions: north, south, east, and west. Propose an autoencoder network architecture to reconstruct the four labels using two hidden neurons.
- _____
- Considere os rótulos para os pontos cardeais: norte, sul, leste e oeste. Proponha uma arquitetura de rede autoencoder para reconstruir os quatro rótulos utilizando dois neurônios ocultos.

## Slide 24: Subtask 1.1

- One-hot Encoding
- 0
- 0
- 1
- 0
- north
- south
- east
- west
- 0
- 0
- 0
- 1
- 0
- 1
- 0
- 0
- 1
- 0
- 0
- 0
- north
- south
- east
- west

## Slide 25: 2

- I2
- I3
- I4
- I1
- σ1
- σ2
- O2
- O3
- O4
- O1
- 1
- north
- south
- east
- west
- north
- south
- east
- west
- 5
- 5
- 3
- 4
- Subtask 1.1

## Slide 26: 2

- 5
- 3
- 4
- Subtask 1.1
- Embedding

## Slide 27: Subtask 1.2

- Manually set the weights between the layers to achieve the desired result.
- _____
- Defina manualmente os pesos entre as camadas para obter o resultado desejado.

## Slide 28: Cardinal Directions Embeddings

- https://santanche.github.io/nlp2learn/machine-learning/neural-network/feedforward/

## Slide 29: Model

- Classification Function
- Objective Function
- Optimization
- Algorithm
- Feature Representation
- Classification
- Summary
- epoch

## Slide 30: Tanh Activation Function


## Slide 31: Epoch x Loss

- CS231n: Deep Learning for Computer Vision
- https://cs231n.github.io/neural-networks-3/

## Slide 32: Subtask 1.3

- Adapt the network to perform the following translation into a sequence of two symbols:
- _____
- Adapte a rede para realizar a seguinte tradução para uma sequência de dois símbolos:
- north
- |^
- south
- |v
- east
- ->
- west
- <-

## Slide 33: Adapt the network to perform the following translation for the images:

- _____
- Adapte a rede para realizar a seguinte tradução para as imagens:
- Subtask 1.4
- north
- south
- west
- east

## Slide 34: Word2Vec

- Two model architectures:
- continuous bag-of-words (CBOW): predicts the current word from the window of surrounding context words. faster.
- continuous skip-gram: uses the current word to predict the surrounding window of context words. weighs nearby context words more heavily than more distant context words. more precise.

## Slide 35: Architectures

- (Mikolov et al., 2013)

## Slide 36: Word2vec – Continuous Bag of Word

- E.g. “The cat sat on floor”
- Window size = 2
- the
- cat
- on
- floor
- sat
- (Hristidis, 2015)

## Slide 37: 0

- 1
- 0
- 0
- 0
- 0
- 0
- 0
- …
- 0
- 0
- 0
- 0
- 1
- 0
- 0
- 0
- 0
- …
- 0
- cat
- on
- 0
- 0
- 0
- 0
- 0
- 0
- 0
- 1
- …
- 0
- Input layer
- Hidden layer
- sat
- Output layer
- V-dim
- V-dim
- N-dim
- V-dim
- N will be the size of word vector
- We must learn W and W’
- (Hristidis, 2015)

## Slide 38: (Hristidis, 2015)


## Slide 39: (Hristidis, 2015)


## Slide 40: (Hristidis, 2015)


## Slide 41: (Hristidis, 2015)


## Slide 42: (Mikolov et al., 2013)


## Slide 45: André Santanchè

- https://www.ic.unicamp.br/~santanche/

## Slide 46: Acknowledgement

- Most used activation functions in Neural Networks
- AI ML – Artificial Intelligence and Machine Learning https://ai-artificial-intelligence.webyes.com.br/most-used-activation-functions-in-neural-networks/

## Slide 47: References

- Bourlard, H., & Kabil, S. H. (2022). Autoencoders reloaded. Biological Cybernetics, 116(4), 389–406. https://doi.org/10.1007/S00422-022-00937-6
- Jurafsky, Dan. CS 124: From Languages to Information. Winter 2026. https://web.stanford.edu/class/cs124/
- LeCun, Y. (1987). PhD thesis: Modeles connexionnistes de l’apprentissage (connectionist learning models).
- Lopez Pinaya, W. H., Vieira, S., Garcia-Dias, R., & Mechelli, A. (2020). Autoencoders. Machine Learning: Methods and Applications to Brain Disorders, 193–208. https://doi.org/10.1016/B978-0-12-815739-8.00011-0
- Li, P., Pei, Y., & Li, J. (2023). A comprehensive survey on design and application of autoencoder in deep learning. Applied Soft Computing, 138, 110176. https://doi.org/10.1016/J.ASOC.2023.110176
- Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). Efficient Estimation of Word Representations in Vector Space. 1st International Conference on Learning Representations, ICLR 2013 - Workshop Track Proceedings. https://arxiv.org/abs/1301.3781v3
- Mikolov, T., Yih, W., & Zweig, G. (2013). Linguistic Regularities in Continuous Space Word Representations. Proc. 2013 Conf. of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, 746–751. https://aclanthology.org/N13-1090

## Slide 48: Licença

- Estes slides são concedidos sob uma Licença Creative Commons. Sob as seguintes condições: Atribuição, Uso Não-Comercial e Compartilhamento pela mesma Licença.
- Mais detalhes sobre a referida licença Creative Commons veja no link:http://creativecommons.org/licenses/by-nc-sa/3.0/
