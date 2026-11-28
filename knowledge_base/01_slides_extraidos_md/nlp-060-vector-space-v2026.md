# Slides Extraídos: `nlp-060-vector-space-v2026.pptx`

- **Total de Slides:** 141
---

## Slide 1: André Santanchè

- Laboratory of Information Systems - LIS
- Instituto de Computação - UNICAMP
- NATURAL LANGUAGE PROCESSING
- Vector Space
- September 2026

## Slide 2: Acknowledgments

- Manning, C. D., Raghavan, P., & Schütze, H. (2009). Introduction to Information Retrieval. Cambridge University Press. https://nlp.stanford.edu/IR-book/
- Hinrich Schütze and Christina Lioma
- 08/02/2011
- https://nlp.stanford.edu/IR-book/ppt/

## Slide 3: Acknowledgments

- CS 124: From Languages to Information
- Dan Jurafsky
- Winter 2026
- https://web.stanford.edu/class/cs124/
- Jurafsky, D. and Martin, J. H. (2025). Speech and Language Processing: An Introduction to Natural Language Processing, Computational Linguistics, and Speech Recognition with Language Models. 3rd edition. https://web.stanford.edu/~jurafsky/slp3/

## Slide 4: Acknowledgments

- https://pessoal.dainf.ct.utfpr.edu.br/lcjunior/
- This course took the slides of my colleague Luiz Celso Gomes-Jr—to whom I extend my thanks—as a starting point. Slides that have been reused and/or adapted will bear the seal shown here.

## Slide 5: Ranked Retrieval


## Slide 6: Acknowledgments

- Manning, C. D., Raghavan, P., & Schütze, H. (2009). Introduction to Information Retrieval. Cambridge University Press. https://nlp.stanford.edu/IR-book/
- Hinrich Schütze and Christina Lioma
- 30/10/2010
- https://nlp.stanford.edu/IR-book/ppt/

## Slide 7: Acknowledgments

- Manning, C. D., Raghavan, P., & Schütze, H. (2009). Introduction to Information Retrieval. Cambridge University Press. https://nlp.stanford.edu/IR-book/
- Pandu Nayak and Prabhakar Raghavan
- CS 276 / LING 286: Information Retrieval and Web Search
- Spring quarter 2019
- https://web.stanford.edu/class/cs276/

## Slide 8: Ranked retrieval

- Thus far, our queries have all been Boolean.
- Documents either match or don’t.
- Good for expert users with precise understanding of their needs and of the collection.
- Also good for applications: Applications can easily consum 1000s of results.
- Not good for the majority of users
- Most users are not capable of writing Boolean queries . . .
- . . . or they are, but they think it’s too much work.
- Most users don’t want to wade through 1000s of results.
- This is particularly true of web search.
- (Schütze and Lioma, 2010)

## Slide 9: No problem in ranked retrieval

- With ranking, large result sets are not an issue.
- Just show the top 10 results
- Doesn’t overwhelm the user
- Premise: the ranking algorithm works: More relevant results are ranked higher than less relevant results.
- (Schütze and Lioma, 2010)

## Slide 10: Binary incidence matrix

- Anthony and  Cleopatra
- Julius Caesar
- The  Tempest
- Hamlet
- Othello
- Macbeth . . .
- ANTHONY
- BRUTUS
- CAESAR
- CALPURNIA
- CLEOPATRA
- MERCY
- WORSER
- . . .
- 1
- 1
- 1
- 0
- 1
- 1
- 1
- 1
- 1
- 1
- 1
- 0
- 0
- 0
- 0
- 0
- 0
- 0
- 0
- 1
- 1
- 0
- 1
- 1
- 0
- 0
- 1
- 1
- 0
- 0
- 1
- 0
- 0
- 1
- 1
- 1
- 0
- 1
- 0
- 0
- 1
- 0
- Each document is represented as a binary vector ∈ {0, 1}|V|.
- (Schütze and Lioma, 2010)

## Slide 11: Count matrix

- Each document is now represented as a count vector ∈ N|V|.
- Anthony and  Cleopatra
- Julius Caesar
- The  Tempest
- Hamlet
- Othello
- Macbeth . . .
- ANTHONY
- BRUTUS
- CAESAR
- CALPURNIA
- CLEOPATRA
- MERCY
- WORSER
- . . .
- 157
- 4
- 232
- 0
- 57
- 2
- 2
- 73
- 157
- 227
- 10
- 0
- 0
- 0
- 0
- 0
- 0
- 0
- 0
- 3
- 1
- 0
- 2
- 2
- 0
- 0
- 8
- 1
- 0
- 0
- 1
- 0
- 0
- 5
- 1
- 1
- 0
- 0
- 0
- 0
- 8
- 5
- (Schütze and Lioma, 2010)

## Slide 12: Bag of words model

- We do not consider the order of words in a document.
- John is quicker than Mary and Mary is quicker than John are represented the same way.
- This is called a bag of words model.
- (Schütze and Lioma, 2010)

## Slide 13: tf

- Term Frequency
- The term frequency tft,d of term t in document d is defined as the number of times that t occurs in d.
- (Schütze and Lioma, 2010)

## Slide 14: Term frequency tf

- Raw term frequency is not what we want:
- A document with 10 occurrences of the term is more relevant than a document with 1 occurrence of the term.
- But not 10 times more relevant.
- Relevance does not increase proportionally with term frequency.
- (Schütze and Lioma, 2010)

## Slide 15: tf

- Term Frequency
- (Schütze and Lioma, 2010)

## Slide 16: idf

- Inverse Document Frequency
- dft is the document frequency of t: the number of documents that contain t
- dft is an inverse measure of the informativeness of t
- dft  ≤ N
- (Nayak & Raghavan, 2019)

## Slide 17: idf

- Inverse Document Frequency
- (Nayak & Raghavan, 2019)

## Slide 18: tf-idf

- (Nayak & Raghavan, 2019)

## Slide 19: Increases with the number of occurrences within a document

- Increases with the rarity of the term in the collection
- tf-idf
- (Nayak & Raghavan, 2019)

## Slide 20: tf-idf

- for a document
- (Nayak & Raghavan, 2019)

## Slide 21: Binary → count → weight matrix

- Each document is now represented as a real-valued vector of tf	idf weights ∈ R|V|.
- (Schütze and Lioma, 2010)
- Anthony and  Cleopatra
- Julius Caesar
- The  Tempest
- Hamlet
- Othello
- Macbeth . . .
- ANTHONY
- BRUTUS
- CAESAR
- CALPURNIA
- CLEOPATRA
- MERCY
- WORSER
- . . .
- 5.25
- 1.21
- 8.59
- 0.0
- 2.85
- 1.51
- 1.37
- 3.18
- 6.10
- 2.54
- 1.54
- 0.0
- 0.0
- 0.0
- 0.0
- 0.0
- 0.0
- 0.0
- 0.0
- 1.90
- 0.11
- 0.0
- 1.0
- 1.51
- 0.0
- 0.0
- 0.12
- 4.15
- 0.0
- 0.0
- 0.25
- 0.0
- 0.0
- 5.25
- 0.25
- 0.35
- 0.0
- 0.0
- 0.0
- 0.0
- 0.88
- 1.95

## Slide 22: Documents as vectors

- So we have a |V|-dimensional vector space
- Terms are axes of the space
- Documents are points or vectors in this space
- Very high-dimensional: tens of millions of dimensions when you apply this to a web search engine
- These are very sparse vectors - most entries are zero.
- (Nayak & Raghavan, 2019)

## Slide 23: Queries as vectors

- Key idea 1: Do the same for queries: represent them as vectors in the space
- Key idea 2: Rank documents according to their proximity to the query in this space
- proximity = similarity of vectors
- proximity ≈ inverse of distance
- (Nayak & Raghavan, 2019)

## Slide 24: Formalizing vector space proximity

- First cut: distance between two points
- ( = distance between the end points of the two vectors)
- Euclidean distance?
- Euclidean distance is a bad idea . . .
- . . . because Euclidean distance is large for vectors of different lengths.
- (Nayak & Raghavan, 2019)

## Slide 25: Euclidean Distance in a Plane (2D)

- By Kmhkmh - Own work, CC BY 4.0, https://commons.wikimedia.org/w/index.php?curid=67617313

## Slide 26: Euclidean Distance in a 3D Space

- (Halabisky, 2020)

## Slide 27: Properties of Distance Measure

- D(A,B) = D(B,A)					Symmetry
- D(A,A) = 0							Constancy of Self-Similarity
- D(A,B) = 0 IIf A= B				Positivity (Separation)
- D(A,B) <= D(A,C) + D(B,C)		Triangular Inequality
- (Keogh, 2003)

## Slide 28: Why distance is a bad idea

- The Euclidean distance of  q  ⃗ and d2  ⃗ is large although the distribution of terms in the query q and the distribution of terms in the document d2 are very similar.
- (Schütze and Lioma, 2010)

## Slide 29: Use angle instead of distance

- Thought experiment: take a document d and append it to itself. Call this document d′.
- “Semantically” d and d′ have the same content
- The Euclidean distance between the two documents can be quite large
- The angle between the two documents is 0, corresponding to maximal similarity.
- Key idea: Rank documents according to angle with query.
- (Nayak & Raghavan, 2019)

## Slide 30: From angles to cosines

- The following two notions are equivalent.
- Rank documents according to the angle between query and document in decreasing order
- Rank documents according to cosine(query,document) in increasing order
- Cosine is a monotonically decreasing function of the angle for the interval [0◦, 180◦]
- (Schütze and Lioma, 2010)

## Slide 31: Angles and Cosine

- https://toolwaves.com/tools/unit-circle-simulator

## Slide 32: Vector Representation


## Slide 33: Unit Vector

- A unit vector is any vector with a length of one; normally unit vectors are used simply to indicate direction. A vector of arbitrary length can be divided by its length to create a unit vector.

## Slide 34: Vector Representation


## Slide 35: Cosine Two Vectors

- Cosine two Unit Vectors

## Slide 36: Angle Between Vectors

- https://www.desmos.com/calculator/acidu77shs

## Slide 37: Cosine similarity illustrated

- (Schütze and Lioma, 2010)

## Slide 38: Cosine: Example

- term frequencies (counts)
- How similar are
- these novels? SaS:
- Sense and
- Sensibility PaP:
- Pride and
- Prejudice WH:
- Wuthering
- Heights
- term
- SaS
- PaP
- WH
- AFFECTION
- JEALOUS
- GOSSIP
- WUTHERING
- 115
- 10
- 2
- 0
- 58
- 7
- 0
- 0
- 20
- 11
- 6
- 38
- (Schütze and Lioma, 2010)

## Slide 39: Cosine: Example

- term frequencies (counts)               log frequency weighting
- (To simplify this example, we don't do idf weighting.)
- term
- SaS
- PaP
- WH
- AFFECTION
- JEALOUS
- GOSSIP
- WUTHERING
- 3.06
- 2.0
- 1.30
- 0
- 2.76
- 1.85
- 0
- 0
- 2.30
- 2.04
- 1.78
- 2.58
- term
- SaS
- PaP
- WH
- AFFECTION
- JEALOUS
- GOSSIP
- WUTHERING
- 115
- 10
- 2
- 0
- 58
- 7
- 0
- 0
- 20
- 11
- 6
- 38
- (Schütze and Lioma, 2010)

## Slide 40: Cosine: Example

- log frequency weighting                     log frequency weighting &
- cosine normalization
- \
- term
- SaS
- PaP
- WH
- AFFECTION
- JEALOUS
- GOSSIP
- WUTHERING
- 3.06
- 2.0
- 1.30
- 0
- 2.76
- 1.85
- 0
- 0
- 2.30
- 2.04
- 1.78
- 2.58
- term
- SaS
- PaP
- WH
- AFFECTION
- JEALOUS
- GOSSIP
- WUTHERING
- 0.789
- 0.515
- 0.335
- 0.0
- 0.832
- 0.555
- 0.0
- 0.0
- 0.524
- 0.465
- 0.405
- 0.588
- (Schütze and Lioma, 2010)
- Cosine Normalization of SaS
- ||SaS|| = 3.06² + 2² + 1.3² + 0² = 3.879896906
- Affection = 3.06 / 3.879896906 = 0.789
- Jealous = 2.0 / 3.879896906 =  0.515
- Gossip = 1.30 / 3.879896906 = 0.335
- Wuthering = 0 / 3.879896906 = 0

## Slide 41: Cosine: Example

- log frequency weighting                     log frequency weighting &
- cosine normalization
- term
- SaS
- PaP
- WH
- AFFECTION
- JEALOUS
- GOSSIP
- WUTHERING
- 3.06
- 2.0
- 1.30
- 0
- 2.76
- 1.85
- 0
- 0
- 2.30
- 2.04
- 1.78
- 2.58
- term
- SaS
- PaP
- WH
- AFFECTION
- JEALOUS
- GOSSIP
- WUTHERING
- 0.789
- 0.515
- 0.335
- 0.0
- 0.832
- 0.555
- 0.0
- 0.0
- 0.524
- 0.465
- 0.405
- 0.588
- cos(SaS,PaP) ≈ 0.789 ∗ 0.832 + 0.515 ∗ 0.555 + 0.335 ∗ 0.0 + 0.0 ∗ 0.0 ≈ 0.94.
- cos(SaS,WH) ≈ 0.79
- cos(PaP,WH) ≈ 0.69
- Why do we have cos(SaS,PaP) > cos(SAS,WH)?
- (Schütze and Lioma, 2010)

## Slide 42: André Santanchè

- Laboratory of Information Systems - LIS
- Instituto de Computação - UNICAMP
- NATURAL LANGUAGE PROCESSING
- Vector Space
- part 2
- September 2026

## Slide 43: Semantics


## Slide 44: Syntax and Semantics

- “Colorless green ideas sleep furiously”
- (Noam Chomsky, 1957)

## Slide 45: Syntax and Semantics

- “Colorless green ideas sleep furiously”
- (Noam Chomsky, 1957)
- Syntax ✅

## Slide 46: Syntax and Semantics

- “Colorless green ideas sleep furiously”
- (Noam Chomsky, 1957)
- Syntax ✅
- Semantics❓

## Slide 47: Cell?

- "Cell of Saint Teresa de Ávila in the Convent of Saint Joseph" (Wikipedia, 2022)
- "... is the process by which a cell uses its plasma membrane to engulf a large particle" (Wikipedia, 2022)

## Slide 48: Cell and Context

- "Cell of Saint Teresa de Ávila in the Convent of Saint Joseph" (Wikipedia, 2022)
- "... is the process by which a cell uses its plasma membrane to engulf a large particle" (Wikipedia, 2022)

## Slide 49: Desiderata

- What should a theory of word meaning do for us?
- Let's look at some desiderata
- From lexical semantics, the linguistic study of word meaning
- (Jurafsky, 2026)

## Slide 50: mouse (N)1. any of numerous small rodents...2. a hand-operated device that controls a cursor...

- Lemmas and senses
- sense
- lemma
- A sense or “concept” is the meaning component of a word
- Lemmas can be polysemous (have multiple senses)
- Modified from the online thesaurus WordNet
- (Jurafsky, 2026)

## Slide 51: Conceptualization


## Slide 52: Ontology - Formal, Explicit Specification


## Slide 53: Wordnet


## Slide 54: What do words mean?

- N-gram or text classification methods we've seen so far
- Words are just strings (or indices wi in a vocabulary list)
- That's not very satisfactory!
- Introductory logic classes:
- The meaning of "dog" is DOG;  cat is CAT
- ∀x DOG(x) ⟶ MAMMAL(x)
- Old linguistics joke by Barbara Partee in 1967:
- Q: What's the meaning of life?
- A: LIFE
- That seems hardly better!
- (Jurafsky, 2026)

## Slide 55: Relations between senses: Synonymy

- Synonyms have the same meaning in some or all contexts.
- filbert / hazelnut
- couch / sofa
- big / large
- automobile / car
- vomit / throw up
- water / H20
- (Jurafsky, 2026)

## Slide 56: Relations between senses: Synonymy

- Note that there are probably no examples of perfect synonymy.
- Even if many aspects of meaning are identical
- Still may differ based on politeness, slang, register, genre, etc.
- (Jurafsky, 2026)

## Slide 57: Relation: Synonymy?

- water/H20
- "H20" in a surfing guide?
- big/large
- my big sister != my large sister
- (Jurafsky, 2026)

## Slide 58: The Linguistic Principle of Contrast

- Difference in form → difference in meaning
- (Jurafsky, 2026)

## Slide 59: Abbé Gabriel Girard 1718

- [I do not believe that there is a synonymous word in any language]
- Re: "exact" synonyms
- Thanks to Mark Aronoff!
- (Jurafsky, 2026)

## Slide 60: Relation: Similarity

- Words with similar meanings.  Not synonyms, but sharing some element of meaning
- car, bicycle
- cow, horse
- (Jurafsky, 2026)

## Slide 61: Ask humans how similar 2 words are

- SimLex-999 dataset (Hill et al., 2015)
- (Jurafsky, 2026)
- word1
- word2
- similarity
- vanish
- disappear
- 9.8
- behave
- obey
- 7.3
- belief
- impression
- 5.95
- muscle
- bone
- 3.65
- modest
- flexible
- 0.98
- hole
- agreement
- 0.3

## Slide 62: Relation: Word relatedness

- Also called "word association"
- Words can be related in any way, perhaps via a semantic frame or field
- coffee, tea:    similar
- coffee, cup:   related, not similar
- (Jurafsky, 2026)

## Slide 63: Semantic field

- Words that cover a particular semantic domain bear structured relations with each other.
- hospitals
- surgeon, scalpel, nurse, anaesthetic, hospital
- restaurants
- waiter, menu, plate, food, menu, chef
- houses
- door, roof, kitchen, family, bed
- (Jurafsky, 2026)

## Slide 64: Wordnet


## Slide 65: GeneOntology


## Slide 66: Relation: Antonymy

- Senses that are opposites with respect to only one feature of meaning
- Otherwise, they are very similar!
- dark/light   short/long	fast/slow	rise/fall
- hot/cold	    up/down	      in/out
- More formally: antonyms can
- define a binary opposition or be at opposite ends of a scale
- long/short, fast/slow
- Be reversives:
- rise/fall, up/down
- (Jurafsky, 2026)

## Slide 67: Connotation (sentiment)

- Words have affective meanings
- Positive connotations (happy)
- Negative connotations (sad)
- Connotations can be subtle:
- Positive connotation: copy, replica, reproduction
- Negative connotation: fake, knockoff, forgery
- Evaluation (sentiment!)
- Positive evaluation (great, love)
- Negative evaluation (terrible, hate)
- (Jurafsky, 2026)

## Slide 68: Apart from the studies to be reported here, there have been few, if any, systematic attempts to subject meaning to quantitative measurement. There are probably several reasons for this, even in a period of intense objectivity in psychology: For one thing, the term “meaning” seems to connote, for most psychologists at least, something inherently nonmaterial [...]

- (Osgood et al., 1957)

## Slide 69: Connotation

- Words seem to vary along 3 affective dimensions:
- valence: the pleasantness of the stimulus
- arousal: the intensity of emotion provoked by the stimulus
- dominance: the degree of control exerted by the stimulus
- (Osgood et al., 1957)
- Word
- Score
- Word
- Score
- Valence
- love
- 1.000
- toxic
- 0.008
- happy
- 1.000
- nightmare
- 0.005
- Arousal
- elated
- 0.960
- mellow
- 0.069
- frenzy
- 0.965
- napping
- 0.046
- Dominance
- powerful
- 0.991
- weak
- 0.045
- leadership
- 0.983
- empty
- 0.081
- Values from NRC VAD Lexicon  (Mohammad, 2018)
- (Jurafsky, 2026)

## Slide 70: So far

- Concepts or word senses
- Have a complex many-to-many association with words (homonymy, multiple senses)
- Have relations with each other
- Synonymy
- Antonymy
- Similarity
- Relatedness
- Connotation
- (Jurafsky, 2026)

## Slide 71: Vector Semantics


## Slide 72: Vector Semantics

- Formal Semantics
- ...
- ...
- 0.7
- 0.5
- ...
- 0.2
- ...
- 0.1
- ...
- 1.0
- ...
- ...
- ...
- 0.1
- 1.0
- 0.1
- King
- Queen
- Peasant
- Peasant
- Royalty
- Woman
- Person
- Man

## Slide 73: Embeddings

- Knowledge Graph
- ...
- ...
- 0.7
- 0.5
- ...
- 0.2
- ...
- 0.1
- ...
- 1.0
- ...
- ...
- ...
- 0.1
- 1.0
- 0.1
- King
- Queen
- Peasant
- Peasant
- Royalty
- Woman
- Person
- Man

## Slide 74: Human Engineered

- Knowledge Graph
- King
- Queen
- Peasant
- Peasant
- Royalty
- Woman
- Person
- Man

## Slide 75: Formal Semantics

- King
- Queen
- Peasant
- Peasant
- Royalty
- Woman
- Person
- Man

## Slide 76: Representing Concepts

- King
- Queen
- Woman
- Man

## Slide 77: King

- Queen
- Woman
- Man
- Royalty
- Person
- Ontology

## Slide 78: Ontology

- King
- Queen
- Peasant
- Peasant
- Royalty
- Woman
- Person
- Man

## Slide 79: King

- Queen
- Woman
- Man
- Royalty
- Person
- Ontology
- female
- male
- male
- female

## Slide 80: King

- Queen
- Woman
- Man
- Royalty
- Person
- Ontology
- female
- male
- male
- female
- male
- female
- sex

## Slide 81: Vector Semantics

- name
- height
- weight
- Doriana
- 1.87
- 60
- Quincas
- 1.81
- 110
- Asdrúbal
- 1.74
- 74
- Lucinda
- 1.49
- 46
- Dulcinéia
- 1.65
- 64

## Slide 82: Vector Representationa kind of machine “semantics “


## Slide 83: Vectors

- King
- Queen
- Maid
- Servant
- 1
- 0
- 1
- 0
- female
- 1
- 1
- 0
- 0
- royalty

## Slide 84: Vectors

- King
- Queen
- Woman
- Man
- 1
- 0
- 1
- 0
- female
- 1
- 1
- 0
- 0
- royalty
- Male
- Female
- Royalty
- Peasant
- 1
- 0
- 1
- 0
- female
- royalty

## Slide 85: King – Man + Woman = Queen

- “[…] the male/female relationship is automatically learned, and with the induced vector representations, “King - Man + Woman” results in a vector very close to “Queen.”
- “We find that these representations are surprisingly good at capturing syntactic and semantic regularities in language, and that each relationship is characterized by a relation-specific vector offset. This allows vector-oriented reasoning based on the offsets between words.”
- (Mikolov et al., 2013)

## Slide 86: Operations with Vectors

- Male + Royalty = ?

## Slide 87: Operations with Vectors

- Male + Royalty = King
- Male
- Royalty
- 0
- 1
- King
- 0
- 1

## Slide 88: Operations with Vectors

- Male + Royalty = ?
- King – Male + Female = ?

## Slide 89: Operations with Vectors

- King – Male + Female = Queen
- Queen
- 1
- 1
- King
- 0
- 1
- Male
- 0
- Royalty
- 1
- Royalty
- 1
- Female
- 1

## Slide 90: Vector in the Space


## Slide 91: Height and Weight Chart

- name
- height
- weight
- Doriana
- 1.87
- 60
- Quincas
- 1.81
- 110
- Asdrúbal
- 1.74
- 74
- Lucinda
- 1.49
- 46
- Dulcinéia
- 1.65
- 64

## Slide 92: Comparing Zombies

- height
- weight
- 60
- 1,81
- name
- height
- weight
- Doriana
- 1.87
- 60
- Quincas
- 1.81
- 110
- Asdrúbal
- 1.74
- 74
- Lucinda
- 1.49
- 46
- Dulcinéia
- 1.65
- 64

## Slide 93: 110

- 1,87
- 60
- 1,81
- Comparing Zombies
- height
- weight
- name
- height
- weight
- Doriana
- 1.87
- 60
- Quincas
- 1.81
- 110
- Asdrúbal
- 1.74
- 74
- Lucinda
- 1.49
- 46
- Dulcinéia
- 1.65
- 64

## Slide 94: 74

- 1,74
- 110
- 1,87
- 60
- 1,81
- Comparing Zombies
- height
- weight
- name
- height
- weight
- Doriana
- 1.87
- 60
- Quincas
- 1.81
- 110
- Asdrúbal
- 1.74
- 74
- Lucinda
- 1.49
- 46
- Dulcinéia
- 1.65
- 64

## Slide 95: 74

- 1,74
- 46
- 1,49
- 110
- 1,87
- 60
- 1,81
- Comparing Zombies
- height
- weight
- name
- height
- weight
- Doriana
- 1.87
- 60
- Quincas
- 1.81
- 110
- Asdrúbal
- 1.74
- 74
- Lucinda
- 1.49
- 46
- Dulcinéia
- 1.65
- 64

## Slide 96: 74

- 1,74
- 46
- 1,49
- 110
- 1,87
- 64
- 1,65
- 60
- 1,81
- Comparing Zombies
- height
- weight
- name
- height
- weight
- Doriana
- 1.87
- 60
- Quincas
- 1.81
- 110
- Asdrúbal
- 1.74
- 74
- Lucinda
- 1.49
- 46
- Dulcinéia
- 1.65
- 64

## Slide 97: Comparing Zombies

- 46
- 1,49
- height
- weight
- 1,81
- 64
- 1,65
- 60

## Slide 98: height

- weight
- 74
- 1.74
- 46
- 1.49
- 110
- 1.87
- 64
- 1.65
- 60
- 1.81
- Classification based on Height and Weight
- male
- female

## Slide 99: Cancer Cells in the Space


## Slide 100: Analyzing Cancer Cells


## Slide 101: Breast Cancer Wisconsin

- http://www.cs.wisc.edu/~olvi/uwmp/mpml.html
- https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- Original Data
- Prepared Data

## Slide 102: DataSci4HealthDataset and Workflows

- DataSci4Health
- https://github.com/datasci4health/datasci4health.github.io
- Dados
- https://github.com/datasci4health/datasci4health.github.io/tree/master/data/breast-cancer/wisconsin
- Workflows
- https://github.com/datasci4health/datasci4health.github.io/tree/master/workflows/breast-cancer

## Slide 103: Cancer Cell Metrics

- Smoothness
- Concavity
- Symmetry
- Fractal Dimension
- Cancer Cell Nucleus Boundaries
- (Street et al., 1993)
- Radius
- Perimeter
- Area
- Compactness
- Concave Points
- Texture

## Slide 104: name

- radius
- fractal dimension
- diagnosis
- 862722
- 6.981
- 0.07818
- B
- 9111157302
- 21.100
- 0.05661
- M
- 889719
- 17.190
- 0.05580
- M
- 8910251
- 10.600
- 0.06491
- B
- 8510653
- 13.080
- 0.06811
- B
- Cancer Cells

## Slide 105: radius

- fractal dimension
- 6.981
- Cancer Cells in Space
- 10.600
- 13.080
- 17.190
- 21.100
- 0.05580
- 0.05661
- 0.06491
- 0.06811
- 0.07818
- name
- radius
- fractal dimension
- diagnosis
- 862722
- 6.981
- 0.07818
- B
- 9111157302
- 21.100
- 0.05661
- M
- 889719
- 17.190
- 0.05580
- M
- 8910251
- 10.600
- 0.06491
- B
- 8510653
- 13.080
- 0.06811
- B

## Slide 106: Cancer Cells in Space (Orange)


## Slide 107: Cancer Cells in Three Dimensional Space

- (Wolberg et al., 1995)

## Slide 108: Dinosaurs in Space

- (Benton et al., 2014)

## Slide 109: radius

- fractal dimension
- 6.981
- Distance Between Cancer Cells
- 10.600
- 13.080
- 17.190
- 21.100
- 0.05580
- 0.05661
- 0.06491
- 0.06811
- 0.07818

## Slide 110: Comparison with Descriptors

- Is a queen more similar to a woman or a man?

## Slide 111: Profiles in the Space

- female
- royalty
- King
- Queen
- Maid
- Servant
- 1
- 0
- 1
- 0
- female
- 1
- 1
- 0
- 0
- royalty
- 0
- 1
- 0
- 1

## Slide 112: female

- royalty
- 0
- 1
- 0
- 1
- Distance

## Slide 113: Words in Space

- ...
- ...
- 0.7
- 0.5
- ...
- 0.2
- ...
- 0.1
- ...
- 1.0
- ...
- ...
- ...
- 0.1
- 1.0
- 0.1

## Slide 114: Similar Contexts


## Slide 115: Distributional Hypothesis

- The queen breastfed her son.
- The maid breastfed her son.
- “Words that occur in similar contexts tend to have similar
- meanings.”(Jurafsky & Martin, 2025).

## Slide 116: Computational models of word meaning

- Can we build a theory of how to represent word meaning, that accounts for at least some of the desiderata?
- We'll introduce vector semantics
- The standard model in language processing!
- Handles many of our goals!

## Slide 117: Ludwig Wittgenstein

- PI #43:
- "The meaning of a word is its use in the language"
- (Jurafsky, 2026)

## Slide 118: Let's define words by their usages

- One way to define "usage":
- words are defined by their environments (the words around them)
- Zellig Harris (1954):
- If A and B have almost identical environments we say that they are synonyms.
- (Jurafsky, 2026)

## Slide 119: What does recent English borrowing ongchoi mean?

- Suppose you see these sentences:
- Ong choi is delicious sautéed with garlic.
- Ong choi is superb over rice
- Ong choi leaves with salty sauces
- And you've also seen these:
- …spinach sautéed with garlic over rice
- Chard stems and leaves are delicious
- Collard greens and other salty leafy greens
- Conclusion:
- Ongchoi is a leafy green like spinach, chard, or collard greens
- We could conclude this based on words like "leaves" and "delicious" and "sauteed"
- (Jurafsky, 2026)

## Slide 120: Ongchoi: Ipomoea aquatica "Water Spinach"

- Yamaguchi, Wikimedia Commons, public domain
- 空心菜
- kangkong
- rau muống
- …
- (Jurafsky, 2026)

## Slide 121: linguistic distribution

- point in multidimensional space
- Word Vector Semantics

## Slide 122: Task 1 - Fruits in the Space

- Given the following fruits, choose three flavor components to be used to differentiate them.
- Dadas as seguintes frutas, escolha três componentes de sabor para ser usados para diferenciá-las.

## Slide 123: Task 2 - Flavor Factor Space

- Answer the form:
- https://forms.gle/wzicEu8648eSvXMH9

## Slide 124: Flavor Factor Space


## Slide 125: Idea 1: Defining meaning by linguistic distribution

- Let's define the meaning of a word by its distribution in language use, meaning its neighboring words or grammatical environments.

## Slide 126: Task 3 - Words in the Space

- Given the following words, choose three components to be used to differentiate them.
- Com base nas palavras a seguir, escolha três componentes para diferenciá-las.
- love
- happy
- leadership
- toxic
- weak
- empty

## Slide 127: Idea 2: Meaning as a point in space

- Factor analysis (Osgood et al., 1957; Russell, 1980, 2003)
- Core Dimensions of word Meaning:
- valence (V): positive/pleasure – negative/displeasure
- arousal (A): active/stimulated – sluggish/bored
- dominance (D): powerful/strong – powerless/weak
- banquet >valence funeral
- nervous >arousal lazy
- queen >dominance delicate
- valence
- arousal
- dominance
- (Mohammad, 2018)
- (Jurafsky, 2026)

## Slide 128: VAD Space

- https://saifmohammad.com/WebPages/nrc-vad.html

## Slide 129: Idea 2: Meaning as a point in space (Osgood et al. 1957)

- 3 affective dimensions for a word
- valence: pleasantness
- arousal: intensity of emotion
- dominance: the degree of control exerted
- Word
- Score
- Word
- Score
- Valence
- love
- 1.000
- toxic
- 0.008
- happy
- 1.000
- nightmare
- 0.005
- Arousal
- elated
- 0.960
- mellow
- 0.069
- frenzy
- 0.965
- napping
- 0.046
- Dominance
- powerful
- 0.991
- weak
- 0.045
- leadership
- 0.983
- empty
- 0.081
- NRC VAD Lexicon
- (Mohammad 2018)
- Hence the connotation of a word is a vector in 3-space
- (Jurafsky, 2026)

## Slide 130: Idea 1: Defining meaning by linguistic distributionIdea 2: Meaning as a point in multidimensional space

- (Jurafsky, 2026)

## Slide 131: Defining meaning as a point in space based on distribution

- Each word = a vector   (not just "good" or "w45")
- Similar words are "nearby in semantic space"
- We build this space automatically by seeing which words are nearby in text

## Slide 132: We define meaning of a word as a vector

- Called an "embedding" because it's embedded into a space (see textbook)
- The standard way to represent meaning in NLP
- Every modern NLP algorithm uses embeddings as the representation of word meaning
- Fine-grained model of meaning for similarity

## Slide 133: Intuition: why vectors?

- Consider sentiment analysis:
- With words,  a feature is a word identity
- Feature 5: 'The previous word was "terrible"'
- requires exact same word to be in training and test
- With embeddings:
- Feature is a word vector
- 'The previous word was vector [35,22,17…]
- Now in the test set we might see a similar vector [34,21,14]
- We can generalize to similar but unseen words!!!

## Slide 134: We'll discuss 2 kinds of embeddings

- Simple count embeddings
- Sparse vectors
- Words are represented by the counts of nearby words
- Later for information retrieval we'll augment this model to create the tf-idf model of weighting those counts.
- Word2vec
- Dense vectors
- Representation is created by training a classifier to predict whether a word is likely to appear nearby
- Later we'll discuss extensions called  contextual embeddings

## Slide 135: From now on:Computing with meaning representationsinstead of string representations


## Slide 136: Words in Space – Linguistic Regularities

- (Mikolov et al., 2013)

## Slide 137: André Santanchè

- https://www.ic.unicamp.br/~santanche/

## Slide 138: References

- Jurafsky, D. and Martin, J. H. (2025). Speech and Language Processing: An Introduction to Natural Language Processing, Computational Linguistics, and Speech Recognition with Language Models. 3rd edition. https://web.stanford.edu/~jurafsky/slp3/
- Manning, C. D., Raghavan, P., & Schütze, H. (2009). Introduction to Information Retrieval. Cambridge University Press. https://nlp.stanford.edu/IR-book/
- Mohammad, S. M. (2018). Obtaining Reliable Human Ratings of Valence, Arousal, and Dominance for 20,000 English Words. ACL 2018 - 56th Annual Meeting of the Association for Computational Linguistics, Proceedings of the Conference (Long Papers), 1, 174–184. https://doi.org/10.18653/V1/P18-1017
- Osgood, C. E., Suci, G. J., & Tannenbaum, P. H. (1957). The Measurement of Meaning. University of Illinois Press.

## Slide 139: Acknowledgement

- By KN Dela Cruz - Own work, CC BY-SA 4.0, https://commons.wikimedia.org/w/index.php?curid=117199094

## Slide 140: Acknowledgments

- https://pixabay.com/illustrations/platypus-character-cartoon-cute-8354976/
- https://pixabay.com/illustrations/pterodactyl-dinosaur-creature-8240037/
- https://pixabay.com/illustrations/eagle-bird-hawk-wild-animal-prey-1643086/
- https://pixabay.com/illustrations/duck-icon-duck-icon-mallard-bird-5569004/
- https://pixabay.com/vectors/beaver-animal-rodent-mammal-48437/

## Slide 141: Licença

- Estes slides são concedidos sob uma Licença Creative Commons. Sob as seguintes condições: Atribuição, Uso Não-Comercial e Compartilhamento pela mesma Licença.
- Mais detalhes sobre a referida licença Creative Commons veja no link:http://creativecommons.org/licenses/by-nc-sa/3.0/
