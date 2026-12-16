import numpy as np
def unigram_probability(corpus: str, word: str) -> float:
    tokens = corpus.split()
    tokens = np.array(tokens)
    if len(tokens) == 0:
        return 0.0
    count = np.sum(tokens==word)
    probability = count/len(tokens)
    return round(probability, 4).tolist()
