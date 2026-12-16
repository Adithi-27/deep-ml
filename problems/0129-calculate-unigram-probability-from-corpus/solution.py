import torch

def unigram_probability(corpus: str, word: str) -> torch.Tensor:
    """Calculate the unigram probability of a word in a corpus.
    
    Args:
        corpus: A string containing the text corpus with tokens separated by spaces
        word: The word to calculate probability for
        
    Returns:
        A torch.Tensor containing the probability rounded to 4 decimal places
    """
    tokens = corpus.split()
    if len(tokens) == 0:
        return 0.0
    matches = torch.tensor([token==word for token in tokens], dtype = torch.float32)
    count = torch.sum(matches)
    probability = count/ len(tokens)
    return torch.round(probability*10000)/10000