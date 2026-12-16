import torch
from typing import List

def compute_tf_idf(corpus: List[List[str]], query: List[str]) -> torch.Tensor:
    N = len(corpus)
    Q = len(query)
    if N == 0:
        return torch.zeros((0, Q), dtype=torch.float32)
    doc_lengths = torch.tensor(
        [len(doc) for doc in corpus],
        dtype=torch.float32
    )
    counts = torch.tensor(
        [
            [doc.count(word) for word in query]
            for doc in corpus
        ],
        dtype=torch.float32
    )
    tf = torch.where(
        doc_lengths[:, None] > 0,
        counts / doc_lengths[:, None].clamp(min=1),
        torch.zeros_like(counts)
    )
    df = (counts > 0).sum(dim=0)
    idf = torch.log((N + 1) / (df + 1)) + 1
    tfidf = tf * idf
    tfidf = torch.round(tfidf * 100000) / 100000
    return tfidf
