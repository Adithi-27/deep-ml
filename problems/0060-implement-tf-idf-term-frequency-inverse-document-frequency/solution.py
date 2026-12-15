import numpy as np

def compute_tf_idf(corpus, query):
    """
    Compute TF-IDF scores for a query against a corpus of documents.
    
    :param corpus: List of documents, where each document is a list of words
    :param query: List of words in the query
    :return: List of lists containing TF-IDF scores for the query words in each document
    """
    N = len(corpus)
    if N == 0:
        return []

    doc_length = np.array([len(doc) for doc in corpus])
    tf = np.zeros((N, len(query)))
    for i, doc in enumerate (corpus):
        for j, word in enumerate (query):
            if doc_length[i] > 0:
                tf[i,j] = doc.count(word)/doc_length[i]

    df = np.array([
        sum(word in doc for doc in corpus)
        for word in query
    ])

    idf = np.log((N+1)/(df+1))+1
    tfidf = tf * idf
    return np.round(tfidf, 5).tolist()
