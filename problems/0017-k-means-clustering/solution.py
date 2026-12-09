import torch

def k_means_clustering(points, k, initial_centroids, max_iterations):
    X = torch.tensor(points, dtype=torch.float32)                  
    C = torch.tensor(initial_centroids, dtype=torch.float32)       
    for _ in range(max_iterations):
        d2 = ((X.unsqueeze(1) - C.unsqueeze(0)) ** 2).sum(dim=2)
        labels = torch.argmin(d2, dim=1)
        new_C = torch.stack([X[labels == j].mean(dim=0) if torch.any(labels == j) else C[j] for j in range(k)])
        if torch.allclose(new_C, C):
            break
        C = new_C
    return [tuple(float(v) for v in torch.round(c * 10000) / 10000)for c in C]
