import numpy as np
def k_means_clustering(points: list[tuple[float, ...]], k: int, initial_centroids: list[tuple[float, ...]], max_iterations: int) -> list[tuple[float, ...]]:
    X = np.array(points, dtype=float)
    C = np.array(initial_centroids, dtype=float)
    for _ in range(max_iterations):
        d2 = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        labels = d2.argmin(axis=1)
        new_C = np.array([X[labels==j].mean(axis=0) if np.any(labels==j) else C[j] for j in range(k)])
        if np.allclose(new_C, C):
            break
        C = new_C
    return [tuple(float(v) for v in np.round(c, 4)) for c in C]
