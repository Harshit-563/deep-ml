import math


def euclidean_distance(point_a: tuple[float, ...], point_b: tuple[float, ...]) -> float:
    """Computes the Euclidean distance between two equal-length points."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(point_a, point_b)))


def k_means_clustering(
    points: list[tuple[float, ...]],
    k: int,
    initial_centroids: list[tuple[float, ...]],
    max_iterations: int,
) -> list[tuple[float, ...]]:
    if k <= 0 or not initial_centroids:
        return []

    centroids: list[tuple[float, ...]] = [tuple(c) for c in initial_centroids[:k]]
    num_clusters = len(centroids)
    num_dims = len(centroids[0])

    for _ in range(max_iterations):
        clusters: list[list[tuple[float, ...]]] = [[] for _ in range(num_clusters)]

        # Assignment step: assign each point to the nearest centroid
        for point in points:
            nearest_idx = min(
                range(num_clusters),
                key=lambda idx: euclidean_distance(point, centroids[idx]),
            )
            clusters[nearest_idx].append(point)

        # Update step: compute cluster mean, or keep prior centroid if empty
        new_centroids: list[tuple[float, ...]] = []
        for idx, cluster_points in enumerate(clusters):
            if not cluster_points:
                new_centroids.append(centroids[idx])
            else:
                count = len(cluster_points)
                mean_coord = tuple(
                    sum(pt[dim] for pt in cluster_points) / count
                    for dim in range(num_dims)
                )
                new_centroids.append(mean_coord)

        centroids = new_centroids

    final_centroids: list[tuple[float, ...]] = [
        tuple(round(coord, 4) for coord in centroid)
        for centroid in centroids
    ]
    return final_centroids