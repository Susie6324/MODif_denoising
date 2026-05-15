import os
import warnings
from multiprocessing import Pool

import numpy as np
import scipy.sparse
import scipy.spatial
import torch
import seaborn as sns
import matplotlib.pyplot as plt
from utils.cython_merge.cython_merge import merge_cython


def batched_two_opt_torch(points, tour, max_iterations=1000, device="cpu"):
    iterator = 0
    tour = tour.copy()
    with torch.inference_mode():
        cuda_points = torch.from_numpy(points).to(device)
        cuda_tour = torch.from_numpy(tour).to(device)
        batch_size = cuda_tour.shape[0]
        min_change = -1.0
        while min_change < 0.0:
            points_i = cuda_points[cuda_tour[:, :-1].reshape(-1)].reshape((batch_size, -1, 1, 2))
            points_j = cuda_points[cuda_tour[:, :-1].reshape(-1)].reshape((batch_size, 1, -1, 2))
            points_i_plus_1 = cuda_points[cuda_tour[:, 1:].reshape(-1)].reshape((batch_size, -1, 1, 2))
            points_j_plus_1 = cuda_points[cuda_tour[:, 1:].reshape(-1)].reshape((batch_size, 1, -1, 2))

            A_ij = torch.sqrt(torch.sum((points_i - points_j) ** 2, axis=-1))
            A_i_plus_1_j_plus_1 = torch.sqrt(torch.sum((points_i_plus_1 - points_j_plus_1) ** 2, axis=-1))
            A_i_i_plus_1 = torch.sqrt(torch.sum((points_i - points_i_plus_1) ** 2, axis=-1))
            A_j_j_plus_1 = torch.sqrt(torch.sum((points_j - points_j_plus_1) ** 2, axis=-1))

            change = A_ij + A_i_plus_1_j_plus_1 - A_i_i_plus_1 - A_j_j_plus_1
            valid_change = torch.triu(change, diagonal=2)

            min_change = torch.min(valid_change)
            flatten_argmin_index = torch.argmin(valid_change.reshape(batch_size, -1), dim=-1)
            min_i = torch.div(flatten_argmin_index, len(points), rounding_mode='floor')
            min_j = torch.remainder(flatten_argmin_index, len(points))

            if min_change < -1e-6:
                for i in range(batch_size):
                    cuda_tour[i, min_i[i] + 1:min_j[i] + 1] = torch.flip(cuda_tour[i, min_i[i] + 1:min_j[i] + 1],
                                                                         dims=(0,))
                iterator += 1
            else:
                break

            if iterator >= max_iterations:
                break
        tour = cuda_tour.cpu().numpy()
    return tour, iterator


def batched_two_opt_torch_w(weights, tour, max_iterations=1000, device="cpu"):
    iterator = 0
    tour = tour.copy()
    with torch.inference_mode():
        cuda_weights = torch.from_numpy(weights).to(device).unsqueeze(0)
        num_points = cuda_weights.shape[1]
        cuda_tour = torch.from_numpy(tour).to(device)
        batch_size = cuda_tour.shape[0]
        min_change = -1.0
        while min_change < 0.0:
            index_i = cuda_tour[:, :-1].reshape(-1).long().reshape(batch_size, -1, 1)
            index_j = cuda_tour[:, :-1].reshape(-1).long().reshape(batch_size, 1, -1)
            index_i_plus_1 = cuda_tour[:, 1:].reshape(-1).long().reshape(batch_size, -1, 1)
            index_j_plus_1 = cuda_tour[:, 1:].reshape(-1).long().reshape(batch_size, 1, -1)

            A_ij = cuda_weights.gather(1, index_i.expand(-1, -1, num_points)).gather(2, index_j.expand(-1, num_points, -1))
            A_i_plus_1_j_plus_1 = \
                cuda_weights.gather(1, index_i_plus_1.expand(-1, -1, num_points)).\
                    gather(2, index_j_plus_1.expand(-1, num_points, -1))
            A_i_i_plus_1 = cuda_weights.gather(1, index_i.expand(-1, -1, num_points)).gather(2, index_i_plus_1.expand(-1, -1, -1))
            A_j_j_plus_1 = cuda_weights.gather(2, index_j.expand(-1, num_points, -1))
            A_j_j_plus_1 = A_j_j_plus_1.gather(1, index_j_plus_1.expand(-1, -1, -1))

            change = A_ij + A_i_plus_1_j_plus_1 - A_i_i_plus_1 - A_j_j_plus_1
            valid_change = torch.triu(change, diagonal=2)

            min_change = torch.min(valid_change)
            flatten_argmin_index = torch.argmin(valid_change.reshape(batch_size, -1), dim=-1)
            min_i = torch.div(flatten_argmin_index, len(weights), rounding_mode='floor')
            min_j = torch.remainder(flatten_argmin_index, len(weights))

            if min_change < -1e-6:
                for i in range(batch_size):
                    cuda_tour[i, min_i[i] + 1:min_j[i] + 1] = torch.flip(cuda_tour[i, min_i[i] + 1:min_j[i] + 1],
                                                                         dims=(0,))
                iterator += 1
            else:
                break

            if iterator >= max_iterations:
                break
        tour = cuda_tour.cpu().numpy()
    return tour, iterator


def numpy_merge(new_weights, adj_mat):
    """
    用于求解TSP问题的merge，效果是将邻近的点合并形成环路？
    """
    dists = new_weights
    components = np.zeros((adj_mat.shape[0], 2)).astype(int)
    components[:] = np.arange(adj_mat.shape[0])[..., None]
    real_adj_mat = np.zeros_like(adj_mat)
    merge_iterations = 0
    # 按照负距离比例大小，升序排序所有的边
    for edge in (-adj_mat / dists).flatten().argsort():
        # 获得的是边的编号，还原成邻接的两个节点编号 a b
        merge_iterations += 1
        a, b = edge // adj_mat.shape[0], edge % adj_mat.shape[0]

        if not (a in components and b in components):
            continue
        # 找到端点所属的聚类
        ca = np.nonzero((components == a).sum(1))[0][0]
        cb = np.nonzero((components == b).sum(1))[0][0]
        if ca == cb:
            continue
        # 根据lambda表达式进行一个排序，components[ca]中等于a的元素会被放在最前面，剩下的会升序排序
        cca = sorted(components[ca], key=lambda x: x == a)
        ccb = sorted(components[cb], key=lambda x: x == b)
        newc = np.array([[cca[0], ccb[0]]])
        m, M = min(ca, cb), max(ca, cb)
        real_adj_mat[a, b] = 1
        # 合并？
        components = np.concatenate([components[:m], components[m + 1:M], components[M + 1:], newc], 0)
        # 最后的结果是两个聚类的标签
        if len(components) == 1:
            break
    real_adj_mat[components[0, 1], components[0, 0]] = 1
    real_adj_mat += real_adj_mat.T
    return real_adj_mat, merge_iterations


def cython_merge(weights, adj_mat):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        real_adj_mat, merge_iterations = merge_cython(weights.astype("double"), adj_mat.astype("double"))
        real_adj_mat = np.asarray(real_adj_mat)
    return real_adj_mat, merge_iterations


def merge_tours(adj_mat, np_weights, edge_index_np, sparse_graph=False, parallel_sampling=1):
    """
    To extract a tour from the inferred adjacency matrix A, we used the following greedy edge insertion
    procedure.
    • Initialize extracted tour with an empty graph with N vertices.
    • Sort all the possible edges (i, j) in decreasing order of Aij/kvi − vjk (i.e., the inverse edge weight,
    multiplied by inferred likelihood). Call the resulting edge list (i1, j1),(i2, j2), . . . .
    • For each edge (i, j) in the list:
      – If inserting (i, j) into the graph results in a complete tour, insert (i, j) and terminate.
      – If inserting (i, j) results in a graph with cycles (of length < N), continue.
      – Otherwise, insert (i, j) into the tour.
    • Return the extracted tour.
    """
    splitted_adj_mat = np.split(adj_mat, parallel_sampling, axis=0)
    if not sparse_graph:
        splitted_adj_mat = [
            adj_mat[0] + adj_mat[0].T for adj_mat in splitted_adj_mat
        ]
    else:
        splitted_adj_mat = [
            scipy.sparse.coo_matrix(
                (adj_mat, (edge_index_np[0], edge_index_np[1])),
            ).toarray() + scipy.sparse.coo_matrix(
                (adj_mat, (edge_index_np[1], edge_index_np[0])),
            ).toarray() for adj_mat in splitted_adj_mat
        ]

    splitted_weights = [
        np_weights for _ in range(parallel_sampling)
    ]

    if np_weights.shape[0] > 1000 and parallel_sampling > 1:
        with Pool(parallel_sampling) as p:
            results = p.starmap(
                cython_merge,
                zip(splitted_weights, splitted_adj_mat),
            )
    else:
        results = [
            cython_merge(_np_weights, _adj_mat) for _np_weights, _adj_mat in zip(splitted_weights, splitted_adj_mat)
        ]

    splitted_real_adj_mat, splitted_merge_iterations = zip(*results)
    # merge合并

    tours = []
    for i in range(parallel_sampling):
        tour = [0]
        while len(tour) < splitted_adj_mat[i].shape[0] + 1:
            n = np.nonzero(splitted_real_adj_mat[i][tour[-1]])[0]
            # 找到当前节点延伸出去的边
            if len(tour) > 1:
                n = n[n != tour[-2]]
            tour.append(n.max())
            # 最大的边加进解得路径中
        tours.append(tour)

    merge_iterations = np.mean(splitted_merge_iterations)
    return tours, merge_iterations


class TSPEvaluator(object):
    def __init__(self, p1, p2, p3):
        self.cost1 = scipy.spatial.distance_matrix(p1, p1)
        self.cost2 = scipy.spatial.distance_matrix(p2, p2)
        self.cost3 = scipy.spatial.distance_matrix(p3, p3)

    def evaluate(self, route):
        w1_cost = 0
        w2_cost = 0
        w3_cost = 0
        for i in range(len(route) - 1):
            w1_cost += self.cost1[route[i], route[i + 1]]
            w2_cost += self.cost2[route[i], route[i + 1]]
            w3_cost += self.cost1[route[i], route[i + 1]]
        return w1_cost, w2_cost, w3_cost, w1_cost + w2_cost + w3_cost
