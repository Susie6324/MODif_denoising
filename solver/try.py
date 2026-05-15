d = '../storage/data/2p/train_100.txt'
data = open(d).read().splitlines()
import numpy as np
import scipy.sparse
import scipy.spatial
import torch


def gen_point(n, a=0, b=1):
    points = np.random.uniform(a, b, n * 2).round(3)
    return points


def points2ew(points):
    points = points.reshape(-1, 2)
    points = torch.Tensor(points)
    t_p = torch.sum((points.unsqueeze(1) - points.unsqueeze(0)) ** 2, dim=-1) ** 0.5
    np_p = t_p.float().cpu().detach().numpy()
    return np_p


def batched_two_opt_torch(points, tour, max_iterations=1000, device="cpu"):
    iterator = 0
    tour = tour.copy()
    with torch.inference_mode():
        cuda_points = torch.from_numpy(points).to(device)
        num_points = cuda_points.shape[0]
        weights = points2ew(points)
        cuda_weights = torch.from_numpy(weights).to(device).unsqueeze(0)
        cuda_tour = torch.from_numpy(tour).to(device)
        batch_size = cuda_tour.shape[0]
        min_change = -1.0
        while min_change < 0.0:
            points_i = cuda_points[cuda_tour[:, :-1].reshape(-1).long()].reshape((batch_size, -1, 1, 2))
            # [b, n, 1, 2]
            points_j = cuda_points[cuda_tour[:, :-1].reshape(-1).long()].reshape((batch_size, 1, -1, 2))
            # [b, 1, n, 2]
            points_i_plus_1 = cuda_points[cuda_tour[:, 1:].reshape(-1).long()].reshape((batch_size, -1, 1, 2))
            points_j_plus_1 = cuda_points[cuda_tour[:, 1:].reshape(-1).long()].reshape((batch_size, 1, -1, 2))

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
            # print(A_ij)
            # print(A_i_plus_1_j_plus_1)
            # print(A_i_i_plus_1)
            # print(A_j_j_plus_1)

            A_ij = torch.sqrt(torch.sum((points_i - points_j) ** 2, axis=-1))
            A_i_plus_1_j_plus_1 = torch.sqrt(torch.sum((points_i_plus_1 - points_j_plus_1) ** 2, axis=-1))
            A_i_i_plus_1 = torch.sqrt(torch.sum((points_i - points_i_plus_1) ** 2, axis=-1))
            # [batch, n, 1]
            A_j_j_plus_1 = torch.sqrt(torch.sum((points_j - points_j_plus_1) ** 2, axis=-1))
            # [batch, 1, n]

            # print(A_ij)
            # print(A_i_plus_1_j_plus_1)
            # print(A_i_i_plus_1)
            # print(A_j_j_plus_1)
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


n = 5
tour = np.array([[0, 1, 2, 3, 4, 0]])
p = gen_point(n)
w = points2ew(p)
print(w)
p = p.reshape(-1, 2)
print(p)
print(batched_two_opt_torch(p, tour))
print(batched_two_opt_torch_w(w, tour))
