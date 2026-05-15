"""TSP (Traveling Salesman Problem) Graph Dataset"""

import numpy as np
import torch

from sklearn.neighbors import KDTree
from torch_geometric.data import Data as GraphData


class MOTSPGraphDataset(torch.utils.data.Dataset):
    def __init__(self, data_file, sparse_factor=-1):
        self.data_file = data_file
        self.sparse_factor = sparse_factor
        self.file_lines = open(data_file).read().splitlines()
        
    def __len__(self):
        return len(self.file_lines)

    def get_example(self, idx):
        # Select sample
        line = self.file_lines[idx]
        # Clear leading/trailing characters
        line = line.strip()

        # Extract p1
        p1 = line.split(' p1 ')[0].split(' ')
        p1 = np.array([[float(p1[i]), float(p1[i + 1])] for i in range(0, len(p1), 2)])

        # Extract p2
        left = line.split(' p1 ')[1]
        p2 = left.split(' p2 ')[0].split(' ')
        p2 = np.array([[float(p2[i]), float(p2[i + 1])] for i in range(0, len(p2), 2)])

        # Extract p3
        left = line.split(' p2 ')[1]
        p3 = left.split(' mu ')[0].split(' ')
        p3 = np.array([[float(p3[i]), float(p3[i + 1])] for i in range(0, len(p3), 2)])

        # Extract mu
        left = left.split(' mu ')[1]
        mu = left.split(' tour ')[0].split(' ')
        mu = np.array([float(mu[i]) for i in range(len(mu))])

        # Extract tours
        tour = line.split(' tour ')[1]
        tour = tour.split(' ')
        tour = np.array([int(t) for t in tour])
        tour -= 1
        return p1, p2, p3, mu, tour

    def __getitem__(self, idx):
        p1, p2, p3, mu, tour = self.get_example(idx)
        # Return a densely connected graph
        adj_matrix = np.zeros((p1.shape[0], p1.shape[0]))
        for i in range(tour.shape[0] - 1):
            adj_matrix[tour[i], tour[i + 1]] = 1

        # return idx, points, weights, mu, adj_matrix, tour
        return (
            torch.LongTensor(np.array([idx], dtype=np.int64)),
            torch.from_numpy(p1).float(),
            torch.from_numpy(p2).float(),
            torch.from_numpy(p3).float(),
            torch.from_numpy(mu),
            torch.from_numpy(adj_matrix).float(),
            torch.from_numpy(tour).long(),
        )


# d = MOTSPGraphDataset('../../3p/train_100_25600.txt')
# a = d.__getitem__(0)
# print(a[-3])
