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

        # Extract points
        points = line.split(' weights ')[0].split(' ')
        points = np.array([[float(points[i]), float(points[i + 1])] for i in range(0, len(points), 2)])

        # Extract weights
        left = line.split(' weights ')[1]
        weights = left.split(' mu ')[0].split(' ')
        weights = np.array([[float(weights[i]), float(weights[i + 1])] for i in range(0, len(weights), 2)])

        # Extract mu
        left = left.split(' mu ')[1]
        mu = float(left.split(' tour ')[0].split(' ')[0])

        # Extract tours
        tour = line.split(' tour ')[1]
        tour = tour.split(' ')
        tour = np.array([int(t) for t in tour])
        tour -= 1
        return points, weights, mu, tour

    def __getitem__(self, idx):
        points, weights, mu, tour = self.get_example(idx)
        # Return a densely connected graph
        adj_matrix = np.zeros((points.shape[0], points.shape[0]))
        for i in range(tour.shape[0] - 1):
            adj_matrix[tour[i], tour[i + 1]] = 1

        # return idx, points, weights, mu, adj_matrix, tour
        return (
            torch.LongTensor(np.array([idx], dtype=np.int64)),
            torch.from_numpy(points).float(),
            torch.from_numpy(weights).float(),
            torch.Tensor([mu]),
            torch.from_numpy(adj_matrix).float(),
            torch.from_numpy(tour).long(),
        )
