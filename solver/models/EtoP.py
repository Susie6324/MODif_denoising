import numpy as np
from scipy.spatial.distance import cdist
from sklearn.manifold import MDS
import torch
import os
import matplotlib.pyplot as plt
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'


def gen_gram(dis):
    a, b = dis.shape
    gram = np.zeros([a, b])
    for i in range(a):
        for j in range(b):
            gram[i][j] = 0.5 * (dis[0][j] ** 2 + dis[i][0] ** 2 - dis[i][j] ** 2)
    return gram


def edges2points(dis):
    eps = 1e-5
    gram = gen_gram(dis)
    f_values, f_vectors = np.linalg.eig(gram)
    select_f_values = []
    for i in range(len(f_values)-1, -1, -1):
        if f_values[i] > eps:
            select_f_values.append(f_values[i])
        else:
            f_vectors = np.delete(f_vectors, i, axis=1)
    print(len(select_f_values))
    e = np.eye(len(select_f_values))
    select_f_values.reverse()
    for i in range(len(select_f_values)):
        e[i, i] = select_f_values[i]
    return np.dot(f_vectors, e ** 0.5)


def my_mds(dis, n_dims):
    '''

    :param data: (n_samples, n_features)
    :param n_dims: target n_dims
    :return: (n_samples, n_dims)
    '''

    n, d = dis.shape
    # dist = cal_pairwise_dist(data)
    dist = dis * dis
    dist[dist < 0] = 0
    T1 = np.ones((n, n)) * np.sum(dist) / n ** 2
    T2 = np.sum(dist, axis=1, keepdims=True) / n
    T3 = np.sum(dist, axis=0, keepdims=True) / n

    B = -(T1 - T2 - T3 + dist) / 2

    eig_val, eig_vector = np.linalg.eig(B)
    index_ = np.argsort(-eig_val)[:n_dims]
    picked_eig_val = eig_val[index_].real
    picked_eig_vector = eig_vector[:, index_]
    # print(picked_eig_vector.shape, picked_eig_val.shape)
    return picked_eig_vector * picked_eig_val ** (0.5)


def e2p2tensor(dis):
    npdis = dis.cpu().detach().numpy()
    ans = []
    for i in range(npdis.shape[0]):
        npe = npdis[i]
        npp = my_mds(npe, 2)
        ans.append(npp)
    ans = torch.from_numpy(np.array(ans))
    return ans


if __name__ == '__main__':
    # w = []
    # for i in range(8):
    #     points = np.random.random(size=(100, 53))
    #     dis = cdist(points, points, 'euclidean')
    #     w.append(dis)
    # w = np.array(w)
    # w = torch.from_numpy(w)
    # p = e2p2tensor(w)
    points = np.random.random(size=(100, 2))
    dis = cdist(points, points, 'euclidean')
    p1 = edges2points(dis)
    p2 = my_mds(dis, 2)
    # dis1 = cdist(p2, p2)
    # print(dis)
    # print(dis1)

    plt.figure(figsize=(8, 4))
    plt.subplot(121)
    plt.scatter(points[:, 0], points[:, 1])

    plt.subplot(121)
    plt.scatter(p1[:, 0], p1[:, 1])

    plt.subplot(121)
    plt.scatter(p2[:, 0], p2[:, 1])
    plt.show()
