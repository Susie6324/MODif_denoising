import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
from pytorch_lightning.utilities import rank_zero_info
import matplotlib.pyplot as plt
from models.EtoP import my_mds
from co_datasets.pp_motsp_graph_dataset import MOTSPGraphDataset
from scipy.spatial.distance import cdist
np.set_printoptions(threshold=np.inf)  # 允许打印所有元素

data = '../../storage/data/2_p/train_p_2_100.txt'
t = MOTSPGraphDataset(data)
sun = []
p = t.__getitem__(0)[1]
w = t.__getitem__(0)[2]
print(p.shape, w.shape)
# plt.figure(figsize=(8, 4))
# plt.subplot(121)
# plt.scatter(p1[:, 0], p1[:, 1])
#
# plt.subplot(121)
# plt.scatter(p2[:, 0], p2[:, 1])
# plt.show()




