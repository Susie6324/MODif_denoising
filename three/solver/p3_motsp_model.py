import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
from pytorch_lightning.utilities import rank_zero_info
from co_datasets.p3_motsp_graph_dataset import MOTSPGraphDataset
from p3_mometa_model import COMetaModel
from utils.diffusion_schedulers import InferenceSchedule
from utils.tsp_utils import TSPEvaluator, batched_two_opt_torch_w, merge_tours
torch.set_printoptions(threshold=torch.inf)

class MOTSPModel(COMetaModel):
    def __init__(self,
                 param_args=None):
        super(MOTSPModel, self).__init__(param_args=param_args, node_feature_only=False)

        self.train_dataset = MOTSPGraphDataset(
            data_file=os.path.join(self.args.storage_path, self.args.training_split),
            sparse_factor=self.args.sparse_factor,
        )

        self.test_dataset = MOTSPGraphDataset(
            data_file=os.path.join(self.args.storage_path, self.args.test_split),
            sparse_factor=self.args.sparse_factor,
        )

        self.validation_dataset = MOTSPGraphDataset(
            data_file=os.path.join(self.args.storage_path, self.args.validation_split),
            sparse_factor=self.args.sparse_factor,
        )

    def forward(self, p1, p2, p3, adj, mu, t, edge_index):
        return self.model(p1, p2, p3, adj, mu, t, edge_index)

    def categorical_training_step(self, batch, batch_idx):
        edge_index = None
        _, points, weights, mu, adj_matrix, _ = batch
        # torch.Size([8, 100, 2]) torch.Size([8, 1])
        t = np.random.randint(1, self.diffusion.T + 1, points.shape[0]).astype(int)
        # if not self.sparse:
        #     _, points, weights, mu, adj_matrix, _ = batch
        #     t = np.random.randint(1, self.diffusion.T + 1, points.shape[0]).astype(int)
        # else:
        #     _, graph_data, point_indicator, edge_indicator, _ = batch
        #     t = np.random.randint(1, self.diffusion.T + 1, point_indicator.shape[0]).astype(int)
        #     route_edge_flags = graph_data.edge_attr
        #     points = graph_data.x
        #     edge_index = graph_data.edge_index
        #     num_edges = edge_index.shape[1]
        #     batch_size = point_indicator.shape[0]
        #     adj_matrix = route_edge_flags.reshape((batch_size, num_edges // batch_size))

        # Sample from diffusion
        # 从 batch_size × n × n 的邻接矩阵
        # 变成 batch_size × n × n × 2，每格的0或1变成一个one_hot
        x0_onehot = F.one_hot(adj_matrix.long(), num_classes=2).float()
        # if self.sparse:
        #     x0_onehot = x0_onehot.unsqueeze(1)

        # 从干净的 x0 一步到 xt
        xt = self.diffusion.sample(x0_onehot, t)
        xt = xt * 2 - 1
        # batch_size × n × n；都为+-的1.0几的值
        xt = xt * (1.0 + 0.05 * torch.rand_like(xt))

        # if self.sparse:
        #     t = torch.from_numpy(t).float()
        #     t = t.reshape(-1, 1).repeat(1, adj_matrix.shape[1]).reshape(-1)
        #     xt = xt.reshape(-1)
        #     adj_matrix = adj_matrix.reshape(-1)
        #     points = points.reshape(-1, 2)
        #     edge_index = edge_index.float().to(adj_matrix.device).reshape(2, -1)
        # else:
        t = torch.from_numpy(t).float().view(adj_matrix.shape[0])

        # Denoise

        x0_pred = self.forward(
            points.float().to(adj_matrix.device),
            weights.float().to(adj_matrix.device),
            xt.float().to(adj_matrix.device),
            mu.float().to(adj_matrix.device),
            t.float().to(adj_matrix.device),
            edge_index,
        )
        # Compute loss
        loss_func = nn.CrossEntropyLoss()
        loss = loss_func(x0_pred, adj_matrix.long())

        self.log("train/loss", loss)
        return loss

    def training_step(self, batch, batch_idx):
        return self.categorical_training_step(batch, batch_idx)

    def categorical_denoise_step(self, p1, p2, p3, xt, mu, t, device, edge_index=None, target_t=None):
        with torch.no_grad():
            t = torch.from_numpy(t).view(1)
            x0_pred = self.forward(
                p1.float().to(device),
                p2.float().to(device),
                p3.float().to(device),
                xt.float().to(device),
                mu.float().to(device),
                t.float().to(device),
                edge_index.long().to(device) if edge_index is not None else None,
            )
            x0_pred_prob = x0_pred.permute((0, 2, 3, 1)).contiguous().softmax(dim=-1)
            # x0 = batch × n × n × 2, for Bernoulli sampling
            xt = self.categorical_posterior(target_t, t, x0_pred_prob, xt)
            # xt = batch × n × n
            return xt

    @staticmethod
    def batch_points2weights(self, points):
        """
        return distance matrix
        Args:
          points: b, n, 2
        Returns: b, n, n
        """
        assert points.dim() == 3
        return torch.sum((points.unsqueeze(2) - points.unsqueeze(1)) ** 2, dim=-1) ** 0.5

    def points2weights(self, points):
        points = points[0]
        assert points.dim() == 2
        t_p = torch.sum((points.unsqueeze(1) - points.unsqueeze(0)) ** 2, dim=-1) ** 0.5
        weights = t_p.float().cpu().detach().numpy()
        return weights

    def test_step(self, batch, batch_idx, split='test'):
        print("-------", split, "-------")
        with torch.no_grad():
            edge_index = None
            np_edge_index = None
            device = batch[-1].device
            # if not self.sparse:
            real_batch_idx, p1, p2, p3, mu, adj_matrix, gt_tour = batch
            np_p1 = p1.cpu().numpy()[0]
            np_p2 = p2.cpu().numpy()[0]
            np_p3 = p3.cpu().numpy()[0]
            np_w1 = self.points2weights(p1)
            np_w2 = self.points2weights(p2)
            np_w3 = self.points2weights(p3)
            np_mu = mu.cpu().numpy()[0]
            np_weights = np_mu[0] * np_w1 + np_mu[1] * np_w2 + np_mu[2] * np_w3
            np_gt_tour = gt_tour.cpu().numpy()[0]

            stacked_tours = []
            ns, merge_iterations = 0, 0

            if self.args.parallel_sampling > 1:
                p1 = p1.repeat(self.args.parallel_sampling, 1, 1)
                p2 = p2.repeat(self.args.parallel_sampling, 1, 1)
                p3 = p3.repeat(self.args.parallel_sampling, 1, 1)

            for _ in range(self.args.sequential_sampling):
                # 创建了一个与 adj_matrix 具有相同形状的张量 xt，其中的元素是从标准正态分布中随机采样得到的
                xt = torch.randn_like(adj_matrix.float())
                # print(xt)
                # print(xt.shape)
                if self.args.parallel_sampling > 1:
                    xt = xt.repeat(self.args.parallel_sampling, 1, 1)
                xt = torch.randn_like(xt)
                xt = (xt > 0).long()

                steps = self.args.inference_diffusion_steps
                time_schedule = InferenceSchedule(inference_schedule=self.args.inference_schedule,
                                                  T=self.diffusion.T, inference_T=steps)

                # Diffusion iterations
                for i in range(steps):
                    t1, t2 = time_schedule(i)
                    t1 = np.array([t1]).astype(int)
                    t2 = np.array([t2]).astype(int)
                    xt = self.categorical_denoise_step(
                        p1, p2, p3, xt, mu, t1, device, edge_index, target_t=t2)
                    # heatmap = xt.float().cpu().detach().numpy() + 1e-6

                # count = torch.sum(xt > 0).item()
                # print(count)
                adj_mat = xt.float().cpu().detach().numpy() + 1e-6

                # greedy: [B, N+1], list
                tours, merge_iterations = merge_tours(
                    adj_mat, np_weights, np_edge_index,
                    sparse_graph=self.sparse,
                    parallel_sampling=self.args.parallel_sampling,
                )
                # stacked_tours.append(tours)

                # Refine using 2-opt
                # solver_tours,  [B, N+1] ndarray, the visiting sequence of each city
                two_opt_tours, ns = batched_two_opt_torch_w(
                    np_weights.astype("float64"), np.array(tours).astype('int64'),
                    max_iterations=self.args.two_opt_iterations, device=device)
                stacked_tours.append(two_opt_tours)

            solved_tours = np.concatenate(stacked_tours, axis=0)
            tsp_solver = TSPEvaluator(np_p1, np_p2, np_p3)
            gt_w1, gt_w2, gt_w3, gt_total = tsp_solver.evaluate(np_gt_tour)

            total_sampling = self.args.parallel_sampling * self.args.sequential_sampling
            all_total = [tsp_solver.evaluate(solved_tours[i])[-1] for i in range(total_sampling)]
            best_total_id = np.argmin(all_total)
            best_tour = solved_tours[best_total_id]
            best_w1, best_w2, best_w3, best_total = tsp_solver.evaluate(best_tour)

            metrics = {
                f"{split}/gt_w1": gt_w1,
                f"{split}/gt_w2": gt_w2,
                f"{split}/gt_w3": gt_w3,
                f"{split}/gt_cost": gt_total,
                f"{split}/2opt_iterations": ns,
                f"{split}/merge_iterations": merge_iterations,
                f"{split}/best_w1": best_w1,
                f"{split}/best_w2": best_w2,
                f"{split}/best_w3": best_w3,
            }
            for k, v in metrics.items():
                self.log(k, v, on_epoch=True, sync_dist=True)
            self.log(f"{split}/solved_cost", best_total, prog_bar=True, on_epoch=True, sync_dist=True)

            # save multi tours
            if self.args.mu_num > 0 and split == 'test':
                mu_num = self.args.mu_num
                u_mu = []
                for i in range(mu_num):
                    now = i / (mu_num - 1)
                    u_mu.append(now)
                # mu = torch.rand([1, 1])
                # mu = mus[m_num].reshape([1, 1])
                if self.args.direct_d:
                    ans_tour = []
                    ans_tour_2 = []
                    mu = torch.tensor(u_mu).unsqueeze(1)
                    p1 = p1.repeat(mu_num, 1, 1)
                    p2 = p2.repeat(mu_num, 1, 1)
                    p3 = p3.repeat(mu_num, 1, 1)

                    xt = torch.randn_like(adj_matrix.float())
                    xt = xt.repeat(mu_num, 1, 1)
                    xt = torch.randn_like(xt)
                    xt = (xt > 0).long()

                    steps = self.args.inference_diffusion_steps
                    time_schedule = InferenceSchedule(inference_schedule=self.args.inference_schedule,
                                                      T=self.diffusion.T, inference_T=steps)
                    # Diffusion iterations
                    start = time.time()
                    for i in range(steps):
                        t1, t2 = time_schedule(i)
                        t1 = np.array([t1]).astype(int)
                        t2 = np.array([t2]).astype(int)
                        xt = self.categorical_denoise_step(
                            p1, p2, p3, xt, mu, t1, device, edge_index, target_t=t2)
                        # heatmap = xt.float().cpu().detach().numpy() + 1e-6
                    adj_mat = xt.float().cpu().detach().numpy() + 1e-6
                    end = time.time()
                    dif_time = end - start
                    g_time = end - start
                    ls_time = 0

                    for m_num in range(mu_num):
                        stacked_tours = []
                        stacked_tours_2 = []
                        # self.save_thing('hha', adj_mat, 'heatmap')
                        # np_mu = mu.cpu.numpy()[0]
                        np_mu = u_mu[m_num]
                        np_weights = np.dot(np_mu, np.array([np_w1, np_w2, np_w3]))
                        adj_now = adj_mat[m_num]
                        adj_now = adj_now[np.newaxis, :]
                        # greedy: [B, N+1], list

                        start = time.time()
                        tours, merge_iterations = merge_tours(
                            adj_now, np_weights, np_edge_index,
                            sparse_graph=self.sparse,
                            parallel_sampling=self.args.parallel_sampling,
                        )
                        stacked_tours.append(tours)
                        solved_tours_no2 = np.concatenate(stacked_tours, axis=0)
                        total_sampling = self.args.parallel_sampling * self.args.sequential_sampling
                        all_solved_costs = [tsp_solver.evaluate(solved_tours_no2[i])[-1] for i in range(total_sampling)]
                        best_tour_id = np.argmin(all_solved_costs)
                        best_tour = solved_tours_no2[best_tour_id].tolist()
                        end = time.time()
                        g_time += end - start
                        ans_tour.append(np_mu)
                        ans_tour.append(best_tour)


                        start = time.time()
                        two_opt_tours, ns = batched_two_opt_torch_w(
                            np_weights.astype("float64"), np.array(tours).astype('int64'),
                            max_iterations=self.args.two_opt_iterations, device=device)
                        stacked_tours_2.append(two_opt_tours)
                        solved_tours = np.concatenate(stacked_tours_2, axis=0)
                        total_sampling = self.args.parallel_sampling * self.args.sequential_sampling
                        all_solved_costs = [tsp_solver.evaluate(solved_tours[i])[-1] for i in range(solved_tours.shape[0])]
                        best_tour_id = np.argmin(all_solved_costs)
                        best_tour = solved_tours[best_tour_id].tolist()
                        end = time.time()
                        ls_time += end - start
                        ans_tour_2.append(np_mu)
                        ans_tour_2.append(best_tour)

                    print("Directly solving", mu_num, "sub:", g_time)
                    print("2-opt time:", ls_time)

                    folder = '1'
                    os.makedirs(folder, exist_ok=True)
                    file_name = 'tours_' + str(batch_idx) + '.txt'
                    file_name = os.path.join(folder, file_name)
                    s_tours = '\n'.join(map(str, ans_tour))
                    with open(file_name, 'w') as f:
                        f.write(s_tours)

                    folder = 'ls_1'
                    os.makedirs(folder, exist_ok=True)
                    file_name_2 = '2_tours_' + str(batch_idx) + '.txt'
                    file_name_2 = os.path.join(folder, file_name_2)
                    s_tours_2 = '\n'.join(map(str, ans_tour_2))
                    with open(file_name_2, 'w') as f:
                        f.write(s_tours_2)
        return metrics

    def run_save_numpy_heatmap(self, adj_mat, np_points, real_batch_idx, split):
        if self.args.parallel_sampling > 1 or self.args.sequential_sampling > 1:
            raise NotImplementedError("Save numpy heatmap only support single sampling")
        exp_save_dir = os.path.join(self.logger.save_dir, self.logger.name, self.logger.version)
        heatmap_path = os.path.join(exp_save_dir, 'numpy_heatmap')
        rank_zero_info(f"Saving heatmap to {heatmap_path}")
        os.makedirs(heatmap_path, exist_ok=True)
        real_batch_idx = real_batch_idx.cpu().numpy().reshape(-1)[0]
        np.save(os.path.join(heatmap_path, f"{split}-heatmap-{real_batch_idx}.npy"), adj_mat)
        np.save(os.path.join(heatmap_path, f"{split}-points-{real_batch_idx}.npy"), np_points)

    def save_thing(self, name, thing, namething):
        exp_save_dir = os.path.join(self.logger.save_dir, self.logger.name, self.logger.version)
        tour_path = os.path.join(exp_save_dir, f"{namething}")
        os.makedirs(tour_path, exist_ok=True)
        np.save(os.path.join(tour_path, f"{name}-thing.npy"), thing)

    def validation_step(self, batch, batch_idx):
        return self.test_step(batch, batch_idx, split='val')
