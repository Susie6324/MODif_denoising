import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
from pytorch_lightning.utilities import rank_zero_info
from co_datasets.pw_motsp_graph_dataset import MOTSPGraphDataset
from pw_mometa_model import COMetaModel
from utils.diffusion_schedulers import InferenceSchedule
from utils.tsp_utils import TSPEvaluator, batched_two_opt_torch_w, merge_tours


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

    def forward(self, points, weights, adj, mu, t, edge_index):
        return self.model(points, weights, adj, mu, t, edge_index)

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

    def categorical_denoise_step(self, points, weights, xt, mu, t, device, edge_index=None, target_t=None):
        with torch.no_grad():
            t = torch.from_numpy(t).view(1)
            x0_pred = self.forward(
                points.float().to(device),
                weights.float().to(device),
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

    def mo_denoise_step(self, points, weights, xt, mu, t, device, edge_index=None, target_t=None):
        with torch.no_grad():
            t = torch.from_numpy(t).view(1)
            x0_pred = self.forward(
                points.float().to(device),
                weights.float().to(device),
                xt.float().to(device),
                mu.float().to(device),
                t.float().to(device),
                edge_index.long().to(device) if edge_index is not None else None,
            )
            x0_pred_prob = x0_pred.permute((0, 2, 3, 1)).contiguous().softmax(dim=-1)
            # x0 = batch × n × n × 2, for Bernoulli sampling
            ans = torch.zeros_like(xt)
            for i in range(x0_pred_prob.shape[0]):
                xt_now = xt[i].unsqueeze(0)
                x0_pred_now = x0_pred_prob[i].unsqueeze(0)
                ans[i] = self.categorical_posterior(target_t, t, x0_pred_now, xt_now)
            # xt = batch × n × n
            return ans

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

    def tree(self, d):
        all = []
        return all

    def test_step(self, batch, batch_idx, split='test'):
        with torch.no_grad():
                        edge_index = None
            np_edge_index = None
            device = batch[-1].device
            real_batch_idx, points, weights, mu, adj_matrix, gt_tour = batch
            np_points = points.cpu().numpy()[0]
            np_w1 = self.points2weights(points)
            np_w2 = weights.cpu().numpy()[0]
            np_mu = mu.cpu().numpy()[0]
            np_weights = np_mu * np_w1 + (1-np_mu) * np_w2
            np_gt_tour = gt_tour.cpu().numpy()[0]
            stacked_tours = []
            ns, merge_iterations = 0, 0

            if self.args.parallel_sampling > 1:
                points = points.repeat(self.args.parallel_sampling, 1, 1)
                weights = weights.repeat(self.args.parallel_sampling, 1, 1)

            for _ in range(self.args.sequential_sampling):
                # 创建了一个与 adj_matrix 具有相同形状的张量 xt，其中的元素是从标准正态分布中随机采样得到的
                xt = torch.randn_like(adj_matrix.float())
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
                        points, weights, xt, mu, t1, device, edge_index, target_t=t2)
                    # heatmap = xt.float().cpu().detach().numpy() + 1e-6

                adj_mat = xt.float().cpu().detach().numpy() + 1e-6
                if self.args.save_numpy_heatmap:
                    self.run_save_numpy_heatmap(adj_mat, np_points, real_batch_idx, split)
                # greedy: [B, N+1], list
                tours, merge_iterations = merge_tours(
                    adj_mat, np_weights, np_edge_index,
                    sparse_graph=self.sparse,
                    parallel_sampling=self.args.parallel_sampling,
                )
                stacked_tours.append(tours)
                # self.save_thing("heatmap", adj_mat, "heatmap")
                # self.save_thing("points", np_points, "points")
                # self.save_thing("edge_index", np_edge_index, "edge_index")

                # Refine using 2-opt
                # solver_tours,  [B, N+1] ndarray, the visiting sequence of each city
                two_opt_tours, ns = batched_two_opt_torch_w(
                    np_weights.astype("float64"), np.array(tours).astype('int64'),
                    max_iterations=self.args.two_opt_iterations, device=device)
                stacked_tours.append(two_opt_tours)
                # 屏蔽 local search 再查看结果


            solved_tours = np.concatenate(stacked_tours, axis=0)
            # print(solved_tours)
            tsp_solver = TSPEvaluator(np_points, np_w2)
            gt_w1, gt_w2, gt_total = tsp_solver.evaluate(np_gt_tour)

            total_sampling = self.args.parallel_sampling * self.args.sequential_sampling
            all_total = [tsp_solver.evaluate(solved_tours[i])[-1] for i in range(total_sampling)]
            best_total_id = np.argmin(all_total)
            best_tour = solved_tours[best_total_id]
            best_w1, best_w2, best_total = tsp_solver.evaluate(best_tour)

            metrics = {
                f"{split}/gt_w1": gt_w1,
                f"{split}/gt_w2": gt_w2,
                f"{split}/gt_cost": gt_total,
                f"{split}/2opt_iterations": ns,
                f"{split}/merge_iterations": merge_iterations,
                f"{split}/best_w1": best_w1,
                f"{split}/best_w2": best_w2,
            }
            for k, v in metrics.items():
                self.log(k, v, on_epoch=True, sync_dist=True)
            self.log(f"{split}/solved_cost", best_total, prog_bar=True, on_epoch=True, sync_dist=True)

            # save multi tours
            if self.args.mu_num > 0 and split == 'test':
                mu_num = self.args.mu_num
                # 测试相邻mu的热图是不是差不多
                # mus = [0.2] * mu_num
                # mu_step = 4
                # for i in range(mu_num // mu_step):
                #     for j in range(mu_step):
                #         mus[i * 4 + j] += 0.2 * i + j * 0.01
                # mus = torch.tensor(mus)

                u_mu = []
                for i in range(mu_num):
                    now = i / (mu_num - 1)
                    u_mu.append(now)
                # mu = torch.rand([1, 1])
                # mu = mus[m_num].reshape([1, 1])
                if self.args.direct_d:
                    ans_tour = []
                    mu = torch.tensor(u_mu).unsqueeze(1)
                    points1 = points.repeat(mu_num, 1, 1)
                    weights1 = weights.repeat(mu_num, 1, 1)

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
                            points1, weights1, xt, mu, t1, device, edge_index, target_t=t2)
                        # heatmap = xt.float().cpu().detach().numpy() + 1e-6
                    adj_mat = xt.float().cpu().detach().numpy() + 1e-6
                    tsp_solver = TSPEvaluator(np_points, np_w2)
                    for m_num in range(mu_num):
                        stacked_tours = []
                        # self.save_thing('hha', adj_mat, 'heatmap')
                        # np_mu = mu.cpu.numpy()[0]
                        np_mu = u_mu[m_num]
                        np_weights = np_mu * np_w1 + (1 - np_mu) * np_w2
                        adj_now = adj_mat[m_num]
                        adj_now = adj_now[np.newaxis, :]
                        # greedy: [B, N+1], list
                        tours, merge_iterations = merge_tours(
                            adj_now, np_weights, np_edge_index,
                            sparse_graph=self.sparse,
                            parallel_sampling=self.args.parallel_sampling,
                        )
                        stacked_tours.append(tours)

                        two_opt_tours, ns = batched_two_opt_torch_w(
                            np_weights.astype("float64"), np.array(tours).astype('int64'),
                            max_iterations=self.args.two_opt_iterations, device=device)
                        stacked_tours.append(two_opt_tours)

                        solved_tours = np.concatenate(stacked_tours, axis=0)
                        # tsp_solver = TSPEvaluator(np_points, np_w2)
                        total_sampling = self.args.parallel_sampling * self.args.sequential_sampling
                        # all_solved_costs = [tsp_solver.evaluate(solved_tours[i])[-1] for i in range(total_sampling)]
                        all_solved_costs = [tsp_solver.evaluate(solved_tours[i])[-1] for i in range(solved_tours.shape[0])]
                        best_tour_id = np.argmin(all_solved_costs)
                        best_tour = solved_tours[best_tour_id].tolist()
                        ans_tour.append(np_mu)
                        ans_tour.append(best_tour)
                    end = time.time()
                    print("Directly solving", mu_num, "sub:", end - start)
                    file_name = 'tours_' + str(batch_idx) + '.txt'
                    s_tours = '\n'.join(map(str, ans_tour))
                    with open(file_name, 'w') as f:
                        f.write(s_tours)

                if self.args.multi_decode:
                    for k in range(2, 5):
                        new_mu = [u_mu[i] for i in range(mu_num) if (i % k == 0 or i == mu_num-1)]
                        n_mu = torch.tensor(new_mu).unsqueeze(1)
                        n_mu_num = len(new_mu)

                        points2 = points.repeat(n_mu_num, 1, 1)
                        weights2 = weights.repeat(n_mu_num, 1, 1)

                        xt = torch.randn_like(adj_matrix.float())
                        xt = xt.repeat(n_mu_num, 1, 1)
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
                                points2, weights2, xt, n_mu, t1, device, edge_index, target_t=t2)
                            # heatmap = xt.float().cpu().detach().numpy() + 1e-6
                        adj_mat = xt.float().cpu().detach().numpy() + 1e-6
                        multi_tour = []
                        for i in range(mu_num):
                            np_mu = u_mu[i]
                            np_weights = np_mu * np_w1 + (1 - np_mu) * np_w2
                            mid = i % k
                            l = (i - mid)//k
                            r = (i + k - mid)//k
                            if r > n_mu_num-1:
                                r = n_mu_num-1
                            adj_l = adj_mat[l][np.newaxis, :]
                            adj_r = adj_mat[r][np.newaxis, :]
                            list_l = []
                            tour_l, merge_iterations = merge_tours(
                                adj_l, np_weights, np_edge_index,
                                sparse_graph=self.sparse,
                                parallel_sampling=self.args.parallel_sampling,
                            )
                            list_l.append(tour_l)
                            two_opt_tour_l, ns = batched_two_opt_torch_w(
                                np_weights.astype("float64"), np.array(tour_l).astype('int64'),
                                max_iterations=self.args.two_opt_iterations, device=device)
                            list_l.append(two_opt_tour_l)
                            stour_l = np.concatenate(list_l, axis=0)
                            all_l_costs = [tsp_solver.evaluate(stour_l[i])[-1] for i in range(stour_l.shape[0])]
                            best_l_tour_id = np.argmin(all_l_costs)
                            best_l_cost = all_l_costs[best_l_tour_id]
                            best_l_tour = stour_l[best_l_tour_id].tolist()

                            list_r = []
                            tour_r, merge_iterations = merge_tours(
                                adj_r, np_weights, np_edge_index,
                                sparse_graph=self.sparse,
                                parallel_sampling=self.args.parallel_sampling,
                            )
                            list_r.append(tour_r)
                            two_opt_tour_r, ns = batched_two_opt_torch_w(
                                np_weights.astype("float64"), np.array(tour_r).astype('int64'),
                                max_iterations=self.args.two_opt_iterations, device=device)
                            list_r.append(two_opt_tour_r)
                            stour_r = np.concatenate(list_r, axis=0)
                            all_r_costs = [tsp_solver.evaluate(stour_r[i])[-1] for i in range(stour_r.shape[0])]
                            best_r_tour_id = np.argmin(all_r_costs)
                            best_r_cost = all_l_costs[best_r_tour_id]
                            best_r_tour = stour_r[best_r_tour_id].tolist()

                            # sum_l = tsp_solver.evaluate(stour_l[0])[-1]
                            # sum_r = tsp_solver.evaluate(stour_r[0])[-1]
                            better_tour = best_l_tour
                            if best_l_cost > best_r_cost:
                                better_tour = best_r_tour
                            multi_tour.append(np_mu)
                            multi_tour.append(better_tour)
                        end = time.time()
                        print(k, "solving", mu_num, "sub:", end - start)
                        file_name = 'multi_' + str(k) + '_' + str(batch_idx) + '.txt'
                        m_tours = '\n'.join(map(str, multi_tour))
                        with open(file_name, 'w') as f:
                            f.write(m_tours)

                if self.args.tree_decode:
                    mu_0 = []
                    for i in range(mu_num):
                        now = i / (mu_num - 1)
                        mu_0.append(now)
                    mu_all = [mu_0]
                    for i in range(1, mu_num - 3):
                        mu_now, mu_pred = [], mu_all[-1]
                        l_pred = len(mu_pred)
                        for j in range(l_pred - 1):
                            mu_now.append(round((mu_pred[j] + mu_pred[j + 1]) / 2.0, 6))
                        mu_all.append(mu_now)
                    mu_all.reverse()
                    mu_all_num = len(mu_all)
                    len_0 = len(mu_all[0])
                    xt = torch.randn_like(adj_matrix.float())
                    xt = xt.repeat(len_0, 1, 1)
                    xt = torch.randn_like(xt)
                    xt = (xt > 0).long()

                    steps = self.args.inference_diffusion_steps
                    time_schedule = InferenceSchedule(inference_schedule=self.args.inference_schedule,
                                                      T=self.diffusion.T, inference_T=steps)
                    start = time.time()
                    for i in range(steps):
                        t1, t2 = time_schedule(i)
                        t1 = np.array([t1]).astype(int)
                        t2 = np.array([t2]).astype(int)
                        if i >= mu_all_num:
                            mu_now = mu_all[-1]
                        else:
                            mu_now = mu_all[i]
                        mu_now_num = len(mu_now)
                        mu_now = torch.tensor(mu_now).unsqueeze(1)
                        points_t = points.repeat(mu_now_num, 1, 1)
                        weights_t = weights.repeat(mu_now_num, 1, 1)
                        xt = self.categorical_denoise_step(
                            points_t, weights_t, xt, mu_now, t1, device, edge_index, target_t=t2)
                        if i < mu_all_num - 1:
                            xt = torch.cat((xt, xt[-1].unsqueeze(0)), dim=0)

                    adj_mat = xt.float().cpu().detach().numpy() + 1e-6
                    tree_tour = []
                    for i in range(mu_num):
                        np_mu = u_mu[i]
                        np_weights = np_mu * np_w1 + (1 - np_mu) * np_w2
                        adj_now = adj_mat[i][np.newaxis, :]
                        t_tours, merge_iterations = merge_tours(
                            adj_now, np_weights, np_edge_index,
                            sparse_graph=self.sparse,
                            parallel_sampling=self.args.parallel_sampling,
                        )
                        # t_solved_tours = np.concatenate([t_tours], axis=0)

                        two_t_tours, ns = batched_two_opt_torch_w(
                            np_weights.astype("float64"), np.array(t_tours).astype('int64'),
                            max_iterations=self.args.two_opt_iterations, device=device)
                        t_solved_tours = np.concatenate([two_t_tours], axis=0)

                        total_sampling = self.args.parallel_sampling * self.args.sequential_sampling
                        all_solved_costs = [tsp_solver.evaluate(t_solved_tours[i])[-1] for i in range(total_sampling)]
                        best_tour_id = np.argmin(all_solved_costs)
                        best_tour = t_solved_tours[best_tour_id].tolist()
                        tree_tour.append(np_mu)
                        tree_tour.append(best_tour)
                    end = time.time()
                    print('Tree decoding', mu_num, 'sub:', end - start)
                    file_name = 'tree_' + str(batch_idx) + '.txt'
                    tree_tours = '\n'.join(map(str, tree_tour))
                    with open(file_name, 'w') as f:
                        f.write(tree_tours)

                    mu_0 = []
                    for i in range(mu_num):
                        now = i / (mu_num - 1)
                        mu_0.append(now)
                    mu_all_2 = [mu_0]
                    split_n = 3
                    for i in range(1, mu_num // split_n):
                        mu_now, mu_pred = [], mu_all_2[-1]
                        l_pred = len(mu_pred)
                        l_s = l_pred // split_n
                        for s in range(split_n):
                            for j in range(l_s - 1):
                                mu_now.append(round(
                                    (mu_pred[s * l_s + j] + mu_pred[s * l_s + j + 1]) / 2.0, 6))
                        mu_all_2.append(mu_now)
                    mu_all_2.reverse()
                    mu_all = [item for sublist in mu_all_2 for item in [sublist, sublist]]
                    mu_all_num = len(mu_all)
                    len_0 = len(mu_all[0])
                    xt = torch.randn_like(adj_matrix.float())
                    xt = xt.repeat(len_0, 1, 1)
                    xt = torch.randn_like(xt)
                    xt = (xt > 0).long()
                    start = time.time()
                    for i in range(steps):
                        t1, t2 = time_schedule(i)
                        t1 = np.array([t1]).astype(int)
                        t2 = np.array([t2]).astype(int)
                        if i >= mu_all_num:
                            mu_now = mu_all[-1]
                        else:
                            mu_now = mu_all[i]
                        mu_now_num = len(mu_now)
                        mu_now = torch.tensor(mu_now).unsqueeze(1)
                        points_t = points.repeat(mu_now_num, 1, 1)
                        weights_t = weights.repeat(mu_now_num, 1, 1)
                        xt = self.categorical_denoise_step(
                            points_t, weights_t, xt, mu_now, t1, device, edge_index, target_t=t2)
                        if i < mu_all_num - 1 and i % 2 != 0:
                            xt_size = xt.shape[0]
                            xt_list = []
                            i_now = i // 2 + 1
                            for j in range(xt_size):
                                xt_list.append(xt[j])
                                if j % i_now == 0:
                                    xt_list.append(xt[j])
                            xt = torch.stack(xt_list)

                    adj_mat = xt.float().cpu().detach().numpy() + 1e-6
                    tree2_tour = []
                    for i in range(mu_num):
                        np_mu = u_mu[i]
                        np_weights = np_mu * np_w1 + (1 - np_mu) * np_w2
                        adj_now = adj_mat[i][np.newaxis, :]
                        t_tours, merge_iterations = merge_tours(
                            adj_now, np_weights, np_edge_index,
                            sparse_graph=self.sparse,
                            parallel_sampling=self.args.parallel_sampling,
                        )
                        # t2_solved_tours = np.concatenate([t_tours], axis=0)

                        two_t_tours, ns = batched_two_opt_torch_w(
                            np_weights.astype("float64"), np.array(t_tours).astype('int64'),
                            max_iterations=self.args.two_opt_iterations, device=device)
                        t2_solved_tours = np.concatenate([two_t_tours], axis=0)

                        total_sampling = self.args.parallel_sampling * self.args.sequential_sampling
                        all_solved_costs = [tsp_solver.evaluate(t2_solved_tours[i])[-1] for i in range(total_sampling)]
                        best_tour_id = np.argmin(all_solved_costs)
                        best_tour = t2_solved_tours[best_tour_id].tolist()
                        tree2_tour.append(np_mu)
                        tree2_tour.append(best_tour)
                    end = time.time()
                    print('Tree2 decoding', mu_num, 'sub:', end - start)
                    file_name = 'tree2_' + str(batch_idx) + '.txt'
                    tree2_tours = '\n'.join(map(str, tree2_tour))
                    with open(file_name, 'w') as f:
                        f.write(tree2_tours)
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
