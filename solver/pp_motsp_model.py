import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
from pytorch_lightning.utilities import rank_zero_info
from co_datasets.pp_motsp_graph_dataset import MOTSPGraphDataset
from pp_mometa_model import COMetaModel
from utils.diffusion_schedulers import InferenceSchedule
from utils.tsp_utils import TSPEvaluator, batched_two_opt_torch_w, merge_tours
torch.set_printoptions(threshold=torch.inf)

class MOTSPModel(COMetaModel):
    def __init__(self,
                 param_args=None):
        super(MOTSPModel, self).__init__(param_args=param_args, node_feature_only=False)

    def _get_problem_info_internal(self, np_points):
        """Internal function to get problem info without output dependencies."""
        problem_size = np_points.shape[0]
        hidden_dim = getattr(self.args, 'hidden_dim', 128)
        hidden_dim_str = f'HD{hidden_dim}' if hidden_dim != 128 else ''
        return problem_size, hidden_dim_str

    def collect_output_data(self, np_points, tours_no2, tours_2opt, batch_idx,
                           mu_num=None, mode='direct', expand_data=None):
        """
        Collect all output data for saving.

        Args:
            np_points: numpy array of points
            tours_no2: tours without 2-opt
            tours_2opt: tours with 2-opt
            batch_idx: batch index
            mu_num: number of mu values (for multi-decode)
            mode: decoding mode
            expand_data: additional expansion data

        Returns:
            dict: containing all data to be saved
        """
        problem_size, hidden_dim_str = self._get_problem_info_internal(np_points)

        output_data = {
            'problem_size': problem_size,
            'hidden_dim_str': hidden_dim_str,
            'batch_idx': batch_idx,
            'mode': mode,
            'base_data': {
                'no2': tours_no2,
                '2opt': tours_2opt
            }
        }

        if mu_num is not None:
            output_data['mu_num'] = mu_num

        if expand_data is not None:
            output_data['expand'] = expand_data

        return output_data

        # Helper functions extracted to improve code organization
        # These functions reduce code duplication and improve maintainability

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

    # ============================================================================
    # Helper Functions for Mu Value Generation
    # ============================================================================
    def generate_mu_sequence(self, mu_num):
        """
        Generate a linear sequence of mu values.

        Args:
            mu_num: int, number of mu values to generate

        Returns:
            list: Linear sequence from 0.0 to 1.0
        """
        return [i / (mu_num - 1) for i in range(mu_num)]

    def get_mu_value(self, mu_sequence, index):
        """
        Get a specific mu value from the sequence.

        Args:
            mu_sequence: list, mu value sequence
            index: int, index in sequence

        Returns:
            float: mu value
        """
        return mu_sequence[index]

    def compute_weights(self, np_mu, np_w1, np_w2):
        """
        Compute combined weights from two weight matrices using mu.

        Args:
            np_mu: float, interpolation coefficient
            np_w1: numpy array, first weight matrix
            np_w2: numpy array, second weight matrix

        Returns:
            numpy array: Combined weight matrix
        """
        return np_mu * np_w1 + (1 - np_mu) * np_w2

    # ============================================================================
    # Helper Functions for Diffusion Setup and Process
    # ============================================================================
    def initialize_diffusion_noise(self, adj_matrix, num_samples=1):
        """
        Initialize random noise for diffusion.

        Args:
            adj_matrix: torch tensor, reference adjacency matrix
            num_samples: int, number of samples to generate

        Returns:
            torch tensor: Random noise tensor
        """
        xt = torch.randn_like(adj_matrix.float())
        if num_samples > 1:
            xt = xt.repeat(num_samples, 1, 1)
        xt = torch.randn_like(xt)
        xt = (xt > 0).long()
        return xt

    def setup_diffusion_schedule(self):
        """
        Setup the diffusion inference schedule.

        Returns:
            tuple: (time_schedule, steps)
        """
        steps = self.args.inference_diffusion_steps
        time_schedule = InferenceSchedule(
            inference_schedule=self.args.inference_schedule,
            T=self.diffusion.T,
            inference_T=steps
        )
        return time_schedule, steps

    def run_diffusion_process(self, points, weights, xt, mu, time_schedule, steps, device, edge_index=None):
        """
        Run the complete diffusion denoising process.

        Args:
            points: torch tensor, point coordinates
            weights: torch tensor, weight matrices
            xt: torch tensor, initial noise
            mu: torch tensor or list, mu values
            time_schedule: InferenceSchedule object
            steps: int, number of diffusion steps
            device: torch device
            edge_index: optional, edge indices for sparse graphs

        Returns:
            numpy array: Denoised adjacency matrix
        """
        for i in range(steps):
            t1, t2 = time_schedule(i)
            t1 = np.array([t1]).astype(int)
            t2 = np.array([t2]).astype(int)
            xt = self.categorical_denoise_step(
                points, weights, xt, mu, t1, device, edge_index, target_t=t2
            )

        return xt.float().cpu().detach().numpy() + 1e-6

    # ============================================================================
    # Helper Functions for Tour Processing and Refinement
    # ============================================================================
    def extract_tours_from_adjacency(self, adj_mat, np_weights, np_edge_index,
                                      sparse_graph=False, parallel_sampling=1):
        """
        Extract tours from adjacency matrix using merge operation.

        Args:
            adj_mat: numpy array, adjacency matrix
            np_weights: numpy array, weight matrix
            np_edge_index: optional, edge indices for sparse graphs
            sparse_graph: bool, whether using sparse representation
            parallel_sampling: int, number of parallel samples

        Returns:
            tuple: (tours list, merge_iterations)
        """
        tours, merge_iterations = merge_tours(
            adj_mat, np_weights, np_edge_index,
            sparse_graph=sparse_graph,
            parallel_sampling=parallel_sampling,
        )
        return tours, merge_iterations

    def apply_two_opt_refinement(self, np_weights, tours, device):
        """
        Apply 2-opt local search to refine tours.

        Args:
            np_weights: numpy array, weight matrix
            tours: list, initial tours
            device: torch device

        Returns:
            tuple: (refined_tours, iterations)
        """
        return batched_two_opt_torch_w(
            np_weights.astype("float64"),
            np.array(tours).astype('int64'),
            max_iterations=self.args.two_opt_iterations,
            device=device
        )

    def process_single_mu(self, adj_mat, np_mu, np_weights, np_edge_index,
                          tsp_solver, device, sparse_graph=False,
                          parallel_sampling=1, sequential_sampling=1):
        """
        Complete processing pipeline for a single mu value.

        Args:
            adj_mat: numpy array, adjacency matrix
            np_mu: float, mu value
            np_weights: numpy array, computed weight matrix
            np_edge_index: optional, edge indices
            tsp_solver: TSPEvaluator object
            device: torch device
            sparse_graph: bool
            parallel_sampling: int
            sequential_sampling: int

        Returns:
            tuple: (np_mu, best_tour_no2opt, best_tour_2opt,
                    greedy_time, two_opt_time)
        """
        # Greedy extraction
        start = time.time()
        tours, _ = merge_tours(
            adj_mat, np_weights, np_edge_index,
            sparse_graph=sparse_graph,
            parallel_sampling=parallel_sampling,
        )

        solved_tours_no2 = np.concatenate([tours], axis=0)
        total_sampling = parallel_sampling * sequential_sampling
        all_costs = [tsp_solver.evaluate(solved_tours_no2[i])[-1]
                     for i in range(total_sampling)]
        best_id = np.argmin(all_costs)
        best_tour_no2 = solved_tours_no2[best_id].tolist()
        greedy_time = time.time() - start

        # 2-opt refinement
        start = time.time()
        two_opt_tours, _ = self.apply_two_opt_refinement(np_weights, tours, device)

        solved_tours_2opt = np.concatenate([two_opt_tours], axis=0)
        all_costs_2opt = [tsp_solver.evaluate(solved_tours_2opt[i])[-1]
                          for i in range(total_sampling)]
        best_id_2opt = np.argmin(all_costs_2opt)
        best_tour_2opt = solved_tours_2opt[best_id_2opt].tolist()
        two_opt_time = time.time() - start

        return np_mu, best_tour_no2, best_tour_2opt, greedy_time, two_opt_time

    def process_mu_sequence(self, adj_mat, mu_sequence, np_w1, np_w2,
                            np_edge_index, tsp_solver, device,
                            sparse_graph=False, parallel_sampling=1,
                            sequential_sampling=1):
        """
        Process a complete sequence of mu values.

        Args:
            adj_mat: numpy array, adjacency matrix (may have multiple samples)
            mu_sequence: list, mu values to process
            np_w1: numpy array, first weight matrix
            np_w2: numpy array, second weight matrix
            np_edge_index: optional, edge indices
            tsp_solver: TSPEvaluator object
            device: torch device
            sparse_graph: bool
            parallel_sampling: int
            sequential_sampling: int

        Returns:
            tuple: (tours_no2opt, tours_2opt, total_greedy_time,
                    total_two_opt_time)
        """
        tours_no2opt = []
        tours_2opt = []
        total_greedy_time = 0
        total_two_opt_time = 0

        for i, np_mu in enumerate(mu_sequence):
            np_weights = np_mu * np_w1 + (1 - np_mu) * np_w2
            adj_now = adj_mat[i][np.newaxis, :] if len(adj_mat.shape) > 2 else adj_mat

            np_mu, tour_no2, tour_2opt, g_time, l_time = self.process_single_mu(
                adj_now, np_mu, np_weights, np_edge_index,
                tsp_solver, device, sparse_graph, parallel_sampling, sequential_sampling
            )

            tours_no2opt.append(np_mu)
            tours_no2opt.append(tour_no2)
            tours_2opt.append(np_mu)
            tours_2opt.append(tour_2opt)

            total_greedy_time += g_time
            total_two_opt_time += l_time

        return tours_no2opt, tours_2opt, total_greedy_time, total_two_opt_time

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

    # ============================================================================
    # Mode-Specific Solving Functions
    # ============================================================================
    def run_direct_mode(self, points, weights, adj_matrix, mu_sequence,
                        np_w1, np_w2, np_points, np_edge_index,
                        batch_idx, device, edge_index):
        """
        Execute Direct solving mode.

        Args:
            points: torch tensor, point coordinates
            weights: torch tensor, weight matrices
            adj_matrix: torch tensor, adjacency matrix
            mu_sequence: list, mu values
            np_w1, np_w2: numpy arrays, weight matrices
            np_points: numpy array, point coordinates
            np_edge_index: optional, edge indices
            batch_idx: int, batch index
            device: torch device
            edge_index: optional, edge indices

        Returns:
            dict: Timing information
        """
        mu_num = len(mu_sequence)
        mu_tensor = torch.tensor(mu_sequence).unsqueeze(1)

        # Setup diffusion
        points1 = points.repeat(mu_num, 1, 1)
        weights1 = weights.repeat(mu_num, 1, 1)
        xt = self.initialize_diffusion_noise(adj_matrix, mu_num)
        time_schedule, steps = self.setup_diffusion_schedule()

        # Run diffusion
        start = time.time()
        adj_mat = self.run_diffusion_process(
            points1, weights1, xt, mu_tensor, time_schedule, steps,
            device, edge_index
        )
        dif_time = time.time() - start

        # Process tours
        tsp_solver = TSPEvaluator(np_points, np_w2)
        tours_no2, tours_2opt, g_time, l_time = self.process_mu_sequence(
            adj_mat, mu_sequence, np_w1, np_w2, np_edge_index,
            tsp_solver, device, self.sparse,
            self.args.parallel_sampling, self.args.sequential_sampling
        )

        # Collect results for external saving
        output_data = self.collect_output_data(
            np_points, tours_no2, tours_2opt, batch_idx,
            mu_num=mu_num, mode='direct'
        )

        # Expand if needed
        expand_data = None
        if self.args.expand and mu_num == 51:
            expand_data = {
                'type': 'mdif',
                'adj_mat': adj_mat,
                'dif_time': dif_time,
                'np_w1': np_w1,
                'np_w2': np_w2,
                'tsp_solver': tsp_solver,
                'device': device
            }
            output_data['expand'] = expand_data

        return {
            'timing': {'greedy_time': g_time, 'two_opt_time': l_time},
            'output_data': output_data
        }

    def run_tree_mode(self, points, weights, adj_matrix, mu_sequence,
                      np_w1, np_w2, np_points, np_edge_index,
                      batch_idx, device, edge_index):
        """
        Execute Tree solving mode.

        Args:
            Same as run_direct_mode

        Returns:
            dict: Timing information
        """
        mu_num = len(mu_sequence)
        mu_all = self._build_tree_mu_sequence(mu_num)
        mu_all_num = len(mu_all)
        len_0 = len(mu_all[0])

        # Setup diffusion with tree-specific mu schedule
        xt = self.initialize_diffusion_noise(adj_matrix, len_0)
        time_schedule, steps = self.setup_diffusion_schedule()

        start = time.time()
        for i in range(steps):
            t1, t2 = time_schedule(i)
            t1 = np.array([t1]).astype(int)
            t2 = np.array([t2]).astype(int)

            mu_now = mu_all[i] if i < mu_all_num else mu_all[-1]
            mu_now_num = len(mu_now)
            mu_tensor = torch.tensor(mu_now).unsqueeze(1)
            points_t = points.repeat(mu_now_num, 1, 1)
            weights_t = weights.repeat(mu_now_num, 1, 1)

            xt = self.categorical_denoise_step(
                points_t, weights_t, xt, mu_tensor, t1, device, edge_index, target_t=t2
            )

            # Tree-specific expansion
            if i < mu_all_num - 1 and i % 2 != 0:
                m = mu_now_num // 2
                xt_l, xt_r = xt[:m], xt[m:]
                xt_l = torch.cat((xt_l, xt_l[-1].unsqueeze(0)), dim=0)
                xt_r = torch.cat((xt_r[0].unsqueeze(0), xt_r), dim=0)
                xt = torch.cat((xt_l, xt_r), dim=0)

        adj_mat = xt.float().cpu().detach().numpy() + 1e-6
        dif_time = time.time() - start

        # Process tours
        tsp_solver = TSPEvaluator(np_points, np_w2)
        tours_no2, tours_2opt, g_time, l_time = self.process_mu_sequence(
            adj_mat, mu_sequence, np_w1, np_w2, np_edge_index,
            tsp_solver, device, self.sparse,
            self.args.parallel_sampling, self.args.sequential_sampling
        )

        # Collect results for external saving
        output_data = self.collect_output_data(
            np_points, tours_no2, tours_2opt, batch_idx,
            mu_num=mu_num, mode='tree'
        )

        # Expand if needed
        expand_data = None
        if self.args.expand and mu_num == 51:
            expand_data = {
                'type': 'mtree',
                'adj_mat': adj_mat,
                'dif_time': dif_time,
                'np_w1': np_w1,
                'np_w2': np_w2,
                'tsp_solver': tsp_solver,
                'device': device
            }
            output_data['expand'] = expand_data

        return {
            'timing': {'greedy_time': g_time, 'two_opt_time': l_time},
            'output_data': output_data
        }

    def _build_tree_mu_sequence(self, mu_num):
        """
        Build the tree-structured mu sequence.

        Args:
            mu_num: int, number of mu values

        Returns:
            list: Tree-structured mu sequence
        """
        mu_0 = [i / (mu_num - 1) for i in range(mu_num)]
        mu_all = [mu_0, mu_0]

        for i in range(mu_num // 2 - 1):
            mu_pred = mu_all[-1]
            l_pred = len(mu_pred)
            m = l_pred // 2
            mu_l, mu_r = mu_pred[:m - 1], mu_pred[m + 1:]
            mu_all.append(mu_l + mu_r)
            mu_all.append(mu_l + mu_r)

        mu_all.reverse()
        return mu_all

    def run_large_batch_mode(self, points, weights, adj_matrix, mu_sequence,
                             np_w1, np_w2, np_points, np_edge_index,
                             batch_idx, device, edge_index):
        """
        Execute Large Batch solving mode (2-batch variant).

        Args:
            Same as run_direct_mode

        Returns:
            dict: Timing information
        """
        mu_num = len(mu_sequence)
        num1 = mu_num // 2
        num2 = mu_num - num1

        mu1 = torch.tensor(mu_sequence[:num1]).unsqueeze(1)
        mu2 = torch.tensor(mu_sequence[num1:]).unsqueeze(1)

        # Setup two batches
        points1 = points.repeat(num1, 1, 1)
        weights1 = weights.repeat(num1, 1, 1)
        xt1 = self.initialize_diffusion_noise(adj_matrix, num1)

        points2 = points.repeat(num2, 1, 1)
        weights2 = weights.repeat(num2, 1, 1)
        xt2 = self.initialize_diffusion_noise(adj_matrix, num2)

        time_schedule, steps = self.setup_diffusion_schedule()

        # Run diffusion on both batches
        start = time.time()
        for i in range(steps):
            t1, t2 = time_schedule(i)
            t1 = np.array([t1]).astype(int)
            t2 = np.array([t2]).astype(int)
            xt1 = self.categorical_denoise_step(
                points1, weights1, xt1, mu1, t1, device, edge_index, target_t=t2
            )
            xt2 = self.categorical_denoise_step(
                points2, weights2, xt2, mu2, t1, device, edge_index, target_t=t2
            )

        adj_mat1 = xt1.float().cpu().detach().numpy() + 1e-6
        adj_mat2 = xt2.float().cpu().detach().numpy() + 1e-6
        adj_mat = np.concatenate((adj_mat1, adj_mat2), axis=0)
        dif_time = time.time() - start

        # Process tours
        tsp_solver = TSPEvaluator(np_points, np_w2)
        tours_no2, tours_2opt, g_time, l_time = self.process_mu_sequence(
            adj_mat, mu_sequence, np_w1, np_w2, np_edge_index,
            tsp_solver, device, self.sparse,
            self.args.parallel_sampling, self.args.sequential_sampling
        )

        # Collect results for external saving
        output_data = self.collect_output_data(
            np_points, tours_no2, tours_2opt, batch_idx,
            mu_num=mu_num, mode='B2'
        )

        # Expand if needed
        expand_data = None
        if self.args.expand and mu_num == 51:
            expand_data = {
                'type': 'B2m',
                'adj_mat': adj_mat,
                'dif_time': dif_time,
                'np_w1': np_w1,
                'np_w2': np_w2,
                'tsp_solver': tsp_solver,
                'device': device
            }
            output_data['expand'] = expand_data

        return {
            'timing': {'greedy_time': g_time, 'two_opt_time': l_time},
            'output_data': output_data
        }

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

    def Expand(self, adj_mat, folder_name, file_name, dif_time, np_w1, np_w2, tsp_solver, device, batch_idx):
        """
        Expanded processing method using new helper functions.
        Processes 101 interpolation points between mu values.
        """
        e_tour = []
        e_tour_2 = []
        g_time = dif_time
        ls_time = 0

        # Extract problem info for proper path construction
        # We need to get points from the batch to determine problem size
        # Note: This assumes we can infer problem size from adj_mat shape
        problem_size = adj_mat.shape[-1]  # Assuming square matrix n x n
        hidden_dim = getattr(self.args, 'hidden_dim', 128)
        hidden_dim_str = f'HD{hidden_dim}' if hidden_dim != 128 else ''

        for i in range(101):
            now = i / (101 - 1)
            np_mu = now
            np_weights = np_mu * np_w1 + (1 - np_mu) * np_w2
            adj_now = adj_mat[i // 2][np.newaxis, :]
            if i % 2 != 0:
                adj_l = adj_mat[i // 2][np.newaxis, :]
                adj_r = adj_mat[i // 2 + 1][np.newaxis, :]
                adj_now = adj_l / 2 + adj_r / 2

            start = time.time()
            tours, merge_iterations = merge_tours(
                adj_now, np_weights, None,
                sparse_graph=self.sparse,
                parallel_sampling=self.args.parallel_sampling,
            )
            solved_tours_no2 = np.concatenate([tours], axis=0)
            all_solved_costs = [tsp_solver.evaluate(solved_tours_no2[i])[-1] for i in
                                range(solved_tours_no2.shape[0])]
            best_tour_id = np.argmin(all_solved_costs)
            best_tour = solved_tours_no2[best_tour_id].tolist()
            end = time.time()
            g_time += end - start
            e_tour.append(np_mu)
            e_tour.append(best_tour)

            start = time.time()
            two_opt_tours, ns = batched_two_opt_torch_w(
                np_weights.astype("float64"), np.array(tours).astype('int64'),
                max_iterations=self.args.two_opt_iterations, device=device)
            solved_tours = np.concatenate([two_opt_tours], axis=0)
            all_solved_costs = [tsp_solver.evaluate(solved_tours[i])[-1] for i in
                                range(solved_tours.shape[0])]
            best_tour_id = np.argmin(all_solved_costs)
            best_tour = solved_tours[best_tour_id].tolist()
            end = time.time()
            ls_time += end - start
            e_tour_2.append(np_mu)
            e_tour_2.append(best_tour)

        print(folder_name, "solving", 101, "sub:", g_time)
        print("2-opt time:", ls_time)

        # Return data for external saving instead of directly saving
        output_data = {
            'folder_name': folder_name,
            'file_name': file_name,
            'batch_idx': batch_idx,
            'e_tour': e_tour,
            'e_tour_2': e_tour_2,
            'problem_size': problem_size,
            'hidden_dim_str': hidden_dim_str,
            'g_time': g_time,
            'ls_time': ls_time
        }

        return output_data

    def test_step(self, batch, batch_idx, split='test'):
        """
        Refactored test_step function using helper functions for better organization.
        """
        print(split)
        with torch.no_grad():
            edge_index = None
            np_edge_index = None
            device = batch[-1].device

            # Extract batch data
            real_batch_idx, points, weights, mu, adj_matrix, gt_tour = batch
            np_points = points.cpu().numpy()[0]
            np_w = weights.cpu().numpy()[0]
            np_w1 = self.points2weights(points)
            np_w2 = self.points2weights(weights)
            np_mu = mu.cpu().numpy()[0]
            np_weights = np_mu * np_w1 + (1-np_mu) * np_w2
            np_gt_tour = gt_tour.cpu().numpy()[0]

            stacked_tours = []
            ns, merge_iterations = 0, 0

            # Setup parallel sampling
            if self.args.parallel_sampling > 1:
                points = points.repeat(self.args.parallel_sampling, 1, 1)
                weights = weights.repeat(self.args.parallel_sampling, 1, 1)

            # Main sampling loop
            for _ in range(self.args.sequential_sampling):
                # Initialize diffusion noise
                xt = self.initialize_diffusion_noise(adj_matrix, self.args.parallel_sampling)
                time_schedule, steps = self.setup_diffusion_schedule()

                # Run diffusion process
                adj_mat = self.run_diffusion_process(
                    points, weights, xt, mu, time_schedule, steps, device, edge_index
                )

                # Save heatmap if requested
                if self.args.save_numpy_heatmap:
                    self.run_save_numpy_heatmap(adj_mat, np_points, real_batch_idx, split)

                # Extract tours from adjacency
                tours, merge_iterations = self.extract_tours_from_adjacency(
                    adj_mat, np_weights, np_edge_index,
                    sparse_graph=self.sparse,
                    parallel_sampling=self.args.parallel_sampling
                )

                # Apply 2-opt refinement
                two_opt_tours, ns = self.apply_two_opt_refinement(np_weights, tours, device)
                stacked_tours.append(two_opt_tours)

            # Evaluate results
            solved_tours = np.concatenate(stacked_tours, axis=0)
            tsp_solver = TSPEvaluator(np_points, np_w2)
            gt_w1, gt_w2, gt_total = tsp_solver.evaluate(np_gt_tour)

            total_sampling = self.args.parallel_sampling * self.args.sequential_sampling
            all_total = [tsp_solver.evaluate(solved_tours[i])[-1] for i in range(total_sampling)]
            best_total_id = np.argmin(all_total)
            best_tour = solved_tours[best_total_id]
            best_w1, best_w2, best_total = tsp_solver.evaluate(best_tour)

            # Log metrics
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

            # Run multi-objective modes if requested
            if self.args.mu_num > 0 and split == 'test':
                mu_sequence = self.generate_mu_sequence(self.args.mu_num)

                # Direct mode
                if self.args.direct_d:
                    print('Direct mode')
                    timing = self.run_direct_mode(
                        points, weights, adj_matrix, mu_sequence,
                        np_w1, np_w2, np_points, np_edge_index,
                        batch_idx, device, edge_index
                    )
                    print(f"Directly solving {self.args.mu_num} sub: {timing['greedy_time']}")
                    print(f"2-opt time: {timing['two_opt_time']}")

                # Multi-decode modes
                if self.args.multi_decode > 2:
                    for k in range(2, self.args.multi_decode):
                        new_mu = [mu_sequence[i] for i in range(self.args.mu_num)
                                 if (i % k == 0 or i == self.args.mu_num-1)]
                        n_mu = torch.tensor(new_mu).unsqueeze(1)

                        points2 = points.repeat(len(new_mu), 1, 1)
                        weights2 = weights.repeat(len(new_mu), 1, 1)
                        xt = self.initialize_diffusion_noise(adj_matrix, len(new_mu))
                        time_schedule, steps = self.setup_diffusion_schedule()

                        start = time.time()
                        adj_mat = self.run_diffusion_process(
                            points2, weights2, xt, n_mu, time_schedule, steps, device, edge_index
                        )
                        g_time_total = time.time() - start

                        # Process tours
                        multi_tour = []
                        multi_tour_2 = []
                        w_k = [0]
                        for i in range(1, k):
                            w_k.append(i/k)

                        for i in range(self.args.mu_num):
                            np_mu = mu_sequence[i]
                            np_weights = np_mu * np_w1 + (1 - np_mu) * np_w2

                            mid = i % k
                            l = (i - mid)//k
                            r = (i + k - mid)//k
                            if r > len(new_mu) - 1:
                                r = len(new_mu) - 1
                            adj_now = adj_mat[l][np.newaxis, :]
                            if mid != 0:
                                adj_l = adj_mat[l][np.newaxis, :]
                                adj_r = adj_mat[r][np.newaxis, :]
                                adj_now = adj_l * w_k[mid] + adj_r * (1-w_k[mid])

                            # Process single mu
                            np_mu, tour_no2, tour_2opt, g_time_i, l_time = self.process_single_mu(
                                adj_now, np_mu, np_weights, np_edge_index,
                                tsp_solver, device, self.sparse,
                                self.args.parallel_sampling, self.args.sequential_sampling
                            )
                            g_time_total += g_time_i

                            multi_tour.append(np_mu)
                            multi_tour.append(tour_no2)
                            multi_tour_2.append(np_mu)
                            multi_tour_2.append(tour_2opt)

                        print(f"{k} solving {self.args.mu_num} sub: {g_time_total}")
                        print(f"2-opt time: {l_time}")

                        # Collect multi-decode results for external saving
                        output_data = self.collect_output_data(
                            np_points, multi_tour, multi_tour_2, batch_idx,
                            mu_num=self.args.mu_num, mode=f'multi_{k}'
                        )

                        # Store the data for later processing
                        if not hasattr(self, '_multi_decode_results'):
                            self._multi_decode_results = []
                        self._multi_decode_results.append({
                            'k': k,
                            'output_data': output_data
                        })

                # Tree modes
                if self.args.tree_decode:
                    print('Tree mode')
                    timing = self.run_tree_mode(
                        points, weights, adj_matrix, mu_sequence,
                        np_w1, np_w2, np_points, np_edge_index,
                        batch_idx, device, edge_index
                    )
                    print(f'Tree {self.args.mu_num} sub: {timing["greedy_time"]}')
                    print(f'2-opt time: {timing["two_opt_time"]}')

                    # Tree2 mode (ternary tree structure)
                    print('Tree2 mode')
                    mu_0 = self.generate_mu_sequence(self.args.mu_num)
                    mu_all_2 = [mu_0]
                    split_n = 3
                    for i in range(1, self.args.mu_num // split_n):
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
                    mu_now = mu_all[0]
                    mu_now_num = len(mu_now)

                    len_0 = len(mu_all[0])
                    xt = self.initialize_diffusion_noise(adj_matrix, len_0)
                    time_schedule, steps = self.setup_diffusion_schedule()

                    start = time.time()
                    for i in range(steps):
                        t1, t2 = time_schedule(i)
                        t1 = np.array([t1]).astype(int)
                        t2 = np.array([t2]).astype(int)
                        mu_now = mu_all[i] if i < mu_all_num else mu_all[-1]
                        mu_now_num = len(mu_now)
                        mu_tensor = torch.tensor(mu_now).unsqueeze(1)
                        points_t = points.repeat(mu_now_num, 1, 1)
                        weights_t = weights.repeat(mu_now_num, 1, 1)

                        xt = self.categorical_denoise_step(
                            points_t, weights_t, xt, mu_tensor, t1, device, edge_index, target_t=t2
                        )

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
                    dif_time = time.time() - start
                    g_time_total = 0  # Initialize for tree2 mode

                    # Process tours for tree2
                    tree2_tour = []
                    tree2_tour_2 = []
                    for i in range(self.args.mu_num):
                        np_mu = mu_sequence[i]
                        np_weights = np_mu * np_w1 + (1 - np_mu) * np_w2
                        adj_now = adj_mat[i][np.newaxis, :]

                        np_mu, tour_no2, tour_2opt, g_time_i, l_time = self.process_single_mu(
                            adj_now, np_mu, np_weights, np_edge_index,
                            tsp_solver, device, self.sparse,
                            self.args.parallel_sampling, self.args.sequential_sampling
                        )
                        g_time_total += g_time_i

                        tree2_tour.append(np_mu)
                        tree2_tour.append(tour_no2)
                        tree2_tour_2.append(np_mu)
                        tree2_tour_2.append(tour_2opt)

                    print(f'Tree2 decoding {self.args.mu_num} sub: {dif_time + g_time_total}')
                    print(f'2-opt time: {l_time}')

                    # Collect tree2 results for external saving
                    output_data = self.collect_output_data(
                        np_points, tree2_tour, tree2_tour_2, batch_idx,
                        mu_num=self.args.mu_num, mode='tree2'
                    )

                    # Store the data for later processing
                    if not hasattr(self, '_tree2_results'):
                        self._tree2_results = []
                    self._tree2_results.append(output_data)

                    if self.args.expand and self.args.mu_num == 51:
                        expand_data = {
                            'type': 'mtree2',
                            'adj_mat': adj_mat,
                            'dif_time': dif_time,
                            'np_w1': np_w1,
                            'np_w2': np_w2,
                            'tsp_solver': tsp_solver,
                            'device': device
                        }
                        output_data['expand'] = expand_data

            # Large batch modes
            if self.args.large > 0 and split == 'test':
                mu_sequence = self.generate_mu_sequence(self.args.large)

                if self.args.l2b:
                    print('Large 2 batch:', self.args.large)
                    timing = self.run_large_batch_mode(
                        points, weights, adj_matrix, mu_sequence,
                        np_w1, np_w2, np_points, np_edge_index,
                        batch_idx, device, edge_index
                    )
                    print(f"Large 2 batch {self.args.large} sub: {timing['greedy_time']}")
                    print(f"2-opt time: {timing['two_opt_time']}")

                if self.args.l3b:
                    print('Large 3 batch:', self.args.large)
                    mu_num = self.args.large
                    u_mu = self.generate_mu_sequence(mu_num)

                    num1 = mu_num // 3
                    mu1 = torch.tensor(u_mu[:num1]).unsqueeze(1)
                    points1 = points.repeat(num1, 1, 1)
                    weights1 = weights.repeat(num1, 1, 1)
                    xt1 = self.initialize_diffusion_noise(adj_matrix, num1)

                    num2 = mu_num // 3
                    mu2 = torch.tensor(u_mu[num1:num1 + num2]).unsqueeze(1)
                    points2 = points.repeat(num2, 1, 1)
                    weights2 = weights.repeat(num2, 1, 1)
                    xt2 = self.initialize_diffusion_noise(adj_matrix, num2)

                    num3 = mu_num - num1 - num2
                    mu3 = torch.tensor(u_mu[num1 + num2:]).unsqueeze(1)
                    points3 = points.repeat(num3, 1, 1)
                    weights3 = weights.repeat(num3, 1, 1)
                    xt3 = self.initialize_diffusion_noise(adj_matrix, num3)

                    time_schedule, steps = self.setup_diffusion_schedule()

                    start = time.time()
                    for i in range(steps):
                        t1, t2 = time_schedule(i)
                        t1 = np.array([t1]).astype(int)
                        t2 = np.array([t2]).astype(int)
                        xt1 = self.categorical_denoise_step(
                            points1, weights1, xt1, mu1, t1, device, edge_index, target_t=t2
                        )
                        xt2 = self.categorical_denoise_step(
                            points1, weights1, xt2, mu2, t1, device, edge_index, target_t=t2
                        )
                        xt3 = self.categorical_denoise_step(
                            points3, weights3, xt3, mu3, t1, device, edge_index, target_t=t2
                        )

                    adj_mat1 = xt1.float().cpu().detach().numpy() + 1e-6
                    adj_mat2 = xt2.float().cpu().detach().numpy() + 1e-6
                    adj_mat3 = xt3.float().cpu().detach().numpy() + 1e-6
                    adj_mat = np.concatenate((adj_mat1, adj_mat2, adj_mat3), axis=0)
                    dif_time = time.time() - start

                    if self.args.expand and mu_num == 51:
                        problem_size, hidden_dim_str = self.get_problem_info(np_points)
                        expand_data = {
                            'type': 'B3m',
                            'adj_mat': adj_mat,
                            'dif_time': dif_time,
                            'np_w1': np_w1,
                            'np_w2': np_w2,
                            'tsp_solver': tsp_solver,
                            'device': device,
                            'batch_idx': batch_idx,
                            'folder_name': 'B3m'
                        }
                        # Store the data for later processing
                        if not hasattr(self, '_expand_results'):
                            self._expand_results = []
                        self._expand_results.append(expand_data)

        # Collect all output data
        output_data = {
            'metrics': metrics,
            'batch_idx': batch_idx,
            'np_points': np_points,
            'np_w1': np_w1,
            'np_w2': np_w2
        }

        # Add multi-decode results if any
        if hasattr(self, '_multi_decode_results'):
            output_data['multi_decode'] = self._multi_decode_results
            self._multi_decode_results = []  # Clear for next batch

        # Add tree2 results if any
        if hasattr(self, '_tree2_results'):
            output_data['tree2'] = self._tree2_results
            self._tree2_results = []  # Clear for next batch

        # Add expand results if any
        if hasattr(self, '_expand_results'):
            output_data['expand'] = self._expand_results
            self._expand_results = []  # Clear for next batch

        return output_data

    def validation_step(self, batch, batch_idx):
        return self.test_step(batch, batch_idx, split='val')
