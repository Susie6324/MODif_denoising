import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
from pytorch_lightning.utilities import rank_zero_info
from co_datasets.ppp_motsp_graph_dataset import PPPMOTSPGraphDataset
from pp_mometa_model import COMetaModel
from utils.diffusion_schedulers import InferenceSchedule
from utils.tsp_utils import TSPEvaluator, batched_two_opt_torch_w, merge_tours
torch.set_printoptions(threshold=torch.inf)

class PPPMOTSPModel(COMetaModel):
    def __init__(self,
                 param_args=None):
        super(PPP MOTSPModel, self).__init__(param_args=param_args, node_feature_only=False)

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

    def setup_datasets(self):
        """Setup training, validation, and test datasets."""
        self.train_dataset = PPPMOTSPGraphDataset(
            data_file=os.path.join(self.args.storage_path, self.args.training_split),
            sparse_factor=self.args.sparse_factor,
        )

        self.test_dataset = PPPMOTSPGraphDataset(
            data_file=os.path.join(self.args.storage_path, self.args.test_split),
            sparse_factor=self.args.sparse_factor,
        )

        self.validation_dataset = PPPMOTSPGraphDataset(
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
            mu_sequence: list, sequence of mu values
            index: int, index of desired mu value

        Returns:
            float: mu value at specified index
        """
        return mu_sequence[index]

    # ============================================================================
    # Processing Functions for Multi-Objective TSP
    # ============================================================================
    def process_mu_sequence(self, adj_mat, mu_sequence, np_w1, np_w2,
                            np_edge_index, tsp_solver, device,
                            sparse_graph=False, parallel_sampling=1,
                            sequential_sampling=1):
        """
        Process a complete sequence of mu values for 3-objective TSP.

        Args:
            adj_mat: numpy array, adjacency matrix (may have multiple samples)
            mu_sequence: list, mu values to process
            np_w1: numpy array, first weight matrix (3 objectives)
            np_w2: numpy array, second weight matrix (3 objectives)
            np_edge_index: optional, edge indices
            tsp_solver: TSPEvaluator object
            device: torch device
            sparse_graph: bool
            parallel_sampling: int
            sequential_sampling: int

        Returns:
            list: processing results for each mu value
        """
        results = []
        mu_results = []

        for mu in mu_sequence:
            # Compute weight matrix for 3-objective case
            # Using mu to combine the two weight sets
            np_weights = mu * np_w1 + (1 - mu) * np_w2

            # Process single mu value
            mu_result = self.process_single_mu(
                adj_mat, mu, np_weights, np_edge_index,
                tsp_solver, device, sparse_graph,
                parallel_sampling, sequential_sampling
            )
            mu_results.append(mu_result)

        # Process and collect results
        for i, (mu, best_tour_no2, best_tour_2opt, greedy_time, two_opt_time) in enumerate(mu_results):
            results.append({
                'mu': mu,
                'best_tour_no2': best_tour_no2,
                'best_tour_2opt': best_tour_2opt,
                'greedy_time': greedy_time,
                'two_opt_time': two_opt_time,
                'costs': tsp_solver.evaluate_batch(np.array([best_tour_no2, best_tour_2opt]))
            })

        return results

    def merge_tours(self, adj_mat, np_weights, np_edge_index,
                    sparse_graph=False, parallel_sampling=1):
        """
        Merge tours using diffusion-based decoding.

        Args:
            adj_mat: numpy array, adjacency matrix
            np_weights: numpy array, weight matrix for 3 objectives
            np_edge_index: optional, edge indices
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
            np_weights: numpy array, weight matrix for 3 objectives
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

    def evaluate_tsp(self, data, mu_sequence=None):
        """
        Evaluate TSP solution with optional mu sequence.

        Args:
            data: input data
            mu_sequence: optional sequence of mu values

        Returns:
            dict: evaluation results
        """
        if mu_sequence is None:
            mu_sequence = [0.5]  # Default mu value

        # Extract data
        idx, points, p1_weights, p2_weights, mu, adj_matrix, tour = data

        # Initialize TSP evaluator
        tsp_solver = TSPEvaluator()
        device = self.device

        # Process mu sequence
        results = self.process_mu_sequence(
            adj_matrix.cpu().numpy(), mu_sequence,
            p1_weights.cpu().numpy(), p2_weights.cpu().numpy(),
            None, tsp_solver, device
        )

        return results