"""The handler for training and evaluation of 3-Objective TSP."""

import os
from argparse import ArgumentParser

import torch
import wandb
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.callbacks.progress import TQDMProgressBar
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.strategies.ddp import DDPStrategy
from pytorch_lightning.utilities import rank_zero_info

from ppp_motsp_model import PPPMOTSPModel


# ============================================================================
# Output Processing Callback
# ============================================================================
class OutputProcessingCallback:
    """Callback to handle output data from the model."""

    def __init__(self, args):
        self.args = args
        self.all_output_data = []

    def process_batch_output(self, output_data, batch_idx):
        """Process output data from a single batch."""
        if isinstance(output_data, dict) and 'output_data' in output_data:
            # Handle data from run_direct_mode, run_tree_mode, etc.
            output_info = output_data['output_data']
            self._save_output_data(output_info, output_data.get('timing'))
        elif isinstance(output_data, dict):
            # Handle direct output data
            if 'folder_name' in output_data:  # From Expand function
                self._save_expand_data(output_data)
            else:
                self.all_output_data.append(output_data)

    def _save_output_data(self, output_info, timing=None):
        """Save output data to files."""
        problem_size = output_info['problem_size']
        hidden_dim_str = output_info['hidden_dim_str']
        batch_idx = output_info['batch_idx']
        mode = output_info['mode']

        # Get output directory
        if hidden_dim_str:
            subdir_name = f'{problem_size}_{hidden_dim_str}'
        else:
            subdir_name = f'{problem_size}'

        output_dir = os.path.join(self.args.output_path, subdir_name, mode)
        os.makedirs(output_dir, exist_ok=True)

        # Save base data
        tours_no2 = output_info['base_data']['no2']
        tours_2opt = output_info['base_data']['2opt']

        # Save tours
        filename = f'tours_{batch_idx}.txt'
        filepath = os.path.join(output_dir, filename)
        with open(filepath, 'w') as f:
            f.write('\n'.join(map(str, tours_no2)))

        # Save 2-opt tours
        ls_output_dir = os.path.join(self.args.output_path, subdir_name, f'ls_{mode}')
        os.makedirs(ls_output_dir, exist_ok=True)

        ls_filename = f'2_tours_{batch_idx}.txt'
        ls_filepath = os.path.join(ls_output_dir, ls_filename)
        with open(ls_filepath, 'w') as f:
            f.write('\n'.join(map(str, tours_2opt)))

        # Handle expansion data
        if 'expand' in output_info:
            expand_data = output_info['expand']
            if expand_data['type'] == 'mdif':
                self._handle_expand(expand_data, problem_size, hidden_dim_str, batch_idx)

        print(f"Saved output for batch {batch_idx}, mode {mode}")

    def _handle_expand(self, expand_data, problem_size, hidden_dim_str, batch_idx):
        """Handle expansion data."""
        folder_name = expand_data['folder_name']
        file_name = expand_data['file_name']

        # Create directories
        output_dir = os.path.join(self.args.output_path, f'{problem_size}_{hidden_dim_str}', folder_name)
        os.makedirs(output_dir, exist_ok=True)

        ls_dir = os.path.join(self.args.output_path, f'{problem_size}_{hidden_dim_str}', f'ls_{folder_name}')
        os.makedirs(ls_dir, exist_ok=True)

        # Save tours
        e_tour = expand_data['e_tour']
        e_tour_2 = expand_data['e_tour_2']

        filename = f'{folder_name}_{batch_idx}.txt'
        filepath = os.path.join(output_dir, filename)
        with open(filepath, 'w') as f:
            f.write('\n'.join(map(str, e_tour)))

        ls_filename = f'2_{folder_name}_{batch_idx}.txt'
        ls_filepath = os.path.join(ls_dir, ls_filename)
        with open(ls_filepath, 'w') as f:
            f.write('\n'.join(map(str, e_tour_2)))

        print(f"Saved expand output for batch {batch_idx}, folder {folder_name}")

    def _save_multi_decode_output(self, output_info, batch_idx):
        """Save multi-decode output data."""
        problem_size = output_info['problem_size']
        hidden_dim_str = output_info['hidden_dim_str']
        mode = output_info['mode']

        # Create output directory
        output_dir = os.path.join(self.args.output_path, f'{problem_size}_{hidden_dim_str}', mode)
        os.makedirs(output_dir, exist_ok=True)

        # Save tours
        tours_no2 = output_info['base_data']['no2']
        tours_2opt = output_info['base_data']['2opt']

        # Save base tours
        filename = f'multi_{batch_idx}.txt'
        filepath = os.path.join(output_dir, filename)
        with open(filepath, 'w') as f:
            f.write('\n'.join(map(str, tours_no2)))

        # Save 2-opt tours
        ls_dir = os.path.join(self.args.output_path, f'{problem_size}_{hidden_dim_str}', f'ls_{mode}')
        os.makedirs(ls_dir, exist_ok=True)

        ls_filename = f'2_multi_{batch_idx}.txt'
        ls_filepath = os.join(ls_dir, ls_filename)
        with open(ls_filepath, 'w') as f:
            f.write('\n'.join(map(str, tours_2opt)))

        print(f"Saved multi-decode output for batch {batch_idx}, mode {mode}")

    def _save_tree2_output(self, output_info, batch_idx):
        """Save tree2 output data."""
        problem_size = output_info['problem_size']
        hidden_dim_str = output_info['hidden_dim_str']

        # Create output directories
        output_dir = os.path.join(self.args.output_path, f'{problem_size}_{hidden_dim_str}', 'tree2')
        os.makedirs(output_dir, exist_ok=True)

        ls_dir = os.path.join(self.args.output_path, f'{problem_size}_{hidden_dim_str}', 'ls_t2')
        os.makedirs(ls_dir, exist_ok=True)

        # Save tours
        tours_no2 = output_info['base_data']['no2']
        tours_2opt = output_info['base_data']['2opt']

        filename = f'tree2_{batch_idx}.txt'
        filepath = os.path.join(output_dir, filename)
        with open(filepath, 'w') as f:
            f.write('\n'.join(map(str, tours_no2)))

        ls_filename = f'2_tree2_{batch_idx}.txt'
        ls_filepath = os.path.join(ls_dir, ls_filename)
        with open(ls_filepath, 'w') as f:
            f.write('\n'.join(map(str, tours_2opt)))

        print(f"Saved tree2 output for batch {batch_idx}")

    def _save_expand_output(self, expand_data):
        """Save expand output data."""
        problem_size = expand_data['problem_size']
        hidden_dim_str = expand_data['hidden_dim_str']
        batch_idx = expand_data['batch_idx']
        folder_name = expand_data['folder_name']

        # Create output directories
        output_dir = os.path.join(self.args.output_path, f'{problem_size}_{hidden_dim_str}', folder_name)
        os.makedirs(output_dir, exist_ok=True)

        ls_dir = os.path.join(self.args.output_path, f'{problem_size}_{hidden_dim_str}', f'ls_{folder_name}')
        os.makedirs(ls_dir, exist_ok=True)

        # Save tours
        e_tour = expand_data['e_tour']
        e_tour_2 = expand_data['e_tour_2']

        filename = f'{folder_name}_{batch_idx}.txt'
        filepath = os.path.join(output_dir, filename)
        with open(filepath, 'w') as f:
            f.write('\n'.join(map(str, e_tour)))

        ls_filename = f'2_{folder_name}_{batch_idx}.txt'
        ls_filepath = os.path.join(ls_dir, ls_filename)
        with open(ls_filepath, 'w') as f:
            f.write('\n'.join(map(str, e_tour_2)))

        print(f"Saved expand output for batch {batch_idx}, folder {folder_name}")


def arg_parser():
    parser = ArgumentParser(description='Train a Pytorch-Lightning diffusion model on 3-Objective TSP dataset.')
    parser.add_argument('--task', type=str, required=True)
    parser.add_argument('--storage_path', type=str, required=True)
    parser.add_argument('--training_split', type=str, default='storage/data/3p/train_100_2560.txt')
    parser.add_argument('--training_split_label_dir', type=str, default=None,
                        help="Directory containing labels for training split (used for MIS).")
    parser.add_argument('--validation_split', type=str, default='storage/data/3p/pic_100.txt')
    parser.add_argument('--test_split', type=str, default='storage/data/3p/pic_100.txt')
    parser.add_argument('--validation_examples', type=int, default=64)

    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_epochs', type=int, default=50)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-6)
    parser.add_argument('--lr_scheduler', type=str, default='cosine', choices=['constant', 'cosine'])
    parser.add_argument('--lr_warmup_steps', type=int, default=0)

    parser.add_argument('--n_layers', type=int, default=6)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--aggregation', type=str, default='sum', choices=['sum', 'mean', 'max'])
    parser.add_argument('--diffusion_type', type=str, default='categorical', choices=['gaussian', 'categorical'])
    parser.add_argument('--diffusion_schedule', type=str, default='linear', choices=['linear', 'quad', 'exp'])
    parser.add_argument('--diffusion_steps', type=int, default=1000)
    parser.add_argument('--sparse_factor', type=int, default=-1)
    parser.add_argument('--use_activation_checkpoint', action='store_true')

    parser.add_argument('--output_path', type=str, default='output')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--precision', type=str, default='32-true', choices=['32-true', 'bf16-mixed'])

    # Model-specific parameters
    parser.add_argument('--problem_size', type=int, default=100)
    parser.add_argument('--decode_strategy', type=str, default='direct', choices=['direct', 'tree', 'tree2'])
    parser.add_argument('--mu_num', type=int, default=11, help="Number of mu values for multi-objective decoding")
    parser.add_argument('--parallel_sampling', type=int, default=1)
    parser.add_argument('--sequential_sampling', type=int, default=1)
    parser.add_argument('--two_opt_iterations', type=int, default=100)

    parser.add_argument('--log_path', type=str, default='logs')
    parser.add_argument('--project_name', type=str, default='ppp-motsp')
    parser.add_argument('--entity', type=str, default=None)
    parser.add_argument('--group', type=str, default=None)
    parser.add_argument('--name', type=str, default=None)

    return parser


def main():
    parser = arg_parser()
    args = parser.parse_args()

    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Create output directories
    os.makedirs(args.output_path, exist_ok=True)
    os.makedirs(args.log_path, exist_ok=True)

    # Initialize model
    model = PPPMOTSPModel(param_args=args)

    # Setup datasets
    model.setup_datasets()

    # Initialize PyTorch Lightning Trainer
    trainer = Trainer(
        default_root_dir=args.output_path,
        callbacks=[
            TQDMProgressBar(refresh_rate=1),
            LearningRateMonitor(logging_interval='step'),
            ModelCheckpoint(
                dirpath=os.path.join(args.output_path, 'checkpoints'),
                filename='best-{epoch:02d}-{val_loss:.2f}',
                save_top_k=1,
                monitor='val_loss',
                mode='min',
                save_last=True
            ),
            OutputProcessingCallback(args)
        ],
        logger=WandbLogger(
            name=args.name,
            group=args.group,
            project=args.project_name,
            entity=args.entity,
            log_dir=args.log_path,
            save_dir=args.log_path
        ),
        max_epochs=args.num_epochs,
        accelerator='auto',
        strategy=DDPStrategy(find_unused_parameters=False),
        precision=args.precision,
        benchmark=True,
        enable_progress_bar=True,
        enable_model_summary=True,
    )

    # Run training or testing
    if args.task == 'train':
        trainer.fit(model)
    elif args.task == 'test':
        trainer.test(model)
    elif args.task == 'eval':
        trainer.validate(model)
    else:
        raise ValueError(f"Unknown task: {args.task}")


if __name__ == '__main__':
    import numpy as np
    main()