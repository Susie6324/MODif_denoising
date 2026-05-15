"""The handler for training and evaluation."""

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

from pp_motsp_model import MOTSPModel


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

    def _save_expand_data(self, expand_data):
        """Save expansion data."""
        problem_size = expand_data['problem_size']
        hidden_dim_str = expand_data['hidden_dim_str']
        batch_idx = expand_data['batch_idx']
        folder_name = expand_data['folder_name']
        file_name = expand_data['file_name']

        # Get output directory
        if hidden_dim_str:
            subdir_name = f'{problem_size}_{hidden_dim_str}'
        else:
            subdir_name = f'{problem_size}'

        # Save tours
        output_dir = os.path.join(self.args.output_path, subdir_name, folder_name)
        os.makedirs(output_dir, exist_ok=True)

        filename = f'{file_name}_{batch_idx}.txt'
        filepath = os.path.join(output_dir, filename)
        with open(filepath, 'w') as f:
            f.write('\n'.join(map(str, expand_data['e_tour'])))

        # Save 2-opt tours
        ls_output_dir = os.path.join(self.args.output_path, subdir_name, f'ls_{folder_name}')
        os.makedirs(ls_output_dir, exist_ok=True)

        ls_filename = f'2_{file_name}_{batch_idx}.txt'
        ls_filepath = os.path.join(ls_output_dir, ls_filename)
        with open(ls_filepath, 'w') as f:
            f.write('\n'.join(map(str, expand_data['e_tour_2'])))

        print(f"Saved expansion data for batch {batch_idx}, folder {folder_name}")

    def _handle_expand(self, expand_data, problem_size, hidden_dim_str, batch_idx):
        """Handle expansion data."""
        # Call Expand function and save its results
        expand_result = model.Expand(
            expand_data['adj_mat'],
            expand_data['type'],
            expand_data['type'],
            expand_data['dif_time'],
            expand_data['np_w1'],
            expand_data['np_w2'],
            expand_data['tsp_solver'],
            expand_data['device'],
            batch_idx
        )

        # Save the expand result
        self._save_expand_data(expand_result)


# ============================================================================
# Test Output Callback
# ============================================================================
class TestOutputCallback:
    """Callback to handle test output data."""

    def __init__(self, args):
        self.args = args
        self.batch_outputs = []

    def on_test_batch_end(self, trainer, pl_module, outputs, batch_idx, dataloader_idx):
        """Handle the end of a test batch."""
        if outputs is not None:
            self._process_batch_outputs(outputs, batch_idx)

    def on_test_epoch_end(self, trainer, pl_module):
        """Handle the end of a test epoch."""
        print(f"Processed {len(self.batch_outputs)} test batches with output data")

    def _process_batch_outputs(self, outputs, batch_idx):
        """Process outputs from a test batch."""
        if isinstance(outputs, dict):
            # Process different types of output data
            if 'metrics' in outputs:
                # Handle main output data
                self._process_main_outputs(outputs, batch_idx)

            if 'multi_decode' in outputs:
                # Handle multi-decode results
                for md_result in outputs['multi_decode']:
                    self._save_multi_decode_output(md_result['output_data'], batch_idx)

            if 'tree2' in outputs:
                # Handle tree2 results
                for tree2_result in outputs['tree2']:
                    self._save_tree2_output(tree2_result, batch_idx)

            if 'expand' in outputs:
                # Handle expand results
                for expand_result in outputs['expand']:
                    self._save_expand_output(expand_result)

    def _process_main_outputs(self, outputs, batch_idx):
        """Process main outputs from test step."""
        np_points = outputs['np_points']
        np_w1 = outputs['np_w1']
        np_w2 = outputs['np_w2']

        # Reconstruct output info for direct mode
        problem_size = np_points.shape[0]
        hidden_dim = getattr(self.args, 'hidden_dim', 256)
        hidden_dim_str = f'HD{hidden_dim}' if hidden_dim != 128 else ''

        # Create output directory structure
        base_output_dir = os.path.join(self.args.output_path, f'{problem_size}_{hidden_dim_str}')
        os.makedirs(base_output_dir, exist_ok=True)

        print(f"Test batch {batch_idx} processed successfully")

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
        ls_filepath = os.path.join(ls_dir, ls_filename)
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
    parser = ArgumentParser(description='Train a Pytorch-Lightning diffusion model on a TSP dataset.')
    parser.add_argument('--task', type=str, required=True)
    parser.add_argument('--storage_path', type=str, required=True)
    parser.add_argument('--training_split', type=str, default='data/tsp/tsp50_train_concorde.txt')
    parser.add_argument('--training_split_label_dir', type=str, default=None,
                        help="Directory containing labels for training split (used for MIS).")
    parser.add_argument('--validation_split', type=str, default='data/tsp/tsp50_test_concorde.txt')
    parser.add_argument('--test_split', type=str, default='data/tsp/tsp50_test_concorde.txt')
    parser.add_argument('--validation_examples', type=int, default=64)

    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_epochs', type=int, default=50)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--lr_scheduler', type=str, default='constant')

    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--use_activation_checkpoint', action='store_true')

    parser.add_argument('--diffusion_type', type=str, default='categorical')
    parser.add_argument('--diffusion_schedule', type=str, default='linear')
    parser.add_argument('--diffusion_steps', type=int, default=1000)
    parser.add_argument('--inference_diffusion_steps', type=int, default=1000)
    parser.add_argument('--inference_schedule', type=str, default='linear')
    parser.add_argument('--inference_trick', type=str, default="ddim")
    parser.add_argument('--sequential_sampling', type=int, default=1)
    parser.add_argument('--parallel_sampling', type=int, default=1)

    parser.add_argument('--n_layers', type=int, default=12)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--sparse_factor', type=int, default=-1)
    parser.add_argument('--aggregation', type=str, default='sum')
    parser.add_argument('--two_opt_iterations', type=int, default=1000)
    parser.add_argument('--save_numpy_heatmap', action='store_true')

    parser.add_argument('--project_name', type=str, default='MOtsp_1')
    parser.add_argument('--wandb_entity', type=str, default=None)
    parser.add_argument('--wandb_logger_name', type=str, default=None)
    parser.add_argument("--resume_id", type=str, default=None, help="Resume training on wandb.")
    parser.add_argument('--ckpt_path', type=str, default=None)
    parser.add_argument('--resume_weight_only', action='store_true')

    parser.add_argument('--do_train', action='store_true')
    parser.add_argument('--do_test', action='store_true')
    parser.add_argument('--do_valid_only', action='store_true')

    parser.add_argument('--mu_num', type=int, default=-1)
    parser.add_argument('--direct_d', type=int, default=1)
    parser.add_argument('--multi_decode', type=int, default=5)
    parser.add_argument('--tree_decode', type=bool, default=False)
    parser.add_argument('--large', type=int, default=-1)
    parser.add_argument('--expand', type=bool, default=False)
    parser.add_argument('--l3b', type=int, default=0)
    parser.add_argument('--l2b', type=int,default=0)
    parser.add_argument('--output_path', type=str, default='/home/ytanaz/MODif/output',
                        help='Output directory path for saving tour results')
    args = parser.parse_args()
    return args


# ============================================================================
# Helper Functions for Output Path Management
# ============================================================================
def get_output_base_dir(args):
    """
    Get the base output directory path from arguments.

    Args:
        args: parsed arguments containing output_path

    Returns:
        str: Path to the base output directory
    """
    return args.output_path


def get_problem_info(np_points):
    """
    Extract problem size and hidden dimension from points.

    Args:
        np_points: numpy array of shape (n, 2)

    Returns:
        tuple: (problem_size, hidden_dim_str)
    """
    problem_size = np_points.shape[0]
    hidden_dim = getattr(args, 'hidden_dim', 128)
    hidden_dim_str = f'HD{hidden_dim}' if hidden_dim != 128 else ''
    return problem_size, hidden_dim_str


def get_output_subdir(args, problem_size, hidden_dim_str, mode_name):
    """
    Get the output subdirectory path for a specific mode.

    Args:
        args: parsed arguments
        problem_size: int, number of nodes
        hidden_dim_str: str, hidden dimension suffix
        mode_name: str, mode identifier (e.g., 'direct', 'tree', 'B2')

    Returns:
        str: Full path to output subdirectory
    """
    base_dir = get_output_base_dir(args)

    if hidden_dim_str:
        subdir_name = f'{problem_size}_{hidden_dim_str}'
    else:
        subdir_name = f'{problem_size}'

    mode_dir = {
        'direct': '1',
        'multi': 'multi',
        'tree': 't',
        'tree2': 't2',
        'B2': 'B2',
        'B3': 'B3',
        'mdif': 'mdif',
        'mt': 'mt',
        'mt2': 'mt2',
        'B2m': 'B2m',
        'B3m': 'B3m',
        'B2mt': 'B2mt',
        'B3mt2': 'B3mt2',
        'ls_1': 'ls_1',
        'ls_t': 'ls_t',
        'ls_t2': 'ls_t2',
        'B2_ls': 'B2_ls',
        'B3_ls': 'B3_ls',
        'ls_mdif': 'ls_mdif',
        'ls_mt': 'ls_mt',
        'ls_mt2': 'ls_mt2',
    }

    return os.path.join(base_dir, subdir_name, mode_dir.get(mode_name, mode_name))


def save_tours_file(tours, subdir, batch_idx, prefix='tours', is_2opt=False):
    """
    Save tour results to a file.

    Args:
        tours: list, tour results with mu values interleaved
        subdir: str, output subdirectory path
        batch_idx: int, batch index
        prefix: str, file name prefix
        is_2opt: bool, whether this is 2-opt refined results
    """
    os.makedirs(subdir, exist_ok=True)

    if is_2opt:
        filename = f'2_{prefix}_{batch_idx}.txt'
    else:
        filename = f'{prefix}_{batch_idx}.txt'

    filepath = os.path.join(subdir, filename)
    with open(filepath, 'w') as f:
        f.write('\n'.join(map(str, tours)))


def setup_output_directories(args, problem_size, hidden_dim_str):
    """
    Setup all output directories for different decoding modes.

    Args:
        args: parsed arguments
        problem_size: int, number of nodes
        hidden_dim_str: str, hidden dimension suffix

    Returns:
        dict: mapping from mode names to their output directories
    """
    directories = {}

    # Direct decoding
    directories['direct'] = get_output_subdir(args, problem_size, hidden_dim_str, 'direct')
    directories['ls_1'] = get_output_subdir(args, problem_size, hidden_dim_str, 'ls_1')

    # Tree decoding
    directories['tree'] = get_output_subdir(args, problem_size, hidden_dim_str, 'tree')
    directories['ls_t'] = get_output_subdir(args, problem_size, hidden_dim_str, 'ls_t')

    # B2 decoding
    directories['B2'] = get_output_subdir(args, problem_size, hidden_dim_str, 'B2')
    directories['B2_ls'] = get_output_subdir(args, problem_size, hidden_dim_str, 'B2_ls')

    # Multi-decode
    for k in range(getattr(args, 'multi_decode', 5)):
        directories[f'multi_{k}'] = get_output_subdir(args, problem_size, hidden_dim_str, f'multi_{k}')
        directories[f'ls_{k}'] = get_output_subdir(args, problem_size, hidden_dim_str, f'ls_{k}')

    # Create all directories
    for dir_path in directories.values():
        os.makedirs(dir_path, exist_ok=True)

    return directories


def main(args):
    epochs = args.num_epochs
    project_name = args.project_name

    if args.task == 'motsp':
        model_class = MOTSPModel
        saving_mode = 'min'
    else:
        raise NotImplementedError

    model = model_class(param_args=args)

    wandb_id = os.getenv("WANDB_RUN_ID") or wandb.util.generate_id()
    wandb_logger = WandbLogger(
        name=args.wandb_logger_name,
        project=project_name,
        entity=args.wandb_entity,
        save_dir=os.path.join(args.storage_path, f'models'),
        id=args.resume_id or wandb_id,
    )
    rank_zero_info(f"Logging to {wandb_logger.save_dir}/{wandb_logger.name}/{wandb_logger.version}")

    checkpoint_callback = ModelCheckpoint(
        monitor='val/solved_cost', mode=saving_mode,
        save_top_k=3, save_last=True,
        dirpath=os.path.join(wandb_logger.save_dir,
                             args.wandb_logger_name,
                             wandb_logger._id,
                             'checkpoints'),
    )
    lr_callback = LearningRateMonitor(logging_interval='step')

    # Create test output callback (only for testing)
    test_callback = TestOutputCallback(args) if args.do_test else None

    if args.do_test:
        selected_devices = [5]
    else:
        selected_devices = [0, 1, 2, 3, 4, 5]

    callbacks = [TQDMProgressBar(refresh_rate=20), checkpoint_callback, lr_callback]
    if test_callback:
        callbacks.append(test_callback)

    trainer = Trainer(
        accelerator="auto",
        devices=selected_devices,
        max_epochs=epochs,
        callbacks=callbacks,
        logger=wandb_logger,
        check_val_every_n_epoch=1,
        strategy=DDPStrategy(static_graph=True),
        precision=16 if args.fp16 else 32,
    )

    rank_zero_info(
        f"{'-' * 100}\n"
        f"{str(model.model)}\n"
        f"{'-' * 100}\n"
    )

    ckpt_path = args.ckpt_path

    if args.do_train:
        if args.resume_weight_only:
            model = model_class.load_from_checkpoint(ckpt_path, param_args=args)
            trainer.fit(model)
        else:
            trainer.fit(model, ckpt_path=ckpt_path)

        if args.do_test:
            trainer.test(ckpt_path=checkpoint_callback.best_model_path)

    elif args.do_test:
        trainer.validate(model, ckpt_path=ckpt_path)
        if not args.do_valid_only:
            trainer.test(model, ckpt_path=ckpt_path)
    trainer.logger.finalize("success")


if __name__ == '__main__':
    args = arg_parser()
    main(args)
