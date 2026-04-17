import torch.optim as optim

import matplotlib.pyplot as plt
import re
import os
import glob
import numpy as np
import torch


def get_optimizer(config, parameters):
    if config.optim.optimizer == 'Adam':
        return optim.Adam(parameters, lr=config.optim.lr, weight_decay=config.optim.weight_decay,
                          betas=(config.optim.beta1, 0.999), amsgrad=config.optim.amsgrad,
                          eps=config.optim.eps)
    elif config.optim.optimizer == 'RMSProp':
        return optim.RMSprop(parameters, lr=config.optim.lr, weight_decay=config.optim.weight_decay)
    elif config.optim.optimizer == 'SGD':
        return optim.SGD(parameters, lr=config.optim.lr, momentum=0.9)
    elif config.optim.optimizer == 'AdamW':
        return optim.AdamW(parameters, lr=config.optim.lr, weight_decay=config.optim.weight_decay,
                           betas=(config.optim.beta1, 0.999), amsgrad=config.optim.amsgrad,
                           eps=config.optim.eps)
    else:
        raise NotImplementedError('Optimizer {} not understood.'.format(config.optim.optimizer))
    

def plot_log_loss(log_path, save_path, test=False):
    """
    Parse training log file and plot regression loss vs step.

    Args:
        log_path (str): Path to the log file.
        save_path (str): Saves the plots to this path.
        test (Boolean): Whether plotting testing or training loss.
    """
    if not os.path.exists(log_path):
        raise FileNotFoundError(f"Log file not found in {log_path}")

    steps, losses = [], []
    if test:
        pattern = re.compile(r"step:\s*(\d+),\s*test_loss:\s*([\d\.eE+-]+)")
    else: 
        pattern = re.compile(r"step:\s*(\d+),\s*loss:\s*([\d\.eE+-]+)")

    # Read and extract step/loss values
    with open(log_path, "r") as f:
        for line in f:
            match = pattern.search(line)
            if match:
                steps.append(int(match.group(1)))
                losses.append(float(match.group(2)))

    if not steps:
        print("No 'step' and 'loss' entries found in the log.")
        return

    steps = np.array(steps)
    losses = np.array(losses)

    # Plot loss curve
    plt.figure(figsize=(8, 5))
    plt.semilogy(steps, losses)

    plt.xlabel('Step')
    plt.ylabel('Loss')
    plt.title(f"{'Testing' if test else 'Training'} Loss")
    plt.grid(True, which="both", ls="--", lw=0.5)
    plt.tight_layout()

    # Save or show plot
    plt.savefig(save_path, dpi=300)
    print(f"Plot saved to: {save_path}")
    plt.close()


def evaluate_snapshot_sampling_error(target,samples_dir):
    target = np.squeeze(np.load(target))

    sample_files = sorted(
        glob.glob(f"{samples_dir}/samples_*.pth"),
        key=lambda x: int(x.rsplit("_", 1)[1].rsplit(".", 1)[0])
        )
    num_chkpts = len(sample_files)

    mean_fro_norms = []
    chkpts = []
    for chkpt in range(num_chkpts):
        chkpt_num = sample_files[chkpt].rsplit("_", 1)[1].rsplit(".", 1)[0]
        chkpts.append(chkpt_num)
        
        samples = np.squeeze(torch.load(sample_files[chkpt]).numpy())

        fro_norms = []
        for samp in range(samples.shape[0]):
            fro_norm = np.linalg.norm(target-samples[samp,:,:])
            fro_norms.append(fro_norm)

        mean_fro_norm = np.mean(fro_norms)
        mean_fro_norms.append(mean_fro_norm)

    # Plot mismatch loss curve
    plt.figure(figsize=(8, 5))
    plt.plot(chkpts, mean_fro_norms, '.-')

    plt.xlabel('Checkpoint')
    plt.ylabel('Mismatch Loss')
    plt.title('Sample Mismatch Loss')
    plt.grid(True, which="both", ls="--", lw=0.5)
    plt.tight_layout()

    # Save or show plot
    plt.savefig(f"{samples_dir}/mismatch_loss.png", dpi=300)
    print(f"Plot saved to: {samples_dir}/mismatch_loss.png")
    plt.close()