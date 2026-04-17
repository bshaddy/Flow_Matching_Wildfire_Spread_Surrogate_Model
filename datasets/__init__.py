import os
import torch
import torchvision.transforms as transforms
from datasets.wildfire_surrogate import wildfire_surrogate
from torch.utils.data import Subset
import numpy as np

def get_dataset(args, config):
    if config.data.dataset == 'wildfire_surrogate':
        if config.model.type == "sit":
            tran_transform = test_transform = transforms.Compose([transforms.Resize(config.data.image_size)])
        elif config.model.type == "ddpm":
            # pad image to make it divisible by 16
            pad_size = (16 - config.data.image_size % 16) % 16
            # first resize to image_size, then pad with -1 value
            test_transform = transforms.Compose([transforms.Resize(config.data.image_size),
                                                    transforms.Pad(pad_size // 2, fill=-1)])
            tran_transform = transforms.Compose([transforms.Resize(config.data.image_size),
                                                    transforms.Pad(pad_size // 2, fill=-1)])
        else:
            raise NotImplementedError(f"Model type {config.model.type} not implemented yet.")
        
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        training_data_path = os.path.join(base_dir, 'datasets', 'wildfire_surrogate_datasets', 'training_data.npy')
        testing_data_path = os.path.join(base_dir, 'datasets', 'wildfire_surrogate_datasets', 'testing_data.npy')

        dataset = wildfire_surrogate(training_data_path, transform = tran_transform)
        test_dataset = wildfire_surrogate(testing_data_path, transform = test_transform)
        if args.val_file is None:
            val_dataset = wildfire_surrogate(testing_data_path, transform = test_transform)
        else:
            val_dataset = wildfire_surrogate(args.val_file, transform = test_transform)

    return dataset, test_dataset, val_dataset
