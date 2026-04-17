import numpy as np
import glob
import tqdm
from losses.fm import flow_matching_loss

import torch.nn.functional as F
import logging
import torch
import os
from torchvision.utils import make_grid, save_image
from torch.utils.data import DataLoader
from models.SiT import SiT
from models.unet import UNetModel
from datasets import get_dataset #, data_transform, inverse_data_transform
from losses import get_optimizer, plot_log_loss, evaluate_snapshot_sampling_error
from models import euler_sampler, adaptive_sampler
from models.ema import EMAHelper
from PIL import Image
import h5py
import matplotlib.pyplot as plt
from scipy import ndimage

__all__ = ['SiTRunner']


def get_model(config):
    if config.data.dataset in ['wildfire_surrogate']:
        # model = SiT(config=config)
        if config.model.type == "sit":
            model = SiT(config=config)
        elif config.model.type == "ddpm":  
            model = UNetModel(config=config)
        else:
            raise NotImplementedError(f"Model type {config.model.type} not implemented yet.")
    else:
        raise NotImplementedError(f"Dataset {config.data.dataset} not implemented yet.")
    
    return model.to(config.device)

class SiTRunner():
    def __init__(self, args, config):
        self.args = args
        self.config = config
        args.log_sample_path = os.path.join(args.log_path, 'samples')
        os.makedirs(args.log_sample_path, exist_ok=True)

    def train(self):
        dataset, test_dataset, val_dataset = get_dataset(self.args, self.config)
        dataloader = DataLoader(dataset, batch_size=self.config.training.batch_size, shuffle=True,
                                num_workers=self.config.data.num_workers)
        
        if self.config.training.prior_to_posterior:
            x_0_loader = DataLoader(dataset, batch_size=self.config.training.batch_size, shuffle=True, num_workers=self.config.data.num_workers)
        
        temp_bs = test_dataset.__len__() 
        test_bs = self.config.training.batch_size if self.config.training.batch_size<temp_bs else temp_bs
        test_loader = DataLoader(test_dataset, batch_size=test_bs, shuffle=True,
                                 num_workers=self.config.data.num_workers, drop_last=True)
        
        test_iter = iter(test_loader)
        self.config.input_dim = self.config.data.image_size ** 2 * self.config.data.channels

        tb_logger = self.config.tb_logger

        velocity = get_model(self.config)
        if torch.cuda.device_count()>1:
            print(f"Using {torch.cuda.device_count()} GPUs!")
            velocity = torch.nn.DataParallel(velocity) # copy model onto available GPUs to train using multiple GPUs 
        optimizer = get_optimizer(self.config, velocity.parameters())

        control_X, control_Y = val_dataset.__getitem__(self.config.data.control_id)
        control_Y = control_Y.to(self.config.device)
        
        tb_logger.add_image('control', control_X.mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8).detach().cpu(), global_step=None)
        image_x = control_X.squeeze().detach().cpu().numpy()
        plt.imsave(os.path.join(self.args.log_path, 'conditioning_image.png'), image_x, cmap='viridis', vmin=-1, vmax=1)
        np.save(os.path.join(self.args.log_path, 'conditioning_image.npy'), control_X.detach().cpu().numpy())
        np.save(os.path.join(self.args.log_path, 'conditioning_label.npy'), control_Y.detach().cpu().numpy())
        
        start_epoch = 0
        step = 0

        if self.config.model.ema:
            ema_helper = EMAHelper(mu=self.config.model.ema_rate)
            ema_helper.register(velocity)

        if self.args.resume_training:
            states = torch.load(os.path.join(self.args.log_path, 'checkpoint.pth'))
            velocity.load_state_dict(states[0])
            ### Make sure we can resume with different eps
            states[1]['param_groups'][0]['eps'] = self.config.optim.eps
            optimizer.load_state_dict(states[1])
            start_epoch = states[2]
            step = states[3]
            if self.config.model.ema:
                ema_helper.load_state_dict(states[4])

        hook = test_hook = None
        def tb_hook():
            pass

        def test_tb_hook():
            pass

        loss_file_mode = 'a' if self.args.resume_training else 'w'
        train_loss_file = open(os.path.join(self.args.log_path, 'train_loss.txt'), loss_file_mode)
        test_loss_file = open(os.path.join(self.args.log_path, 'test_loss_ema.txt'), loss_file_mode)
        test_loss_file2 = open(os.path.join(self.args.log_path, 'test_loss.txt'), loss_file_mode)

        if self.args.resume_training:
            train_loss_file.write(f"****** Resuming training from epoch {start_epoch}, step {step} ******\n")
            test_loss_file.write(f"****** Resuming training from epoch {start_epoch}, step {step} ******\n")
            test_loss_file2.write(f"****** Resuming training from epoch {start_epoch}, step {step} ******\n")

        print("Check to see if loss files are open:")
        print(train_loss_file.closed)
        print(test_loss_file.closed)
        
        print("Creating test net for logging test loss...")
        test_net = get_model(self.config)  
        if torch.cuda.device_count()>1:
            test_net = torch.nn.DataParallel(test_net) # copy model for evaluating test loss onto available GPUs when using multiple GPUs for training
            
        for epoch in range(start_epoch, self.config.training.n_epochs):
            for i, (X, y) in enumerate(dataloader):
                velocity.train()
                step += 1

                X = X.to(self.config.device)
                y = y.to(self.config.device)

                t = torch.rand(X.shape[0], device=X.device)
                if self.config.training.prior_to_posterior:
                    # use get_item to get different x_0 for each sample in the batch
                    x_0_list = []
                    for idx in range(X.shape[0]):
                        x_0_sample, _ = x_0_loader.dataset.__getitem__(np.random.randint(0, len(x_0_loader.dataset)))
                        x_0_list.append(x_0_sample.unsqueeze(0))
                        
                    x_0 = torch.cat(x_0_list, dim=0).to(self.config.device)
                else:
                    x_0 = torch.randn_like(X).to(self.config.device)
                    
                loss = flow_matching_loss(velocity, x_0, X, y, t, use_MSE_loss=self.config.optim.use_MSE_loss)
                tb_logger.add_scalar('loss', loss, global_step=step)
                
                tb_hook()

                train_loss_file.write(f"step,{step},loss,{loss.item()}\n")

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                if self.config.model.ema:
                    ema_helper.update(velocity)

                if step >= self.config.training.n_iters:
                    return 0
                
                ## this part is done to calculate the test loss after every iteration
                if self.config.model.ema:
                    test_net.load_state_dict(ema_helper.shadow, strict=True)
                else:
                    test_net = velocity

                try:
                    test_X, test_Y = next(test_iter)  ### CHANGE: test_X, test_y = next(test_iter)
                except StopIteration:
                    test_iter = iter(test_loader)
                    test_X, test_Y = next(test_iter)     ### CHANGE: test_X, test_y = next(test_iter)

                test_X = test_X.to(self.config.device)
                test_Y = test_Y.to(self.config.device)
                with torch.no_grad():
                    test_net.eval()
                    if self.config.training.prior_to_posterior:
                        x_0_list = []
                        for idx in range(test_X.shape[0]):
                            x_0_sample, _ = x_0_loader.dataset.__getitem__(np.random.randint(0, len(x_0_loader.dataset)))
                            x_0_list.append(x_0_sample.unsqueeze(0))
                            
                        x_0_test = torch.cat(x_0_list, dim=0).to(self.config.device)
                    else:
                        x_0_test = torch.randn_like(test_X).to(self.config.device)
                    
                    t_test = torch.rand(test_X.shape[0], device=test_X.device)    
                    test_fm_loss_ema = flow_matching_loss(test_net, x_0_test, test_X, test_Y, t_test, use_MSE_loss=self.config.optim.use_MSE_loss)
                    test_loss_file.write(f"step,{step},loss,{test_fm_loss_ema.item()}\n")
                    tb_logger.add_scalar('test_loss_ema', test_fm_loss_ema, global_step=step)
                    test_tb_hook()
                    
                    test_fm_loss = flow_matching_loss(velocity, x_0_test, test_X, test_Y, t_test, use_MSE_loss=self.config.optim.use_MSE_loss)
                    test_loss_file2.write(f"step,{step},loss,{test_fm_loss.item()}\n")
                    tb_logger.add_scalar('test_loss', test_fm_loss, global_step=step)
                    test_tb_hook()

                    logging.info("step: {}, loss: {}, test_loss: {}, test_loss_ema: {}".format(step, loss.item(), test_fm_loss.item(), test_fm_loss_ema.item()))                    


                if step % self.config.training.snapshot_freq == 0:
                    states = [
                        velocity.state_dict(),
                        optimizer.state_dict(),
                        epoch,
                        step,
                    ]
                    if self.config.model.ema:
                        states.append(ema_helper.state_dict())

                    torch.save(states, os.path.join(self.args.log_path, 'checkpoint_{}.pth'.format(step)))
                    torch.save(states, os.path.join(self.args.log_path, 'checkpoint.pth'))
                    # plot_log_loss(os.path.join(self.args.log_path, 'stdout.txt'), save_path=os.path.join(self.args.log_path,"loss_plot_train.png"), test=False)
                    # plot_log_loss(os.path.join(self.args.log_path, 'stdout.txt'), save_path=os.path.join(self.args.log_path,"loss_plot_test.png"), test=True)

                    if self.config.training.snapshot_sampling:
                        if self.config.model.ema:
                            test_velocity = ema_helper.ema_copy(velocity)
                        else:
                            test_velocity = velocity

                        test_velocity.eval()
                        if self.config.training.prior_to_posterior:
                            init_samples_list = []
                            for idx in range(36):
                                x_0_sample, _ = x_0_loader.dataset.__getitem__(np.random.randint(0, len(x_0_loader.dataset)))
                                init_samples_list.append(x_0_sample.unsqueeze(0))
                            init_samples = torch.cat(init_samples_list, dim=0).to(self.config.device)
                        else:
                            init_samples = torch.randn(36, self.config.data.channels,
                                                    self.config.data.image_size, self.config.data.image_size,
                                                    device=self.config.device)
                            # if using ddpm model then pad the init_samples to be divisible by 16
                            if self.config.model.type == "ddpm":
                                pad_size = (16 - init_samples.shape[-1] % 16) % 16
                                init_samples = F.pad(init_samples, (pad_size // 2, pad_size - pad_size // 2, pad_size // 2, pad_size - pad_size // 2), value=-1)
                        
                        all_samples = adaptive_sampler(init_samples, control_Y, test_velocity, self.config.sampling.n_steps, final_only=True, verbose=True)
                        
                        if self.config.model.type == "ddpm":
                            # remove padding
                            pad_size = (16 - self.config.data.image_size % 16) % 16
                            if pad_size != 0:
                                all_samples = [sample[:, :, pad_size // 2: - (pad_size - pad_size // 2), pad_size // 2: - (pad_size - pad_size // 2)] for sample in all_samples]
                        
                        sample = all_samples[-1].view(all_samples[-1].shape[0], self.config.data.channels,
                                                    self.config.data.image_size,
                                                    self.config.data.image_size)

                        #sample = inverse_data_transform(self.config, sample)
                        tb_logger.add_scalar('Sample Minimum', sample.min(), global_step=step)
                        tb_logger.add_scalar('Sample Maximum', sample.max(), global_step=step)

                        image_grid = make_grid(sample[0:36], 6)
                        save_image(image_grid,
                                os.path.join(self.args.log_sample_path, 'image_grid_{}.png'.format(step)),
                                normalize=True,
                                value_range=(-1, 1))
                        torch.save(sample, os.path.join(self.args.log_sample_path, 'samples_{}.pth'.format(step)))
                        evaluate_snapshot_sampling_error(target=os.path.join(self.args.log_path, 'conditioning_image.npy'),samples_dir=self.args.log_sample_path)

                        image_grid_tb = make_grid(sample[0:36], 6, normalize=True, value_range=(0, 1))
                        image_grid_arr = image_grid_tb.mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8).detach().cpu()
                        tb_logger.add_image('samples', image_grid_arr, global_step=step)

                        ## Compute mean and std of samples and save them
                        sample_mean = torch.mean(sample, dim=0)
                        sample_std = torch.std(sample, dim=0)
                        #save_image(sample_mean, os.path.join(self.args.log_sample_path, 'sample_mean_{}.png'.format(step)))
                        #save_image(sample_std, os.path.join(self.args.log_sample_path, 'sample_std_{}.png'.format(step)))
                        
                        sample_mean = sample_mean.mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8).detach().cpu()
                        sample_std = sample_std.mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8).detach().cpu()
                        tb_logger.add_image('sample_mean', sample_mean, global_step=step)
                        tb_logger.add_image('sample_std', sample_std, global_step=step)
                        
                        del test_velocity
                        del all_samples

        train_loss_file.close()
        test_loss_file.close()
        test_loss_file2.close()

    def sample(self):
        if self.config.sampling.ckpt_id is None:
            states = torch.load(os.path.join(self.args.log_path, 'checkpoint.pth'), map_location=self.config.device)
        else:
            states = torch.load(os.path.join(self.args.log_path, f'checkpoint_{self.config.sampling.ckpt_id}.pth'),
                                map_location=self.config.device)

        raw_state_dict = states[0]     # model weights
        ema_state_dict = states[-1]    # ema weights

        # strip 'module.' for both
        raw_state_dict = {k.removeprefix("module."): v for k, v in raw_state_dict.items()}
        ema_state_dict = {k.removeprefix("module."): v for k, v in ema_state_dict.items()}

        velocity = get_model(self.config)

        velocity.load_state_dict(raw_state_dict, strict=True)

        if self.config.model.ema:
            ema_helper = EMAHelper(mu=self.config.model.ema_rate)
            ema_helper.register(velocity)
            ema_helper.load_state_dict(ema_state_dict)
            ema_helper.ema(velocity)

        velocity.eval()

        tx, txx, val_dataset = get_dataset(self.args, self.config)

        for samp in range(self.config.sampling.control_id):
            control_X, control_Y = val_dataset.__getitem__(samp)
            image_x = control_X.squeeze().detach().cpu().numpy()
            control_Y = control_Y.to(self.config.device)
            plt.imsave(os.path.join(self.args.image_folder, f'control_image_sample_{samp}.png'), image_x, cmap='gray')

            import time
            start_time = time.time()
            for j in tqdm.tqdm(range(self.config.sampling.sample_size//self.config.sampling.batch_size), 
                            total=self.config.sampling.sample_size//self.config.sampling.batch_size, desc="sampling posterior"):

                if self.config.training.prior_to_posterior:
                    init_samples_list = []
                    for idx in range(self.config.sampling.batch_size):
                        x_0_sample, _ = txx.__getitem__(np.random.randint(0, len(txx)))              # for most problems use val_dataset for source distribution for p2p, but for experimental data for tumor spheroid have to use test dataset for source distribution
                        init_samples_list.append(x_0_sample.unsqueeze(0))
                    init_samples = torch.cat(init_samples_list, dim=0).to(self.config.device)
                else:
                    init_samples = torch.randn(self.config.sampling.batch_size, self.config.data.channels, image_x.shape[-2], image_x.shape[-1], device=self.config.device)
                    # if using ddpm model then pad the init_samples to be divisible by 16
                    if self.config.model.type == "ddpm":
                        pad_size = (16 - init_samples.shape[-1] % 16) % 16
                        init_samples = F.pad(init_samples, (pad_size // 2, pad_size - pad_size // 2, pad_size // 2, pad_size - pad_size // 2), value=-1)
                
                all_samples = adaptive_sampler(init_samples, control_Y, velocity, self.config.sampling.n_steps, final_only=self.config.sampling.final_only, verbose=True)
                
                if not self.config.sampling.final_only:
                    for i, sample in tqdm.tqdm(enumerate(all_samples), total=len(all_samples),
                                                desc="saving image samples"):
                        
                        if self.config.model.type == "ddpm":
                            # remove padding
                            pad_size = (16 - self.config.data.image_size % 16) % 16
                            if pad_size != 0:
                                sample = sample[:, :, pad_size // 2: - (pad_size - pad_size // 2), pad_size // 2: - (pad_size - pad_size // 2)]
                        
                        sample = sample.view(sample.shape[0], self.config.data.channels,
                                                self.config.data.image_size,
                                                self.config.data.image_size)

                        #sample = inverse_data_transform(self.config, sample)

                        image_grid = make_grid(sample, int(np.sqrt(self.config.sampling.batch_size)))
                        save_image(image_grid, 
                                   os.path.join(self.args.image_folder, 'image_grid_sample_{}_{}_{}.png'.format(samp, i, j)),
                                   normalize=True,
                                   value_range=(-1, 1))
                        torch.save(sample, os.path.join(self.args.image_folder, 'samples_sample_{}_{}_{}.pth'.format(samp, i, j)))
                else:
                    sample = all_samples[-1].view(all_samples[-1].shape[0], self.config.data.channels,
                                                    #self.config.data.image_size, #self.config.data.image_size  ### NOTE: THIS WAS THE ORIGINAL, CHANGED ON 05/09/2024 TO ACCOMODATE FOR RECTANGULAR IMAGES
                                                    image_x.shape[-2], image_x.shape[-1])
                    if self.config.model.type == "ddpm":
                        # remove padding
                        pad_size = (16 - self.config.data.image_size % 16) % 16
                        if pad_size != 0:
                            sample = sample[:, :, pad_size // 2: - (pad_size - pad_size // 2), pad_size // 2: - (pad_size - pad_size // 2)]
                    
                    #sample = inverse_data_transform(self.config, sample)

                    image_grid = make_grid(sample, int(np.sqrt(self.config.sampling.batch_size)))
                    save_image(image_grid, 
                               os.path.join(self.args.image_folder,'image_grid_sample_{}_{}_{}.png'.format(samp, self.config.sampling.ckpt_id, j)),
                               normalize=True,
                               value_range=(-1, 1))
                    torch.save(sample, os.path.join(self.args.image_folder,
                                                    'samples_sample_{}_{}_{}.pth'.format(samp, self.config.sampling.ckpt_id, j)))
            
            end_time = time.time()
            print(f'Sample {samp} sampling time: {start_time - end_time}')

    def sample_recursive(self):
        if self.config.sampling.ckpt_id is None:
            states = torch.load(os.path.join(self.args.log_path, 'checkpoint.pth'), map_location=self.config.device)
        else:
            states = torch.load(os.path.join(self.args.log_path, f'checkpoint_{self.config.sampling.ckpt_id}.pth'),
                                map_location=self.config.device)

        raw_state_dict = states[0]     # model weights
        ema_state_dict = states[-1]    # ema weights

        # strip 'module.' for both
        raw_state_dict = {k.removeprefix("module."): v for k, v in raw_state_dict.items()}
        ema_state_dict = {k.removeprefix("module."): v for k, v in ema_state_dict.items()}

        velocity = get_model(self.config)

        velocity.load_state_dict(raw_state_dict, strict=True)

        if self.config.model.ema:
            ema_helper = EMAHelper(mu=self.config.model.ema_rate)
            ema_helper.register(velocity)
            ema_helper.load_state_dict(ema_state_dict)
            ema_helper.ema(velocity)

        velocity.eval()

        tx, txx, val_dataset = get_dataset(self.args, self.config)

        for t_step in range(self.config.sampling.control_id):
            control_X, control_Y = val_dataset.__getitem__(t_step)
            image_x = control_X.squeeze().detach().cpu().numpy()
            control_Y = control_Y.to(self.config.device)
            plt.imsave(os.path.join(self.args.image_folder, f'control_image_t_step_{t_step+1}.png'), image_x, cmap='gray')

            import time
            start_time = time.time()
            for j in tqdm.tqdm(range(self.config.sampling.sample_size//self.config.sampling.batch_size), 
                            total=self.config.sampling.sample_size//self.config.sampling.batch_size, desc="sampling posterior"):

                if self.config.training.prior_to_posterior:
                    init_samples_list = []
                    for idx in range(self.config.sampling.batch_size):
                        x_0_sample, _ = val_dataset.__getitem__(np.random.randint(0, len(val_dataset)))
                        init_samples_list.append(x_0_sample.unsqueeze(0))
                    init_samples = torch.cat(init_samples_list, dim=0).to(self.config.device)
                else:
                    init_samples = torch.randn(self.config.sampling.batch_size, self.config.data.channels, image_x.shape[-2], image_x.shape[-1], device=self.config.device)
                    # if using ddpm model then pad the init_samples to be divisible by 16
                    if self.config.model.type == "ddpm":
                        pad_size = (16 - init_samples.shape[-1] % 16) % 16
                        init_samples = F.pad(init_samples, (pad_size // 2, pad_size - pad_size // 2, pad_size // 2, pad_size - pad_size // 2), value=-1)
                
                control_Y = control_Y.expand(init_samples.shape[0], -1, -1, -1).clone()
                if t_step >= 1:
                    # sample_burned_area = sample.clone()
                    # sample_burned_area[sample_burned_area < (1 - 0.03*2)] = -1
                    # sample_burned_area[sample_burned_area != -1] = 1
                    # control_Y[:,:1,:,:] = sample_burned_area

                    sample_burned_area = sample.clone()
                    sample_burned_area[sample_burned_area < (1 - 0.03*2)] = -1
                    sample_burned_area[sample_burned_area != -1] = 1
                    for k in range(len(sample_burned_area)):
                        samp = sample_burned_area[k,0,:,:]
                        labeled, _ = ndimage.label(samp == -1, structure=np.ones((3,3)))
                        result_np = np.where(labeled == np.argmax(ndimage.sum(samp==-1, labeled, range(1, labeled.max()+1))) + 1, -1, 1)
                        result = torch.from_numpy(result_np).to(control_Y)
                        control_Y[k,0,:,:] = result

                all_samples = adaptive_sampler(init_samples, control_Y, velocity, self.config.sampling.n_steps, final_only=self.config.sampling.final_only, verbose=True)
                
                if not self.config.sampling.final_only:
                    for i, sample in tqdm.tqdm(enumerate(all_samples), total=len(all_samples),
                                                desc="saving image samples"):
                        
                        if self.config.model.type == "ddpm":
                            # remove padding
                            pad_size = (16 - self.config.data.image_size % 16) % 16
                            if pad_size != 0:
                                sample = sample[:, :, pad_size // 2: - (pad_size - pad_size // 2), pad_size // 2: - (pad_size - pad_size // 2)]
                        
                        sample = sample.view(sample.shape[0], self.config.data.channels,
                                                self.config.data.image_size,
                                                self.config.data.image_size)

                        #sample = inverse_data_transform(self.config, sample)

                        image_grid = make_grid(sample, int(np.sqrt(self.config.sampling.batch_size)))
                        save_image(image_grid, 
                                   os.path.join(self.args.image_folder, 'image_grid_t_step_{}_{}_{}.png'.format(t_step+1, i, j)),
                                   normalize=True,
                                   value_range=(-1, 1))
                        torch.save(sample, os.path.join(self.args.image_folder, 'samples_t_step_{}_{}_{}.pth'.format(t_step+1, i, j)))
                    torch.save(control_Y[:,0,:,:], os.path.join(self.args.image_folder,
                                                    'input_area_t_step_{}_{}_{}.pth'.format(t_step+1, self.config.sampling.ckpt_id, j)))
                else:
                    sample = all_samples[-1].view(all_samples[-1].shape[0], self.config.data.channels,
                                                    #self.config.data.image_size, #self.config.data.image_size  ### NOTE: THIS WAS THE ORIGINAL, CHANGED ON 05/09/2024 TO ACCOMODATE FOR RECTANGULAR IMAGES
                                                    image_x.shape[-2], image_x.shape[-1])
                    if self.config.model.type == "ddpm":
                        # remove padding
                        pad_size = (16 - self.config.data.image_size % 16) % 16
                        if pad_size != 0:
                            sample = sample[:, :, pad_size // 2: - (pad_size - pad_size // 2), pad_size // 2: - (pad_size - pad_size // 2)]
                    
                    #sample = inverse_data_transform(self.config, sample)

                    image_grid = make_grid(sample, int(np.sqrt(self.config.sampling.batch_size)))
                    save_image(image_grid, 
                               os.path.join(self.args.image_folder,'image_grid_t_step_{}_{}_{}.png'.format(t_step+1, self.config.sampling.ckpt_id, j)),
                               normalize=True,
                               value_range=(-1, 1))
                    torch.save(sample, os.path.join(self.args.image_folder,
                                                    'samples_t_step_{}_{}_{}.pth'.format(t_step+1, self.config.sampling.ckpt_id, j)))
                    torch.save(control_Y[:,0,:,:], os.path.join(self.args.image_folder,
                                                    'input_area_t_step_{}_{}_{}.pth'.format(t_step+1, self.config.sampling.ckpt_id, j)))
            
            end_time = time.time()
            print(f'Time step {t_step+1} sampling time: {start_time - end_time}')

