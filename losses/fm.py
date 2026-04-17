import torch

def interpolant(x_0, x_1, t):
    t = t.view(-1, 1, 1, 1)
    return t * (x_1 - x_0) + x_0
 
def dot_interpolant_t(x_0, x_1, t): 
    return x_1 - x_0

def flow_matching_loss(velocitynet, x_0, x_1, y, t, hook=None, use_MSE_loss=True):
    '''
    Inputs:
        loss_function: MSE loss function defined in si_runner.py; used if use_MSE_loss=True
        velocitynet: velocity network
        x_1: samples from the true data distribution
        prior_to_posterior: whether the latent distribution is the prior or not
        hook: a function that takes the loss and labels as inputs
        use_MSE_loss: whether to use MSE loss, as opposed to the L2^2 loss defined here

    Outputs:
        loss: the loss for training the velocity network

    '''
    x_t = interpolant(x_0, x_1, t)
    target = dot_interpolant_t(x_0, x_1, t)
    pred = velocitynet(torch.cat((x_t, y), dim=1), t)
    target = target.view(target.shape[0], -1)
    pred = pred.view(pred.shape[0], -1)
    if use_MSE_loss:
        loss = 1 / 2. * ((pred - target) ** 2).sum(dim=-1)
    else:
        loss = 1 / 2. * ((pred - target) ** 2).sum(dim=-1) ** 2
    loss = loss.mean(dim=0)
    if hook is not None:
        hook(loss, None)

    return loss