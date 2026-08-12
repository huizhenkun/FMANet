def step_lr(ep):
    if ep<25:
        lr = 0.01
    elif ep<50:
        lr = 0.005
    elif ep<75:
        lr = 0.001
    elif ep<100:
        lr = 0.0005
    else:
        lr = 0.0001
    return lr

def exp_lr_scheduler(optimizer, epoch, init_lr=0.001, lr_decay_epoch=7):
    """Decay learning rate by a factor of 0.1 every lr_decay_epoch epochs."""
    lr = init_lr * (0.1**(epoch // lr_decay_epoch))

    if epoch % lr_decay_epoch == 0:
        print('LR is set to {}'.format(lr))

    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    return optimizer