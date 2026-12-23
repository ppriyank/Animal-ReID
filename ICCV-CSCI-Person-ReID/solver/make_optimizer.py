import torch


def make_optimizer(cfg, model, center_criterion):
    params = []
    # names the model asks to keep out of weight decay (e.g. cls/reg tokens, DinoV3_Parts.Parts)
    net = model.module if hasattr(model, 'module') else model
    skip_wd = set(net.no_weight_decay()) if hasattr(net, 'no_weight_decay') else set()
    # names the model updates itself, outside this optimizer (e.g. DinoV3_Parts.Parts_score)
    ignore = set(getattr(net, 'no_optimizer', set)())
    # per-parameter LR factors the model asks for (e.g. DinoV3_Parts_LoRA_Freeze.reid_part_scale), x the LR below
    lr_scale = dict(net.lr_scale()) if hasattr(net, 'lr_scale') else {}
    strip = lambda key: key[len('module.'):] if key.startswith('module.') else key
    named = [(key, strip(key), value) for key, value in model.named_parameters()
             if value.requires_grad and strip(key) not in ignore]
    n_no_wd = 0
    for key, name, value in named:
        lr = cfg.SOLVER.BASE_LR
        weight_decay = cfg.SOLVER.WEIGHT_DECAY
        if "bias" in key:
            lr = cfg.SOLVER.BASE_LR * cfg.SOLVER.BIAS_LR_FACTOR
            weight_decay = cfg.SOLVER.WEIGHT_DECAY_BIAS
        # no decay for no_weight_decay() names and 1-D params (norm weights, LayerScale gammas, biases)
        if name in skip_wd or value.ndim <= 1:
            weight_decay = 0.0
            n_no_wd += 1
        if cfg.SOLVER.LARGE_FC_LR:
            if "classifier" in key or "arcface" in key:
                lr = cfg.SOLVER.BASE_LR * 2
                print('Using two times learning rate for fc ')
        lr = lr * lr_scale.get(name, 1.0)

        params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]
    print(f'make_optimizer: {n_no_wd}/{len(params)} trainable tensors without weight decay '
          f'(no_weight_decay: {sorted(skip_wd)} + 1-D params); not optimized here (no_optimizer): {sorted(ignore)}'
          + (f'; LR factors (lr_scale): {lr_scale}' if lr_scale else ''))

    if cfg.SOLVER.OPTIMIZER_NAME == 'SGD':
        optimizer = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params, momentum=cfg.SOLVER.MOMENTUM)
    elif cfg.SOLVER.OPTIMIZER_NAME == 'AdamW':
        optimizer = torch.optim.AdamW(params, lr=cfg.SOLVER.BASE_LR, weight_decay=cfg.SOLVER.WEIGHT_DECAY)
    else:
        optimizer = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params)
    optimizer_center = torch.optim.SGD(center_criterion.parameters(), lr=cfg.SOLVER.CENTER_LR)

    return optimizer, optimizer_center
