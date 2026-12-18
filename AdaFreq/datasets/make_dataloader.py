import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader

from .bases import ImageDataset, ImageDataset_Crop
from timm.data.random_erasing import RandomErasing
from .sampler import RandomIdentitySampler
from .dukemtmcreid import DukeMTMCreID
from .market1501 import Market1501
from .msmt17 import MSMT17
from .sampler_ddp import RandomIdentitySampler_DDP
import torch.distributed as dist
from .occ_duke import OCC_DukeMTMCreID
from .vehicleid import VehicleID
from .ATRW import ATRW
from .seal import seal
from .elephant import elephant
from .whale import whale
from .pig import pig
from datasets.Animals_ReID import * 

__factory = {
    'market1501': Market1501,
    'dukemtmc': DukeMTMCreID,
    'msmt17': MSMT17,
    'occ_duke': OCC_DukeMTMCreID,
    'VehicleID': VehicleID,
    'ATRW': ATRW,
    'seal': seal,
    'elephant': elephant,
    'whale': whale,
    'pig': pig,


    'iPanda-50': iPanda_50,
    'Amur-Tigers': Amur_Tigers,
    'GZCD': GZCD, 
    'SealID_full': SealID_full, 
    'Shark-Whale': Shark_Whale,
    'Pigeons': Pigeons,
    'Dog': Petface_Dog, 
    'ELPephants': ELPephants, 
}



def train_collate_fn(batch):
    """
    # collate_fn这个函数的输入就是一个list，list的长度是一个batch size，list中的每个元素都是__getitem__得到的结果
    """
    imgs, pids, camids, viewids , _ = zip(*batch)
    pids = torch.tensor(pids, dtype=torch.int64)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    camids = torch.tensor(camids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, camids, viewids,

def val_collate_fn(batch):
    imgs, pids, camids, viewids, img_paths = zip(*batch)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    camids_batch = torch.tensor(camids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, camids, camids_batch, viewids, img_paths

def make_dataloader(cfg):
    # AdaFreq paper (Impl. details): "random rotations of 15 degrees, random adjustments to brightness and
    # contrast with a 50% probability each, and padding of 10 pixels" -> INPUT.RO_DEGREE / BRIGHT_PROB /
    # CONTRAST_PROB in the config. Jitter strength is not given in the paper; 0.2 is used.
    if cfg.ANIMAL_MODE:
        paper_aug = [
            T.RandomRotation(cfg.INPUT.RO_DEGREE),
            T.RandomApply([T.ColorJitter(brightness=0.2)], p=cfg.INPUT.BRIGHT_PROB),
            T.RandomApply([T.ColorJitter(contrast=0.2)], p=cfg.INPUT.CONTRAST_PROB),
        ]
    else:
        paper_aug = []

    train_transforms = T.Compose([
            T.Resize(cfg.INPUT.SIZE_TRAIN, interpolation=3),
            *paper_aug,
            T.RandomHorizontalFlip(p=cfg.INPUT.PROB),
            T.Pad(cfg.INPUT.PADDING),
            T.RandomCrop(cfg.INPUT.SIZE_TRAIN),
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
            RandomErasing(probability=cfg.INPUT.RE_PROB, mode='pixel', max_count=1, device='cpu'),
        ])

    val_transforms = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TEST),
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD)
    ])

    num_workers = cfg.DATALOADER.NUM_WORKERS

    dataset = __factory[cfg.DATASETS.NAMES](root=cfg.DATASETS.ROOT_DIR, test_mode=cfg.TEST_MODE)

    if cfg.DATASETS.NAMES == 'GZCD' or cfg.INPUT.TIGHT_CROP:
        IMAGE_DATASET = ImageDataset_Crop
    elif cfg.ANIMAL_MODE:
        IMAGE_DATASET = ImageDataset 

    if cfg.ANIMAL_MODE:
        train_set = IMAGE_DATASET(dataset.train, train_transforms)
        train_set_normal = IMAGE_DATASET(dataset.train, val_transforms)
    else:
        train_set = ImageDataset(dataset.train, train_transforms)
        train_set_normal = ImageDataset(dataset.train, val_transforms)


    num_classes = dataset.num_train_pids
    cam_num = dataset.num_train_cams
    view_num = dataset.num_train_vids

    if 'triplet' in cfg.DATALOADER.SAMPLER:
        if cfg.MODEL.DIST_TRAIN:
            print('DIST_TRAIN START')
            mini_batch_size = cfg.SOLVER.IMS_PER_BATCH // dist.get_world_size()
            data_sampler = RandomIdentitySampler_DDP(dataset.train, cfg.SOLVER.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE)
            batch_sampler = torch.utils.data.sampler.BatchSampler(data_sampler, mini_batch_size, True)
            train_loader = torch.utils.data.DataLoader(
                train_set,
                num_workers=num_workers,
                batch_sampler=batch_sampler,
                collate_fn=train_collate_fn,
                pin_memory=True,
            )
        else:
            train_loader = DataLoader(
                train_set, batch_size=cfg.SOLVER.IMS_PER_BATCH,
                sampler=RandomIdentitySampler(dataset.train, cfg.SOLVER.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE),
                num_workers=num_workers, collate_fn=train_collate_fn
            )
    elif cfg.DATALOADER.SAMPLER == 'softmax':
        print('using softmax sampler')
        train_loader = DataLoader(
            train_set, batch_size=cfg.SOLVER.IMS_PER_BATCH, shuffle=True, num_workers=num_workers,
            collate_fn=train_collate_fn
        )
    else:
        print('unsupported sampler! expected softmax or triplet but got {}'.format(cfg.SAMPLER))


    if cfg.ANIMAL_MODE:
        val_set = IMAGE_DATASET(dataset.test, val_transforms)
    else:
        val_set = ImageDataset(dataset.query + dataset.gallery, val_transforms)

    val_loader = DataLoader(
        val_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
        collate_fn=val_collate_fn
    )
    train_loader_normal = DataLoader(
        train_set_normal, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
        collate_fn=val_collate_fn
    )

    if cfg.ANIMAL_MODE:
        return train_loader, train_loader_normal, val_loader, len(dataset.test), num_classes, cam_num, view_num
    else:
        return train_loader, train_loader_normal, val_loader, len(dataset.query), num_classes, cam_num, view_num

