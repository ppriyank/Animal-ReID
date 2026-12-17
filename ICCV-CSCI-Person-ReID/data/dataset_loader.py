import torch
import torch.nn.functional as F
import functools
import copy
import os.path as osp
import os 
import json
import math
from scipy.special import erf
from PIL import Image
from torch.utils.data import Dataset
import numpy as np
import random 
from tools.utils import load_pickle
from torchvision.utils import save_image 
import pandas as pd 
from einops import rearrange
from functools import partial 
from data.rgbuc import RGBuvHistBlock, RGBuvHistBlock_Original
from data.img_transforms import UnNormalize
import data.img_transforms as T
from tools.utils import normalize, colorname_to_rgb, create_low_res, create_blur_motion, create_g_blur, overlay_heatmap

try:
    from mmcv.fileio import FileClient
except:
    from mmengine.fileio import FileClient
try:
    from mmcv.runner.utils import set_random_seed
except:
    from mmengine.runner import set_random_seed

io_backend='disk'
file_client=None
try:
    import decord
    import io 
    file_client = FileClient(io_backend)
except:
    print("Decod / file_client  failed, likely multi node code")

import cv2
import importlib.util


def _load_viz_body_parts_utils():
    """<repo>/Datasets/Animal_Parts/VIZ_BODY_PARTS/utils.py, the shape -> Gaussian blob code shared with the part
    visualisations (loaded by path: its name would clash with tools/utils)."""
    repo = "/".join(osp.realpath(__file__).split("/")[:-3])
    path = osp.join(repo, "Datasets", "Animal_Parts", "VIZ_BODY_PARTS", "utils.py")
    spec = importlib.util.spec_from_file_location("viz_body_parts_utils", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


viz_parts = _load_viz_body_parts_utils()
_ADAPTIVE_SIGMA = None  # Datasets/Animal_Parts/adaptive_sigma.py, loaded by ImageDataset_Parts.adaptive_sigmas


def set_seed(seed):
    """Seed the RNGs the transforms draw from (python random: RandomCroping / RandomErasing;
    torch: torchvision RandomHorizontalFlip), so two calls replay the same augmentation."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def video_without_img_paths(video_path, num_threads=1):
    file_obj = io.BytesIO(file_client.get(video_path))
    container = decord.VideoReader(file_obj, num_threads=num_threads)
    return container

def read_image(img_path, grey_scale=None ):
    """Keep reading image until succeed.
    This can avoid IOError incurred by heavy IO process."""
    got_img = False
    if not osp.exists(img_path):
        raise IOError("{} does not exist".format(img_path))
    while not got_img:
        try:
            img = Image.open(img_path).convert('RGB')
            got_img = True
        except IOError:
            print("IOError incurred when reading '{}'. Will redo. Don't worry. Just chill.".format(img_path))
            pass
    if grey_scale:
        img = img.convert('L').convert(mode='RGB')
        # img.save("temp.png")
    return img


class ImageDataset(Dataset):
    """Image Person ReID Dataset"""
    def __init__(self, dataset, aux_info=False, transform=None, train=None, Debug=None, return_index=None, datatset_name=None, grey_scale=None, **kwargs ):
        self.dataset = dataset
        self.transform = transform
        self.aux_info = aux_info
        self.train = train
        self.Debug = Debug
        self.return_index = return_index
        self.datatset_name = datatset_name
        self.grey_scale = grey_scale
        if self.dataset and len(self.dataset):self.__getitem__(0)
        

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img_path, pid, camid, clothes_id,aux_info = self.dataset[index]
        img = read_image(img_path, self.grey_scale)
        cloth_id_batch = torch.tensor(clothes_id, dtype=torch.int64)
        if self.transform is not None:
            img = self.transform(img)
        if type(aux_info) is np.ndarray:
            select_index = np.random.randint(aux_info.shape[0])
            if self.return_index:
                return img, pid,camid, clothes_id,cloth_id_batch, aux_info[select_index,:], index
            return img, pid,camid, clothes_id,cloth_id_batch, aux_info[select_index,:]
        else:
            if self.return_index:
                return img, pid,camid, clothes_id,cloth_id_batch, np.asarray(aux_info).astype(np.float64), index
            return img, pid,camid, clothes_id,cloth_id_batch, np.asarray(aux_info).astype(np.float64)
        
class ImageDataset_Crop(ImageDataset):
    def __init__(self, padding=5, **kwargs ):
        self.padding = padding
        super().__init__(**kwargs)

    def __getitem__(self, index):
        img_path, pid, camid, clothes_id, box = self.dataset[index]
        img = read_image(img_path, self.grey_scale)
        # img.save("temp.png")
        cloth_id_batch = torch.tensor(clothes_id, dtype=torch.int64)
        
        x,y,w,h = box
        img = img.crop((x - self.padding, y - self.padding, x + w + self.padding, y + h + self.padding))
        # img.save("temp-2.png")

        if self.transform is not None:
            img = self.transform(img)

        if self.return_index:
            return img, pid,camid, clothes_id,cloth_id_batch, np.asarray([0.0]), index
        return img, pid,camid, clothes_id,cloth_id_batch, np.asarray([0.0])
    
        
class Video_as_Image(ImageDataset):
    def train_loader(self, index):
        img_path, pid, camid, clothes_id,aux_info = self.dataset[index]

        img_path = random.choice(img_path)
        img = read_image(img_path)
        img = self.transform(img)
        cloth_id_batch = torch.tensor(clothes_id, dtype=torch.int64) 
        return img, pid,camid, clothes_id,cloth_id_batch, np.asarray(aux_info).astype(np.float64)

    def test_loader(self, index):
        img_path, pid, camid, clothes_id,aux_info = self.dataset[index]
        img_path = img_path[len(img_path) // 2]
        img = read_image(img_path)
        # img.save("temp.png")
        img = self.transform(img)
        # save_image (img , "temp.png")
        cloth_id_batch = torch.tensor(clothes_id, dtype=torch.int64) 
        if self.return_index:
            return img, pid,camid, clothes_id,cloth_id_batch, np.asarray(aux_info).astype(np.float64), index
        return img, pid,camid, clothes_id,cloth_id_batch, np.asarray(aux_info).astype(np.float64)

    def __getitem__(self, index):
        if self.train:
            return self.train_loader(index)    
        else:    
            return self.test_loader(index)    

class Video_as_Image_fixes(Video_as_Image):
    def __init__(self, color_adv=None, transform=None, train=None, datatset_name=None, need_fixing=None, color_profile=None, **kwargs):
        self.fix_loader = None 
        self.return_colors = None
        self.datatset_name = datatset_name
        self.need_fixing = need_fixing
        
        self.aug_setup(color_adv, train, transform, color_profile=color_profile)

        if "prcc" in datatset_name:
            self.indentifier_fn = self.prcc_indentifier
        else:
            self.indentifier_fn = self.simple_identifier

        super().__init__( transform=transform, train=train, datatset_name=datatset_name, **kwargs)

    def simple_identifier(self, img_path):
        indentifier = img_path.split("/")[-1][:-4]
        return indentifier

    def prcc_indentifier(self, img):
        id, image_name = img.split("/")[-2:]
        identifier = id + "_" + image_name[:-4]
        return identifier 
        # identifier = f"{session}_{folder}_{image_name[:-4]}.png"
            
    def aug_setup(self, color_adv, train, transform, color_profile=None):
        assert color_adv and color_profile is not None 
    
        self.return_colors = True 
        # self.fix_loader = self.w_color2
        if color_profile in [3, 42, 21, 16, 13, 9, 12, 35, 47, 5, 14, 44, 43, 39, 38, 34, 18, 17, 2, 18]:
            self.fix_loader, fn_str = self.w_color, "w_color"
        elif color_profile in [24, 25, 40, 41, 49, 23, 32, 28, 48, 29, 27, 26]:
            self.fix_loader, fn_str = self.w_color3, "w_color3"
        elif color_profile in [50, 51, 52, 53, 54, 55, 56, 57]:
            self.fix_loader, fn_str = self.w_color2, "w_color2"

        if color_profile in [3, 42, 24, 25, 40, 41, 49, 23, 32, 48, 34, 18, 17, 2]:
            self.mode, self.p = "norm", -1
        elif color_profile in [21, 5, 38, 27, 26, 50, 51, 52, 53]:
            self.mode, self.p = "l2", 2
        elif color_profile in [16, 13, 9, 12, 35, 47, 28, 14, 44, 43, 39, 29, 54, 55, 56, 57]:
            self.mode, self.p = "l1", 1
        
        if color_profile in [3, 42, 25, 21, 9, 35, 28, 43, 38, 34, 18, 54, 50, ]:
            self.wt = 10
        elif color_profile in [24, 40, 41, 49, 23, 16, 12, 47, 48, 39, 29, 27, 2, 55, 51]:
            self.wt = 1000
        elif color_profile in [32, 13, 44, 17, 56, 52]:
            self.wt = 1
        elif color_profile in [5, 14, 26, 57, 53]:
            self.wt = 100
        
        if color_profile in [3, 25, 24, 23, 32, 21, 16, 13, 9, 12, 28, 5, 14, 29, 27, 26, 18, 17, 2, 50, 51, 52, 53, 54, 55, 56, 57]:
            dim = 32
        elif color_profile in [42, 49, 47, 48, 44, 43]:
            dim = 64
        elif color_profile in [40, 41, 35, 39, 38, 34]:
            dim = 16

        if color_profile in [3, 42, 24, 25, 40, 9, 12, 35, 47, 28, 5, 48, 43, 39, 34, 29, 27, 26, 2]:
            sigma, sigma_fn = True , "0.001"
        elif color_profile in [41, 49, 23, 32, 21, 16, 13, 14, 44, 38, 18, 17, 50, 51, 52, 53, 54, 55, 56, 57]:
            sigma, sigma_fn = False , "N/A"

        

        if sigma == True:
            self.histblock = RGBuvHistBlock(insz=224, h=dim,  intensity_scale=False,  method='inverse-quadratic', device='cpu', sigma=0.001)
            print(f"RGBuvHistBlock(insz=224, h={dim},  intensity_scale=False,  method='inverse-quadratic', device='cpu', sigma=0.001)")
        elif color_profile in [50, 51, 52, 53, 54, 55, 56, 57]:
            self.histblock = None 
            print(f"RGB Histogram h={dim})")
        else:
            self.histblock = RGBuvHistBlock(insz=224, h=dim,  intensity_scale=False,  method='inverse-quadratic', device='cpu')
            print(f"RGBuvHistBlock(insz=224, h={dim},  intensity_scale=False,  method='inverse-quadratic', device='cpu')")

    
        print(f"{self.mode}:{self.p}, {self.wt}, {fn_str}, {sigma_fn}")
        # self.histblock = RGBuvHistBlock_Original(insz=224, h=32,  intensity_scale=False,  method='RBF', device='cpu', sigma=0.001)
        # print("RGBuvHistBlock_Original(insz=224, h=32,  intensity_scale=False,  method='RBF', device='cpu', sigma=0.001)")
        self.need_fixing = True 

        if train:
            normalize = transform.transforms[-2]
            self.de_normalize = UnNormalize(mean=normalize.mean, std=normalize.std)
    
    def w_color(self, img_path):
        img = read_image(img_path)
        # img.save("temp0.png")
        
        img = self.transform(img)
        # save_image(img, "temp.png")
        denormalize = self.de_normalize(img)
        # save_image(denormalize, "temp2.png")

        hist_image = self.histblock(denormalize.unsqueeze(0))
        # save_image(hist_image * 100, "temp3.png")

        hist_image = hist_image.mean(1) 
        # save_image(hist_image.unsqueeze(1) * 100, "temp4.png")

        hist_image = rearrange(hist_image, "B H W -> B (H W)") 
        if self.mode == "l2" or self.mode == "l1": 
            hist_image = torch.nn.functional.normalize(hist_image.float() , p=self.p, dim=-1)
        else:
            hist_image = normalize(hist_image)
        hist_image = hist_image.float() * self.wt
        # print(hist_image.max(), hist_image.min(), hist_image.mean())
        return img , hist_image

    def w_color3(self, img_path):
        img = read_image(img_path)
        # img.save("temp0.png")
        
        img = self.transform(img)
        # save_image(img, "temp.png")
        denormalize = self.de_normalize(img)
        # save_image(denormalize, "temp2.png")

        hist_image = self.histblock(denormalize.unsqueeze(0))
        hist_image = rearrange(hist_image, "B C H W -> B (C H W)") 
        
        if self.mode == "l2" or self.mode == "l1": 
            hist_image = torch.nn.functional.normalize(hist_image.float() , p=self.p, dim=-1)
        else:
            hist_image = normalize(hist_image)
        hist_image = hist_image.float() * self.wt
        # print(hist_image.max(), hist_image.min(), hist_image.mean())
        return img , hist_image

    def w_color2(self, img_path):
        img = read_image(img_path)
        # img.save("temp0.png")
        
        img = self.transform(img)
        # save_image(img, "temp.png")
        denormalize = self.de_normalize(img)
        # save_image(denormalize, "temp2.png")

        hist_image = cv2.calcHist([ denormalize.permute(1,2,0).numpy() ],[0,1,2],None,[20,20,20],[0,1,0,1,0,1])
        hist_image = torch.tensor(hist_image)
        hist_image = rearrange(hist_image, "C H W -> (C H W)") 
        
        if self.mode == "l2" or self.mode == "l1": 
            hist_image = torch.nn.functional.normalize(hist_image.float() , p=self.p, dim=-1)
        else:
            hist_image = normalize(hist_image)
        hist_image = hist_image.float() * self.wt

        
        return img , hist_image

    def fixed_fn (self, img_path, **kwargs):
        if self.return_colors :
            img , color_label = self.fix_loader(img_path, **kwargs)
            return img , color_label
        else:
            img = self.fix_loader(img_path, **kwargs)
            return img, None  

    def train_loader(self, index):
        img_path, pid, camid, clothes_id,aux_info = self.dataset[index]

        img_path = random.choice(img_path)
        img , extra_data = self.fixed_fn (img_path)    

        cloth_id_batch = torch.tensor(clothes_id, dtype=torch.int64)
        if self.return_colors :
            return img, pid,camid, clothes_id,cloth_id_batch, np.asarray(aux_info).astype(np.float64), extra_data    
        return img, pid,camid, clothes_id,cloth_id_batch, np.asarray(aux_info).astype(np.float64)

class ImageDataset_fixes(Video_as_Image_fixes):
    def train_loader(self, index):
        img_path, pid, camid, clothes_id,aux_info = self.dataset[index]
        
        img , extra_data = self.fixed_fn (img_path)    
        
        cloth_id_batch = torch.tensor(clothes_id, dtype=torch.int64)
        if self.return_colors :
            return img, pid,camid, clothes_id,cloth_id_batch, np.asarray(aux_info).astype(np.float64), extra_data    
        return img, pid,camid, clothes_id,cloth_id_batch, np.asarray(aux_info).astype(np.float64)

    def test_loader(self, index):
        img_path, pid, camid, clothes_id,aux_info = self.dataset[index]
        img = read_image(img_path)
        img = self.transform(img)
        cloth_id_batch = torch.tensor(clothes_id, dtype=torch.int64) 
        if self.return_index:
            return img, pid,camid, clothes_id,cloth_id_batch, np.asarray(aux_info).astype(np.float64), index
        return img, pid,camid, clothes_id,cloth_id_batch, np.asarray(aux_info).astype(np.float64)


class ImageDataset_Crop_fixes(Video_as_Image_fixes):
    def __init__(self, padding=5, **kwargs ):
        self.padding = padding
        super().__init__(**kwargs)

    def w_color(self, img_path, box):
        img = read_image(img_path)
        x,y,w,h = box
        img = img.crop((x - self.padding, y - self.padding, x + w + self.padding, y + h + self.padding))
        
        img = self.transform(img)
        denormalize = self.de_normalize(img)
        hist_image = self.histblock(denormalize.unsqueeze(0))
        hist_image = hist_image.mean(1) 
        hist_image = rearrange(hist_image, "B H W -> B (H W)") 
        if self.mode == "l2" or self.mode == "l1": 
            hist_image = torch.nn.functional.normalize(hist_image.float() , p=self.p, dim=-1)
        else:
            hist_image = normalize(hist_image)
        hist_image = hist_image.float() * self.wt
        return img , hist_image

    def train_loader(self, index):
        img_path, pid, camid, clothes_id, box = self.dataset[index]
        img , extra_data = self.fixed_fn (img_path, box=box)    
        
        cloth_id_batch = torch.tensor(clothes_id, dtype=torch.int64)
        if self.return_colors :
            return img, pid,camid, clothes_id,cloth_id_batch, np.asarray([0.0]), extra_data    
        return img, pid,camid, clothes_id,cloth_id_batch, np.asarray([0.0])

    def test_loader(self, index):
        img_path, pid, camid, clothes_id, box = self.dataset[index]
        img = read_image(img_path)
        # img.save("temp0.png")
        x,y,w,h = box
        img = img.crop((x - self.padding, y - self.padding, x + w + self.padding, y + h + self.padding))
        # img.save("temp1.png")
        
        img = self.transform(img)
        cloth_id_batch = torch.tensor(clothes_id, dtype=torch.int64) 
        if self.return_index:
            return img, pid,camid, clothes_id,cloth_id_batch, np.asarray([0.0]), index
        return img, pid,camid, clothes_id,cloth_id_batch, np.asarray([0.0])





def pil_loader(path):
    # open path as file to avoid ResourceWarning (https://github.com/python-pillow/Pillow/issues/835)
    with open(path, 'rb') as f:
        with Image.open(f) as img:
            return img.convert('RGB')

def accimage_loader(path):
    try:
        import accimage
        return accimage.Image(path)
    except IOError:
        # Potentially a decoding problem, fall back to PIL.Image
        return pil_loader(path)

def get_default_image_loader():
    from torchvision import get_image_backend
    if get_image_backend() == 'accimage':
        return accimage_loader
    else:
        return pil_loader

def image_loader(path):
    from torchvision import get_image_backend
    if get_image_backend() == 'accimage':
        return accimage_loader(path)
    else:
        return pil_loader(path)

def video_loader(img_paths, image_loader):
    video = []
    for image_path in img_paths:
        if osp.exists(image_path):
            video.append(image_loader(image_path))
        else:
            return video

    return video

def get_default_video_loader():
    image_loader = get_default_image_loader()
    return functools.partial(video_loader, image_loader=image_loader)


class VideoDataset(Dataset):
    """Video Person ReID Dataset.
    Note:
        Batch data has shape N x C x T x H x W
    Args:
        dataset (list): List with items (img_paths, pid, camid)
        temporal_transform (callable, optional): A function/transform that  takes in a list of frame indices
            and returns a transformed version
        target_transform (callable, optional): A function/transform that takes in the
            target and transforms it.
        loader (callable, optional): A function to load an video given its path and frame indices.
    """

    def __init__(self, 
                 dataset, 
                 spatial_transform=None,
                 temporal_transform=None,
                 get_loader=get_default_video_loader, 
                 train=None, 
                 cloth_changing=True, F8= None, Debug=None, return_index=None, **args):
        self.dataset = dataset
        self.spatial_transform = spatial_transform
        self.temporal_transform = temporal_transform
        self.loader = get_loader()
        self.cloth_changing = cloth_changing
        self.train = train
        self.F8 = F8
        self.Debug = Debug
        self.return_index = return_index
        self.__getitem__(0)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img_paths, pid, camid, clothes_id, attr = self.dataset[index]
        clip = self.loader(img_paths)
        if self.train:
            clip = self.temporal_transform(clip)
        elif not self.F8:
            clip = clip[::2]
        
        if self.spatial_transform is not None:
            self.spatial_transform.randomize_parameters()
            clip = [self.spatial_transform(img) for img in clip]

        clip = torch.stack(clip, 0)
        
        # trans T x C x H x W to C x T x H x W
        clip = clip.permute(1, 0, 2, 3)

        
        cloth_id_batch = torch.tensor(clothes_id, dtype=torch.int64) 
        if self.return_index:
            return clip, pid, camid, clothes_id, cloth_id_batch, np.asarray(attr).astype(np.float64) , index     
        return clip, pid, camid, clothes_id, cloth_id_batch, np.asarray(attr).astype(np.float64) 
                
    def set_epoch(self, epoch):
        self.epoch = epoch
    



        
class ImageDataset_Parts(ImageDataset):
    """Returns the usual 6-tuple; the last slot is a dict instead of aux_info:
        {"heatmap": (P, H, W) float tensor in [0, 1], one channel per part in self.parts order,
         "part_mask": (P,) bool tensor, part visible in the augmented image (heatmap_exists in train / eval,
                      also the presence classifier's label): the part has annotated points (no shapes ->
                      all-zero heatmap -> always False) and its heatmap
                      peak after the transform is >= visible_thr, so a part whose annotation is cropped out
                      or erased by RandomErasing is False (only a faint blob tail left counts as erased),
         "presence_mask": (P,) bool tensor, the part's presence label is known, from the image's source dataset
                          (and file name), not its annotations: True if that dataset annotates the part
                          (annotated_parts[source], from Animal_Parts.PART_GROUPS, e.g. Wings only in CUB) or
                          the image cannot show it (absent_parts, Animal_Parts.ABSENT_PARTS, e.g. Wings in
                          DogFLW and non-penguin AnimalWeb: no heatmap, so label 0). The presence loss is
                          computed there with label part_mask (not annotated / erased / cropped out -> label 0);
                          elsewhere (e.g. Wings of an AnimalWeb penguin) it is left out}
    A part with no annotated points (not visible, or never labelled by the dataset) gives an all-zero channel.
    Samples come from Animal_Parts: parts = {part: [(kind, animal, (n, 2) array of (x, y)), ...]} with
    kind "point" / "chain" / "polygon"; each shape becomes a Gaussian blob of the distance to it, drawn by
    Datasets/Animal_Parts/VIZ_BODY_PARTS/utils.py (gaussian_from_shape).
    """
    PART_COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 200, 0), (0, 255, 255), (255, 0, 255)]

    def __init__(self, Parts, annotated_parts, part_radius, chain_radius=None, absent_parts=None, sigma_file=None,
                 sigma_frac=0.05, min_sigma=4.0, min_patch_mean=0.52, patch=16, visible_thr=0.5, transform=None,
                 part_crop=0.0, part_crop_min=0.0, part_crop_prob=1.0, **kwargs):
        self.parts = list(dict.fromkeys(Parts))  # drop duplicates, keep order
        self.annotated_parts = annotated_parts   # {source dataset: set of parts it annotates}
        self.absent_parts = absent_parts or {}   # {source dataset: {part: ("all_but" / "only", file-name substrings)}}
        self.part_radius = part_radius           # {source dataset: {part: sigma multiplier}}
        self.chain_radius = chain_radius or {}   # {source dataset: {part: sigma multiplier of its "chain" shapes}}
        self.sigma_frac = sigma_frac    # Gaussian sigma as a fraction of the keypoint extent (animal size)
        self.min_sigma = min_sigma      # in image pixels, so tiny parts still cover a few pixels
        # patch floor (default rule only): every drawn part channel gets at least one patch x patch cell of the
        # transform's Resize output (the ViT patch grid) with mean heatmap >= min_patch_mean (0.5 + a small
        # margin for the resize / uint8 rounding); if none of its shapes does, one of them gets the smallest
        # blob that does, see _floor_sigma. None (or no Resize in the transform) turns the floor off.
        self.min_patch_mean, self.patch = min_patch_mean, patch
        resize = [t for t in transform.transforms if isinstance(t, T.Resize)] if transform is not None else []
        self.out_size = tuple(resize[0].size) if resize and not isinstance(resize[0].size, int) else None  # (H, W)
        self.visible_thr = visible_thr  # heatmap peak (1 at the keypoints) a part needs after the transform
        # optional per-shape sigmas (224 px) from Datasets/Animal_Parts/make_part_targets.py (rule: adaptive_sigma.py),
        # keyed by the path from the source dataset folder on ("AnimalWeb/..."); replaces sigma_frac / part_radius
        self.sigmas = json.load(open(sigma_file))["images"] if sigma_file else None
        # optional zoom on the animal before the transform (crop_to_parts): square box around all annotated
        # keypoints grown by part_crop on each side (fraction of the box side; 0 = off, whole image), at least
        # part_crop_min * the image's shorter side; applied with probability part_crop_prob in train, always in eval
        self.part_crop, self.part_crop_min, self.part_crop_prob = part_crop, part_crop_min, part_crop_prob
        # heatmaps replay the image's transform (same seed) without Normalize; RandomErasing is replayed too
        # but fills with 0, so an erased part loses its target there (fully erased -> all-zero heatmap ->
        # left out of the part losses) instead of asking the model to attend to the grey box
        self.heatmap_transform = T.Compose([self._zero_fill(t) for t in transform.transforms
                                            if not isinstance(t, T.Normalize)])
        super().__init__(transform=transform, **kwargs)
        # self.__getitem__(0, viz=True)
        # self.__getitem__(200, viz=True)
        # self.__getitem__(500, viz=True)


    @staticmethod
    def _zero_fill(t):
        if isinstance(t, T.RandomErasing):
            t = copy.copy(t)
            t.mean = [0.0] * len(t.mean)
        return t

    def split_path(self, img_path):
        """-> (source dataset, image path from the source dataset folder on, e.g. "AnimalWeb/.../x.jpg")."""
        comps = os.path.normpath(img_path).split(os.sep)
        for i in range(len(comps) - 1, -1, -1):
            if comps[i] in self.annotated_parts:
                return comps[i], "/".join(comps[i:])
        raise ValueError(f"no dataset name of {sorted(self.annotated_parts)} in the image path {img_path}")

    def source_of(self, img_path):
        return self.split_path(img_path)[0]

    def known_parts(self, img_path):
        """Parts with a known presence label for the image: those its dataset annotates, plus those the image
        cannot show (absent_parts of its dataset: ("all_but", names) every image whose file name matches none of
        names, ("only", names) those matching one)."""
        source = self.source_of(img_path)
        name = os.path.basename(img_path).lower()
        absent = {p for p, (mode, names) in self.absent_parts.get(source, {}).items()
                  if any(n in name for n in names) == (mode == "only")}
        return self.annotated_parts[source] | absent

    @staticmethod
    def _patch_mean_1d(a, s, patch):
        """Mean over a patch-wide cell of a 1D Gaussian exp(-x^2 / 2 s^2) whose centre is a px from the cell's
        left edge (0 <= a <= patch inside the cell)."""
        k = np.sqrt(2) * s
        return s * np.sqrt(np.pi / 2) / patch * (erf(a / k) + erf((patch - a) / k))

    def _floor_sigma(self, pts, kind, sigma, sx, sy):
        """Patch floor of one shape. pts (n, 2) and sigma in original pixels; sx, sy: Resize scale per axis.
        A point of the shape at offset (ax, ay) inside its output patch gives that patch a mean of at least
        _patch_mean_1d(ax, sigma_x) * _patch_mean_1d(ay, sigma_y) (the shape's blob >= that point's blob; points:
        the vertices and every <= 2 output px along the chain / outline). If none reaches
        min_patch_mean with the shape's own sigma (sigma * sx, sigma * sy at the output), -> the smallest
        isotropic output-pixel sigma with which the best point does (5.1 px at a patch centre .. 10.2 at a
        corner, for 0.5), else 0 (no floor)."""
        if not self.min_patch_mean or self.out_size is None:
            return 0.0
        P, tau, pm = self.patch, self.min_patch_mean, self._patch_mean_1d
        if len(pts) > 1:  # points along the shape, ordered as viz_parts.shape_dist draws it
            closed = kind != "chain" and len(pts) > 2
            if closed:
                c = pts.mean(0)
                pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
            ends = np.concatenate([pts, pts[:1]]) if closed else pts
            seg = [p + np.linspace(0, 1, int(np.hypot(*((q - p) * (sx, sy))) // 2) + 2)[:, None] * (q - p)
                   for p, q in zip(ends[:-1], ends[1:])]
            pts = np.concatenate(seg)
        # output pixel i spans [i, i + 1) in these coordinates (PIL maps pixel centres (x + 0.5) * scale); a point
        # on / past the image border is measured from the nearest patch inside (a < 0 or > P: the formula holds)
        u = (pts + 0.5) * (sx, sy)
        ax, ay = (u - np.floor(np.clip(u, 0, np.array(self.out_size[::-1]) - 1e-3) / P) * P).T
        if (pm(ax, sigma * sx, P) * pm(ay, sigma * sy, P)).max() >= tau:
            return 0.0
        lo, hi = np.full(len(pts), 0.1), np.full(len(pts), 4.0 * P)
        for _ in range(30):  # bisection; the patch mean grows with sigma
            mid = (lo + hi) / 2
            ok = pm(ax, mid, P) * pm(ay, mid, P) >= tau
            hi, lo = np.where(ok, mid, hi), np.where(ok, lo, mid)
        return float(hi.min())

    def crop_to_parts(self, img, _parts):
        """-> (cropped img, _parts shifted into it). Square crop (side = keypoint box side * (1 + 2 * part_crop),
        >= part_crop_min * min(W, H)) centred on the box of all annotated points (every animal), shifted / clipped
        to stay inside the image. Unchanged when the sample has no finite point."""
        pts = [np.asarray(v, np.float32).reshape(-1, 2) for items in _parts.values() for _, _, v in items]
        pts = np.concatenate(pts) if pts else np.zeros((0, 2), np.float32)
        pts = pts[np.isfinite(pts).all(1)]
        if not len(pts):
            return img, _parts
        W, H = img.size
        lo, hi = pts.min(0), pts.max(0)
        side = max(float((hi - lo).max()) * (1 + 2 * self.part_crop), self.part_crop_min * min(W, H), 2.0 * self.patch)
        cw, ch = min(side, W), min(side, H)
        cx, cy = (lo + hi) / 2
        x0f, y0f = min(max(cx - cw / 2, 0), W - cw), min(max(cy - ch / 2, 0), H - ch)
        # rounded outwards: the crop holds the whole keypoint box (every animal) clipped to the image, not just
        # its rounded centre / side (round() could cut a point on the box edge by up to 0.5 px)
        x0 = max(int(math.floor(min(x0f, max(lo[0], 0)))), 0)
        y0 = max(int(math.floor(min(y0f, max(lo[1], 0)))), 0)
        x1 = min(int(math.ceil(max(x0f + cw, min(hi[0], W)))), W)
        y1 = min(int(math.ceil(max(y0f + ch, min(hi[1], H)))), H)
        off = np.array([x0, y0], np.float32)
        parts = {name: [(kind, a, np.asarray(v, np.float32).reshape(-1, 2) - off) for kind, a, v in items]
                 for name, items in _parts.items()}
        return img.crop((x0, y0, x1, y1)), parts

    @staticmethod
    def adaptive_sigmas(_parts, W, H):
        """Per-shape sigma224 of the part_sigma.json rule (Datasets/Animal_Parts/adaptive_sigma.py RECOMMENDED) for
        a cropped image, whose json entry (computed on the whole image) no longer applies; ~5-25 ms."""
        global _ADAPTIVE_SIGMA
        if _ADAPTIVE_SIGMA is None:  # loaded on first use: adaptive_sigma imports this module
            import sys
            ap = osp.join("/".join(osp.realpath(__file__).split("/")[:-3]), "Datasets", "Animal_Parts")
            if ap not in sys.path:
                sys.path.insert(0, ap)
            import adaptive_sigma as _ADAPTIVE_SIGMA
        return _ADAPTIVE_SIGMA.image_sigmas(_parts, W, H)

    def generate_heatmap(self, img, _parts, img_path, sig=None):
        """img: PIL image; _parts: {part: [(kind, animal, (n, 2) points), ...]} in img pixels.
        -> {channel index in self.parts: (H, W) float32 heatmap in [0, 1]} for the parts with a drawn shape, the max
        over the part's shape blobs (Datasets/Animal_Parts/VIZ_BODY_PARTS/utils.py gaussian_from_shape).
        sigma = sigma_frac * the animal's keypoint extent (>= min_sigma) * part_radius[source][part] (chain shapes:
        chain_radius[source][part] when given, a line along the limb instead of a blob), or the per-shape sigma
        of sigma_file when given. Default rule only: a part channel none of whose shapes fills one output patch
        to min_patch_mean gets a floor blob on one shape (isotropic at the output size, _floor_sigma), max with
        that shape's own blob. sig: a sigma_file entry to use in place of the json's (the image was cropped)."""
        W, H = img.size
        source, rel = self.split_path(img_path)
        if sig is None and self.sigmas is not None:
            sig = self.sigmas[rel]
        shapes = []  # every annotated shape: the animal extent must not depend on which parts are trained
        for name, items in _parts.items():
            for k, (kind, a, v) in enumerate(items):
                pts = np.asarray(v, dtype=np.float32).reshape(-1, 2)
                pts = pts[np.isfinite(pts).all(1)]
                if len(pts):
                    shapes.append((name, kind, a, pts, sig[name][k] if sig else None))
        if sig is None:  # sigma = sigma_frac * the animal's keypoint extent (>= min_sigma) * part radius
            extent = {}
            for _, _, a, pts, _ in shapes:
                extent[a] = np.concatenate([extent[a], pts]) if a in extent else pts
            base = {a: max(self.min_sigma, self.sigma_frac * float(np.hypot(*np.ptp(p, 0)))) for a, p in extent.items()}
            radius, chain = self.part_radius[source], self.chain_radius.get(source, {})
            shapes = [(n, kd, a, p, base[a] * (chain[n] if kd == "chain" and n in chain else radius.get(n, 1.0)))
                      for n, kd, a, p, _ in shapes]
            sx, sy = (self.out_size[1] / W, self.out_size[0] / H) if self.out_size else (1.0, 1.0)
            floor = [self._floor_sigma(p, kd, s, sx, sy) if n in self.parts else 0.0 for n, kd, _, p, s in shapes]
            # the floor is per part channel: none if one of its shapes already fills a patch, else only on the
            # shape that needs the smallest floor sigma (the other eye / legs / animals keep their own blobs)
            for name in {n for n, *_ in shapes}:
                ks = [k for k, sh in enumerate(shapes) if sh[0] == name]
                keep = min(ks, key=lambda k: floor[k]) if all(floor[k] for k in ks) else None
                for k in ks:
                    floor[k] = floor[k] if k == keep else 0.0
        else:            # sigma224 -> original pixels
            scale = math.sqrt(224 / W * 224 / H)  # TODO: use the configured IMG_HEIGHT/WIDTH
            shapes = [(n, kd, a, p, s / scale) for n, kd, a, p, s in shapes]
            floor = [0.0] * len(shapes)
        maps = {}
        for (name, kind, a, pts, sigma), f in zip(shapes, floor):
            if name not in self.parts:
                continue
            # blob only in a window of 4 sigma around the shape: beyond it exp(-8) < 0.5 / 255, 0 in uint8
            r = np.maximum(4 * sigma, (4 * f / sx, 4 * f / sy)) if f else 4 * sigma
            x0, y0 = np.maximum(np.floor(pts.min(0) - r).astype(int), 0)
            x1, y1 = np.minimum(np.ceil(pts.max(0) + r).astype(int) + 1, (W, H))
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            hm = maps.setdefault(self.parts.index(name), np.zeros((H, W), np.float32))
            blob = viz_parts.gaussian_from_shape(xx, yy, pts, sigma, kind)
            if f:  # patch floor: the same shape at output-pixel distances (isotropic after the Resize)
                s = np.array([sx, sy], np.float32)
                np.maximum(blob, viz_parts.gaussian_from_shape(xx * sx, yy * sy, pts * s, f, kind), out=blob)
            np.maximum(hm[y0:y1, x0:x1], blob, out=hm[y0:y1, x0:x1])
        return maps

    def transform_heatmap(self, maps, seed, size):
        """Replays the image transform (seed, RandomErasing filling 0) on the heatmaps, as uint8 images packed three
        parts per RGB image (PIL resizes each channel on its own); parts with no blob stay all-zero."""
        out = torch.zeros(len(self.parts), *size)
        chans = sorted(maps)
        for i in range(0, len(chans), 3):
            c = chans[i:i + 3]
            rgb = np.stack([maps[j] for j in c] + [maps[c[0]]] * (3 - len(c)), -1)
            set_seed(seed)
            out[c] = self.heatmap_transform(Image.fromarray(np.round(rgb * 255).astype(np.uint8)))[:len(c)]
        return out

    def __getitem__(self, index, viz=False):
        img_path, pid, camid, clothes_id, _parts = self.dataset[index]
        img = read_image(img_path, self.grey_scale)
        cloth_id_batch = torch.tensor(clothes_id, dtype=torch.int64)
        sig = None
        if self.part_crop and (not self.train or random.random() < self.part_crop_prob):
            img, _parts = self.crop_to_parts(img, _parts)
            if self.sigmas is not None:  # json sigmas are for the whole image: same rule on the crop
                sig = self.adaptive_sigmas(_parts, *img.size)
        maps = self.generate_heatmap(img, _parts, img_path, sig)
        known = self.known_parts(img_path)
        presence_mask = torch.tensor([p in known for p in self.parts])

        seed = random.randint(0, 2**31 - 1)  # one draw per sample, replayed for the heatmaps
        set_seed(seed)
        img = self.transform(img)
        heatmap = self.transform_heatmap(maps, seed, img.shape[-2:])
        # visible after the transform: the part has a drawn shape (a part with no shapes is all-zero and always
        # False, whatever visible_thr) and the keypoints survived the crop / RandomErasing (the heatmap
        # transform replays them; erasing fills 0)
        drawn = torch.tensor([i in maps for i in range(len(self.parts))])
        part_mask = drawn & (heatmap.flatten(1).amax(1) >= self.visible_thr)
        if viz:
            save_image(overlay_heatmap(img, heatmap, part_mask, PART_COLORS=self.PART_COLORS), "temp2.png")
        meta = {"heatmap": heatmap, "part_mask": part_mask, "presence_mask": presence_mask}
        if self.return_index:
            return img, pid, camid, clothes_id, cloth_id_batch, meta, index
        return img, pid, camid, clothes_id, cloth_id_batch, meta
    

