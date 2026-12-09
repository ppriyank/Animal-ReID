import torch
import torch.nn.functional as F
import functools
import copy
import os.path as osp
import os 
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
    """<repo>/Datasets/VIZ_BODY_PARTS/utils.py, the shape -> Gaussian blob code shared with the part
    visualisations (loaded by path: its name would clash with tools/utils)."""
    repo = "/".join(osp.realpath(__file__).split("/")[:-3])
    path = osp.join(repo, "Datasets", "VIZ_BODY_PARTS", "utils.py")
    spec = importlib.util.spec_from_file_location("viz_body_parts_utils", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


viz_parts = _load_viz_body_parts_utils()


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
                      also the presence classifier's label): the part has annotated points and its heatmap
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
    Datasets/VIZ_BODY_PARTS/utils.py (gaussian_from_shape).
    """
    PART_COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 200, 0), (0, 255, 255), (255, 0, 255)]

    # default per-part multiplier on the heatmap Gaussian sigma (spread); parts not listed use 1.0.
    # Parts marked by one or two points that stand for a larger area get a wider spread
    # (one point per wing in CUB, ear base points in Animal-Pose, tail base only).
    # Animal_Parts overrides it per source dataset (Animal_Parts.PART_RADIUS, passed as part_radius).
    PART_RADIUS = {
        "Eyes":  2.0,
        "Mouth": 1.5,
        "Ear":   2.0,
        "Tail":  1.5,
        "Legs":  1.5,
        "Wings": 2.5,
    }

    def __init__(self, Parts=None, sigma_frac=0.05, min_sigma=4.0, part_radius=None,
                 annotated_parts=None, absent_parts=None, visible_thr=0.5, transform=None, **kwargs ):
        # self.parts = [ "Eyes", "Mouth", "Ear", "Tail", "Legs", "Wings" ]
        self.parts = list(dict.fromkeys(Parts))  # drop duplicates, keep order
        self.sigma_frac = sigma_frac  # Gaussian sigma as a fraction of the keypoint extent (animal size)
        self.min_sigma = min_sigma    # in image pixels, so tiny parts still cover a few pixels
        # {source dataset: set of parts it annotates} (Animal_Parts.PART_GROUPS): gives presence_mask; its keys
        # are the dataset names, found in each image path (source_of)
        assert annotated_parts is not None, "ImageDataset_Parts needs annotated_parts (see data/__init__.py)"
        self.annotated_parts = annotated_parts
        # {source dataset: {part: exceptions}} (Animal_Parts.ABSENT_PARTS): parts the dataset does not annotate
        # but its images cannot show, except those whose file name contains one of the exceptions; they have
        # no shapes, so part_mask False -> presence label 0 (known_parts)
        self.absent_parts = absent_parts or {}
        self.visible_thr = visible_thr  # heatmap peak (1 at the keypoints) a part needs after the transform
        # part_radius: {dataset: {part: r}} (Animal_Parts.PART_RADIUS), overriding some or all of PART_RADIUS
        # for that dataset's images; images of a dataset not listed use PART_RADIUS
        self.part_radius = {ds: {**self.PART_RADIUS, **r} for ds, r in (part_radius or {}).items()}
        
        # heatmaps replay the image's transform (same seed) without Normalize; RandomErasing is replayed too
        # but fills with 0, so an erased part loses its target there (fully erased -> all-zero heatmap ->
        # left out of the part losses) instead of asking the model to attend to the grey box
        self.heatmap_transform = T.Compose([self._zero_fill(t) for t in transform.transforms
                                               if not isinstance(t, T.Normalize)])

        super().__init__(transform=transform, **kwargs)
        # self.__getitem__( 0, viz=True )
        # self.__getitem__( 10000, viz=True )
        # self.__getitem__( 20000, viz=True )
        # self.__getitem__( 25000, viz=True )

    @staticmethod
    def _zero_fill(t):
        if isinstance(t, T.RandomErasing):
            t = copy.copy(t)
            t.mean = [0.0] * len(t.mean)
        return t

    def source_of(self, img_path):
        """Source dataset of an image: Animal_Parts paths are <root>/<dataset>/<image path in the dataset>, so
        the last path component that is a dataset name (annotated_parts' keys)."""
        for part in reversed(os.path.normpath(img_path).split(os.sep)):
            if part in self.annotated_parts:
                return part
        raise ValueError(f"no dataset name of {sorted(self.annotated_parts)} in the image path {img_path}")

    def dataset_parts(self, img_path):
        """Parts the image's source dataset annotates: a dataset property, independent of the image's labels."""
        return self.annotated_parts[self.source_of(img_path)]

    def known_parts(self, img_path):
        """Parts with a known presence label for the image: those its dataset annotates, plus those the image
        cannot show (absent_parts of its dataset, unless its file name contains one of the part's exceptions)."""
        source = self.source_of(img_path)
        name = os.path.basename(img_path).lower()
        absent = {p for p, exceptions in self.absent_parts.get(source, {}).items()
                  if not any(e in name for e in exceptions)}
        return self.annotated_parts[source] | absent

    def radius_of(self, img_path):
        """{part: sigma multiplier} for the image (its source dataset's)."""
        return self.part_radius.get(self.source_of(img_path), self.PART_RADIUS)

    def generate_heatmap(self, img, _parts, img_path=None):
        """img: PIL image; _parts: {part: [(kind, animal, (n, 2) points), ...]} in img pixels.
        Returns one 3-channel PIL image per part in self.parts, grey (R = G = B = 255 * heatmap, the max over
        the part's shape blobs, Datasets/VIZ_BODY_PARTS/utils.py gaussian_from_shape), so it takes the same
        transform as img. Parts with no shape all share one black image.
        sigma = sigma_frac * the animal's keypoint extent (at least min_sigma) * radius_of(img_path)[part]."""
        W, H = img.size
        shapes = [(name, kind, a, pts[np.isfinite(pts).all(1)])  # drop NaN points
                  for name, items in _parts.items() if name in self.parts for kind, a, v in items
                  for pts in [np.asarray(v, dtype=np.float32).reshape(-1, 2)]]
        shapes = [sh for sh in shapes if len(sh[3])]

        # sigma per animal from all its keypoints (no bbox in AnimalWeb; one photo can hold several)
        extent = {}
        for _, _, a, pts in shapes:
            extent[a] = np.concatenate([extent[a], pts]) if a in extent else pts
        base_sigma = {a: max(self.min_sigma, self.sigma_frac * float(np.hypot(*np.ptp(p, 0))))
                      for a, p in extent.items()}

        radius = self.radius_of(img_path)
        maps = {}
        for name, kind, a, pts in shapes:
            sigma = base_sigma[a] * radius.get(name, 1.0)
            # blob only in a window of 4 sigma around the shape: beyond it exp(-8) < 0.5 / 255, 0 in uint8
            x0, y0 = np.maximum(np.floor(pts.min(0) - 4 * sigma).astype(int), 0)
            x1, y1 = np.minimum(np.ceil(pts.max(0) + 4 * sigma).astype(int) + 1, (W, H))
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            hm = maps.setdefault(name, np.zeros((H, W), np.float32))
            np.maximum(hm[y0:y1, x0:x1], viz_parts.gaussian_from_shape(xx, yy, pts, sigma, kind),
                       out=hm[y0:y1, x0:x1])
        black = Image.new("RGB", (W, H))
        heatmaps = []
        for name in self.parts:
            if name not in maps:
                heatmaps.append(black)
                continue
            grey = Image.fromarray(np.round(maps[name] * 255).astype(np.uint8))  # "L"
            heatmaps.append(Image.merge("RGB", (grey, grey, grey)))
        return heatmaps

    def __getitem__(self, index, viz=False):
        img_path, pid, camid, clothes_id, _parts = self.dataset[index]
        img = read_image(img_path, self.grey_scale)
        cloth_id_batch = torch.tensor(clothes_id, dtype=torch.int64)

        heatmaps = self.generate_heatmap(img, _parts, img_path)  # P 3-channel PIL images
        presence_mask = torch.tensor([p in self.known_parts(img_path) for p in self.parts])

        seed = random.randint(0, 2**31 - 1)  # new draw per sample, replayed for every heatmap
        set_seed(seed)
        img = self.transform(img)
        done = {}  # parts sharing one image (the black one) are transformed once: same seed, same input
        for hm in heatmaps:
            if id(hm) not in done:
                set_seed(seed)
                done[id(hm)] = self.heatmap_transform(hm)[:1]
        heatmap = torch.cat([done[id(hm)] for hm in heatmaps], 0)
        # visible after the transform: annotated (non-zero heatmap only then) and the keypoints survived the
        # crop / RandomErasing (the heatmap transform replays them; erasing fills 0)
        part_mask = heatmap.flatten(1).amax(1) >= self.visible_thr

        if viz:
            save_image(overlay_heatmap(img, heatmap, part_mask, PART_COLORS=self.PART_COLORS), "temp2.png")
        
        meta = {"heatmap": heatmap, "part_mask": part_mask, "presence_mask": presence_mask}
        if self.return_index:
            return img, pid,camid, clothes_id,cloth_id_batch, meta, index
        return img, pid,camid, clothes_id,cloth_id_batch, meta
    

