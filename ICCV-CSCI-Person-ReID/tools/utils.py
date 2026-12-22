import os
import sys
import shutil
import errno
import math
import json
import os.path as osp
import torch
import torch.nn.functional as F
import random
import logging
import numpy as np
import pickle
from einops import rearrange, repeat
from torchvision.utils import save_image 
import matplotlib.colors as mcolors

import torchvision.transforms as transforms
import cv2
from PIL import Image

def set_seed(seed=None):
    if seed is None:
        return
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = ("%s" % seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def mkdir_if_missing(directory):
    if not osp.exists(directory):
        try:
            os.makedirs(directory)
        except OSError as e:
            if e.errno != errno.EEXIST:
                raise


def read_json(fpath):
    with open(fpath, 'r') as f:
        obj = json.load(f)
    return obj


def write_json(obj, fpath):
    mkdir_if_missing(osp.dirname(fpath))
    with open(fpath, 'w') as f:
        json.dump(obj, f, indent=4, separators=(',', ': '))


class AverageMeter(object):
    """Computes and stores the average and current value.
       
       Code imported from https://github.com/pytorch/examples/blob/master/imagenet/main.py#L247-L262
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_checkpoint(state, is_best, fpath='checkpoint.pth.tar'):
    mkdir_if_missing(osp.dirname(fpath))
    torch.save(state, fpath)
    if is_best:
        shutil.copy(fpath, osp.join(osp.dirname(fpath), 'best_model.pth.tar'))


def save_tensor_as_image(tensor, filename, normalize=True):
    save_image(tensor, filename, normalize=normalize)
    

'''
class Logger(object):
    """
    Write console output to external text file.
    Code imported from https://github.com/Cysu/open-reid/blob/master/reid/utils/logging.py.
    """
    def __init__(self, fpath=None):
        self.console = sys.stdout
        self.file = None
        if fpath is not None:
            mkdir_if_missing(os.path.dirname(fpath))
            self.file = open(fpath, 'w')

    def __del__(self):
        self.close()

    def __enter__(self):
        pass

    def __exit__(self, *args):
        self.close()

    def write(self, msg):
        self.console.write(msg)
        if self.file is not None:
            self.file.write(msg)

    def flush(self):
        self.console.flush()
        if self.file is not None:
            self.file.flush()
            os.fsync(self.file.fileno())

    def close(self):
        self.console.close()
        if self.file is not None:
            self.file.close()
'''


def get_logger(fpath, local_rank=0, name=''):
    # Creat logger
    logger = logging.getLogger(name)
    level = logging.INFO if local_rank in [-1, 0] else logging.WARN
    logger.setLevel(level=level)

    # Output to console
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level=level) 
    console_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(console_handler)

    # Output to file
    if fpath is not None:
            mkdir_if_missing(os.path.dirname(fpath))
    file_handler = logging.FileHandler(fpath, mode='w')
    file_handler.setLevel(level=level)
    file_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(file_handler)

    return logger



def load_pickle(name):
    # Load data (deserialize)
    with open(f'{name}.pkl', 'rb') as handle:
        data = pickle.load(handle)
    return data


def make_folder(name):
    try: 
        os.mkdir(name) 
    except OSError as error: 
        _ = 0 

def save_pickle(data, name):
    # Store data (serialize)
    with open(f'{name}.pkl', 'wb') as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)




def normalize(x):
    return (x - x.min()) / (x.max() - x.min())

def rearrange_mlr(x):
    x = rearrange(x, "B N ... -> (B N) ... ")
    return x

def expand_input(x, N):
    x = repeat(x, "B ... -> B N ... ", N= N)
    return rearrange_mlr(x)

def reverse_arrange(x, B, N):
    x = rearrange(x, "(B N) ... -> B N ... ", B=B, N= N)
    return x


def gif_generator(x, name="array.gif"):
    # x = [PIL images ]
    images = [] 
    for img in x:y=img;images.append(y)
    images[0].save(name, save_all=True, append_images=images[1:], duration= len(x) / 30 , loop=0)
    # images[0].save(name, save_all=True, append_images=images[1:], duration=1000/30, loop=0)


def colorname_to_rgb(colorname):
    rgb_float = mcolors.to_rgb(colorname)
    rgb_uint8 = tuple((np.array(rgb_float)*255).astype(np.uint8))
    return rgb_uint8


def apply_motion_blur(image, size, angle):
    k = np.zeros((size, size), dtype=np.float32)
    k[ (size-1)// 2 , :] = np.ones(size, dtype=np.float32)
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D( (size / 2 -0.5 , size / 2 -0.5 ) , angle, 1.0), (size, size) )  
    k = k * ( 1.0 / np.sum(k) )        
    return cv2.filter2D(image, -1, k) 


def create_low_res(img_hr, low_res):
    H,W = img_hr.size    
    ratio = random.choice(range(*low_res)) / min(H,W) 
    img_lr = img_hr.resize((round( H * ratio), round( W *ratio)))
    return img_lr

def create_blur_motion(img_hr, motion_blur, motion_blur_angle):
    blur_strength = random.choice(range(*motion_blur))
    blur_angle = random.choice(range(*motion_blur_angle))
    img_lr = apply_motion_blur(np.array(img_hr), blur_strength, blur_angle)
    img_lr = Image.fromarray( img_lr )
    return img_lr    

def create_g_blur(img_hr, g_blur):
    blur_strength = random.choice(range(*g_blur, 2)) + 1
    img_lr = transforms.GaussianBlur(blur_strength)(img_hr)
    return img_lr    



# fixed colour per part channel (cfg.DATA.PARTS order, duplicates dropped: Eyes, Mouth, Ear, Tail, Legs, Wings)
PART_COLORS = ('red', 'green', 'yellow', 'blue', 'orange', 'pink')
_NAMED_RGB = {'red': (255, 0, 0), 'green': (0, 255, 0), 'blue': (0, 0, 255), 'yellow': (255, 255, 0),
              'orange': (255, 165, 0), 'pink': (255, 105, 180), 'cyan': (0, 255, 255), 'magenta': (255, 0, 255),
              'purple': (128, 0, 128), 'white': (255, 255, 255)}


def _rgb(color):
    """Colour name (see _NAMED_RGB) or (r, g, b) in 0..255 -> (r, g, b)."""
    return _NAMED_RGB[color.lower()] if isinstance(color, str) else tuple(color)


def overlay_heatmap(img, heatmap, part_mask, alpha=0.6, PART_COLORS=PART_COLORS, img_opacity=1.0, gamma=1.0, on_top=None,
                    strength=None, norm="minmax"):
    """Blend part heatmaps onto images.

    img: (3,H,W) or (B,3,H,W); heatmap: (P,H,W) or (B,P,H,W);
    part_mask: (P,) or (B,P), nonzero = part visible. Returns same batch shape as img.
    PART_COLORS: one colour per part channel, a name ('red', ...) or an (r, g, b) tuple in 0..255.
    img_opacity: <1 dims the RGB image (fades to black) so the heatmap stands out.
    gamma: <1 boosts weak heatmap activations (hm ** gamma), making patches more intense.
    on_top: optional (P,) or (B,P), nonzero = paint that part in a second pass, over all the others
        (parts are otherwise painted in channel order, a later one covering an earlier one).
    strength: optional (P,) or (B,P) in [0, 1], multiplies each part's opacity (1 = drawn as usual).
    norm: how each heatmap channel is scaled to [0, 1] before drawing.
        "minmax": (x - min) / (max - min): stretches any map to the full range, so a nearly flat map with a
                  small bump looks like a sharp, noisy map (fine for ground truth, misleading for attention)
        "max":    x / max (x >= 0): keeps the map's real contrast; a flat (spread) attention map stays
                  uniformly coloured, a peaked one shows its peak
    """
    def minmax(x):  # per channel
        lo = x.amin((-2, -1), keepdim=True)
        hi = x.amax((-2, -1), keepdim=True)
        return (x - lo) / (hi - lo).clamp_min(1e-8)

    unbatched = img.dim() == 3
    if unbatched:
        img, heatmap, part_mask = img[None], heatmap[None], part_mask[None]
        on_top = None if on_top is None else on_top[None]
        strength = None if strength is None else strength[None]

    out = minmax(img.detach().float().cpu()) * img_opacity      # B,3,H,W
    hm = heatmap.detach().float().cpu()
    if norm == "max":
        hm = hm.clamp(min=0)
        hm = hm / hm.amax((-2, -1), keepdim=True).clamp_min(1e-12)
    elif norm == "minmax":
        hm = minmax(hm)
    else:
        raise ValueError(f"norm must be 'minmax' or 'max', got {norm!r}")
    hm = hm ** gamma                                            # B,P,H,W
    mask = (part_mask.detach().cpu() != 0).float()              # B,P
    if strength is not None:
        mask = mask * strength.detach().float().cpu().clamp(0, 1)
    P = hm.shape[1]
    if on_top is None:
        passes = [mask]
    else:
        top = (on_top.detach().cpu() != 0).float()
        passes = [mask * (1 - top), mask * top]
    for pmask in passes:
        for c in range(P):
            if not pmask[:, c].any():
                continue
            color = torch.tensor(_rgb(PART_COLORS[c % len(PART_COLORS)]), dtype=torch.float32).view(1, 3, 1, 1) / 255
            a = alpha * hm[:, c:c + 1] * pmask[:, c].view(-1, 1, 1, 1)  # B,1,H,W; 0 where part absent
            out = out * (1 - a) + color * a
    return out[0] if unbatched else out

        

def _label_panel(panel, text, color=(255, 255, 255), scale=2, line=0):
    """Writes `text` at the top-left of a (3, H, W) image in [0, 1]: a box filled with `color` (name or rgb),
    black or white text by the box brightness, drawn with Pillow's default font enlarged `scale` times.
    line: 0 = top; 1, 2, ... stack further labels below it (one box height each)."""
    from PIL import ImageDraw, ImageFont
    rgb = _rgb(color)
    ink = (0, 0, 0) if 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] > 128 else (255, 255, 255)
    font = ImageFont.load_default()
    x0, y0, x1, y1 = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), text, font=font)
    tag = Image.new("RGB", (x1 - x0 + 6, y1 - y0 + 4), rgb)
    ImageDraw.Draw(tag).text((3 - x0, 2 - y0), text, fill=ink, font=font)
    tag = tag.resize((tag.width * scale, tag.height * scale), Image.NEAREST)
    im = Image.fromarray((panel.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype("uint8"))
    im.paste(tag, (3, 3 + line * (tag.height + 2)))
    return torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255


def _dump_heatmaps(imgs, atten, heatmap, part_mask, path, n=8, alpha=1.0, img_opacity=0.4, gamma=0.5,
                   part_names=None, presence_logits=None, presence=None, presence_mask=None):
    """Saves a png grid with one column per image (the first n) and four rows (five with presence_logits):
        1. ground-truth heatmaps of the labelled parts (part_mask)
        2. model part attention (upsampled), only for the labelled parts
        3. model part attention for all part tokens, drawn as row 2 without the validity mask
        4. the middle image alone, then each of its P part attention maps on its own (no validity mask),
           each panel titled with the part name (part_names, in the part's colour) and, where the part has
           a ground truth, its mass on part (share of the attention inside the part region, as
           processor.eval_animals.heatmap_metrics); "no GT" otherwise (such maps are unsupervised there).
           Padded with black panels to the row width (wraps onto more rows if P + 1 > n).
           Drawn accurately: each map divided by its own max (no min subtraction, no gamma), so a spread map
           looks spread and a sharp map looks sharp (rows 1-3 keep min-max + gamma, tuned for overlap views).
    Optional model presence (presence_logits, B x P, the DinoV3_Parts presence classifiers):
        row 3b (after row 3): the attention of only the parts the model thinks are visible (sigmoid > 0.5),
           each panel labelled with those parts' names
        row 4 panel titles become "<part> GT <1 / 0 / ?> <model presence %>", e.g. "Eyes GT 1 93%": the presence
           label (presence = heatmap_exists, meta['part_mask']; "?" where meta['presence_mask'] is False) and the model's
           presence probability (instead of the mass on part).
    Colours are the same per part in all rows (PART_COLORS). Overlays are built on the CPU; call it under
    torch.no_grad() so upsampling atten builds no autograd graph."""
    imgs, atten, heatmap, part_mask = imgs[:n].float(), atten[:n].float(), heatmap[:n].float(), part_mask[:n]
    up = F.interpolate(atten, size=imgs.shape[-2:], mode="bilinear", align_corners=False)
    kw = dict(alpha=alpha, img_opacity=img_opacity, gamma=gamma)
    gt = overlay_heatmap(imgs, heatmap, part_mask, **kw)
    pred = overlay_heatmap(imgs, up, part_mask, **kw)
    pred_all = overlay_heatmap(imgs, up, torch.ones_like(part_mask), **kw)
    rows = [gt, pred, pred_all]
    names = list(part_names) if part_names else [f"part {c}" for c in range(up.shape[1])]
    prob = None
    if presence_logits is not None:
        prob = presence_logits[:n].detach().float().sigmoid().cpu()                           # n, P
        vis = (prob > 0.5).to(part_mask.dtype)
        pred_vis = overlay_heatmap(imgs, up, vis.to(part_mask.device), **kw)
        rows.append(torch.stack([
            _label_panel(pred_vis[b], " ".join(names[c] for c in range(len(names)) if vis[b, c]) or "none",
                         scale=1) for b in range(len(pred_vis))]))
    # row 4: middle image, then one panel per part attention map
    m, P = len(imgs) // 2, up.shape[1]
    img_m = overlay_heatmap(imgs[m:m + 1], up[m:m + 1], torch.zeros_like(part_mask[m:m + 1]), **kw)  # image only
    single = torch.eye(P, dtype=part_mask.dtype, device=part_mask.device)                       # P,P one-hot
    accurate = dict(alpha=alpha, img_opacity=img_opacity, gamma=1.0, norm="max")
    per_part = overlay_heatmap(imgs[m:m + 1].expand(P, -1, -1, -1), up[m:m + 1].expand(P, -1, -1, -1), single,
                               **accurate)
    # mass on part of the middle image's maps, on the attention grid (as heatmap_metrics, region_thr 0.5)
    a = atten[m].detach().float().cpu().clamp(min=0).flatten(1)                                  # P, N
    y = F.adaptive_max_pool2d(heatmap[m].detach().float().cpu(), atten.shape[-2:]).flatten(1)    # P, N
    peak = y.amax(-1)
    has_gt = (peak > 0) & (part_mask[m].detach().cpu() != 0)
    mass = (a * (y >= 0.5 * peak[:, None])).sum(-1) / a.sum(-1).clamp(min=1e-12)
    # one label line per panel. With presence_logits: "<part> GT <label> <model presence %>", label = presence
    # label (presence = heatmap_exists: 1 / 0, "?" where meta['presence_mask'] is False; without presence: 1 where the
    # part has a ground-truth heatmap). Without: "<part> <mass on part>" / "<part> no GT"
    if prob is not None:
        if presence is not None:
            known = presence_mask[m].detach().cpu().bool() if presence_mask is not None else torch.ones(P, dtype=torch.bool)
            label = presence[m].detach().cpu()
        else:
            known, label = torch.ones(P, dtype=torch.bool), has_gt.float()
        titles = [f"{names[c]} GT {int(label[c].item()) if known[c] else '?'} {prob[m, c].item():.0%}" for c in range(P)]
    else:
        titles = [f"{names[c]} {mass[c].item():.0%}" if has_gt[c] else f"{names[c]} no GT" for c in range(P)]
    img_m = _label_panel(img_m[0], "Image")[None]
    for c in range(P):
        per_part[c] = _label_panel(per_part[c], titles[c], PART_COLORS[c % len(PART_COLORS)])
    row4 = torch.cat([img_m, per_part], 0)
    pad = (-len(row4)) % len(imgs)
    row4 = torch.cat([row4, torch.zeros(pad, *row4.shape[1:])], 0)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    save_image(torch.cat(rows + [row4], 0), path, nrow=len(imgs))


def _dump_part_rows(imgs, atten, path, n=5, alpha=1.0, img_opacity=0.4, part_names=None, presence_logits=None):
    """Saves a png with one row per image (n images spread evenly over the batch) and 1 + P columns: the image
    alone, then each of its P part attention maps on its own (as row 4 of _dump_heatmaps: each map divided by its
    own max, no gamma), titled "<part>" or, with presence_logits (B x P), "<part> <model presence %>".
    For images without part labels (e.g. ReID test sets). Call under torch.no_grad()."""
    B, P = atten.shape[:2]
    sel = torch.linspace(0, B - 1, steps=min(n, B)).round().long().tolist()
    imgs, atten = imgs[sel].float(), atten[sel].float()
    up = F.interpolate(atten, size=imgs.shape[-2:], mode="bilinear", align_corners=False)
    names = list(part_names) if part_names else [f"part {c}" for c in range(P)]
    prob = presence_logits[sel].detach().float().sigmoid().cpu() if presence_logits is not None else None
    single = torch.eye(P, device=imgs.device)                                                      # P,P one-hot
    accurate = dict(alpha=alpha, img_opacity=img_opacity, gamma=1.0, norm="max")
    rows = []
    for i in range(len(sel)):
        img_i = overlay_heatmap(imgs[i:i + 1], up[i:i + 1], torch.zeros_like(single[:1]), **accurate)  # image only
        per_part = overlay_heatmap(imgs[i:i + 1].expand(P, -1, -1, -1), up[i:i + 1].expand(P, -1, -1, -1),
                                   single, **accurate)
        rows.append(_label_panel(img_i[0], "Image")[None])
        for c in range(P):
            title = f"{names[c]} {prob[i, c].item():.0%}" if prob is not None else names[c]
            per_part[c] = _label_panel(per_part[c], title, PART_COLORS[c % len(PART_COLORS)])
        rows.append(per_part)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    save_image(torch.cat(rows, 0), path, nrow=P + 1)
