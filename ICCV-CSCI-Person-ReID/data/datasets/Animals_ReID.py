

import os
import re
import glob
import h5py
import random
import math
import logging
import numpy as np
import os.path as osp
from scipy.io import loadmat
from tools.utils import mkdir_if_missing, write_json, read_json

from collections import defaultdict
import pandas as pd 


class BASE(object):
    def __init__(self, img_folder=None, retain_box=None, test_mode=None, **kwargs):
        self.retain_box = retain_box

        ann_root = self.process_root()
        ann_file = os.path.join(ann_root, 'Datasets', self.dataset)
        self.dataset_dir = osp.join(self.root, img_folder)

        train_ann = os.path.join(ann_file, 'train.csv')
        if test_mode:
            test_ann = os.path.join(ann_file, 'test.csv')
        else:
            test_ann = os.path.join(ann_file, 'val.csv')
        

        train, num_train_pids, num_train_imgs, num_train_clothes, pid2clothes = \
            self._process_dir(train_ann)

        test, num_test_pids, num_test_imgs, num_test_clothes, _ = \
            self._process_dir(test_ann)

        self.print_stats(num_train_pids, num_test_pids, num_train_imgs, num_test_imgs)
        
        self.train = train
        self.test = test
        
        self.num_train_pids = num_train_pids
        self.num_train_clothes = num_train_clothes
        self.num_test_imgs = num_test_imgs
        self.pid2clothes = pid2clothes
       
    def break_coordinates(self, point):
        if not isinstance(point, str):  # iPanda-50 / Amur Tigers / SealID have an all-NaN bbox column
            return None
        point = [float(e) for e in point.split(",")]
        return point

    def process_root(self):
        script_path = os.path.realpath(__file__)
        script_path = script_path.split("/")[:-4]
        return "/".join(script_path)

    def _process_dir(self, ann_file, num_clothes = 1):
        df = pd.read_csv(ann_file, )
        pid2label = {e: i for i,e in enumerate(df.id.unique())}
        cam2label = {e: i for i,e in enumerate(df.image.unique())}

        num_pids = len(pid2label)
        
        dataset = []
        images_info = []
        pid2clothes = np.zeros((num_pids, num_clothes))
        
        for image, pid, box in zip(df.image, df.id, df.bbox):
            cam_id = cam2label[image]    
            pid = pid2label[pid]
            img = os.path.join(self.dataset_dir, image)
            assert os.path.exists(img), f"Path Doesnt exist {img}"
            box = self.break_coordinates(box)
            dataset.append((img, pid, cam_id, 0, box))
            pid2clothes[pid, 0] = 1
    
        num_imgs = len(dataset)
        return dataset, num_pids, num_imgs, num_clothes, pid2clothes

    def print_stats(self, num_train_pids, num_test_pids, num_train_imgs, num_test_imgs):
        num_total_pids = num_train_pids + num_test_pids
        num_total_imgs = num_train_imgs + num_test_imgs
        num_total_clothes = 0

        logger = logging.getLogger('EVA-attribure')
        logger.info(f"=> {self.dataset} loaded")
        logger.info("Dataset statistics:")
        logger.info("  ----------------------------------------")
        logger.info("  subset   | # ids | # images | # clothes")
        logger.info("  ----------------------------------------")
        logger.info("  train    | {:5d} | {:8d} | {:9d}".format(num_train_pids, num_train_imgs, num_total_clothes))
        logger.info("  test     | {:5d} | {:8d} | {:9d}".format(num_test_pids, num_test_imgs, num_total_clothes))
        logger.info("  ----------------------------------------")
        logger.info("  total    | {:5d} | {:8d} | {:9d}".format(num_total_pids, num_total_imgs, num_total_clothes))
        logger.info("  ----------------------------------------")


    
    

class iPanda_50(BASE):
    def __init__(self, root='data', test_mode=None, **kwargs):
        self.root = root
        self.dataset = 'iPanda-50'
        super().__init__(img_folder=self.dataset, test_mode=test_mode)
        
class Amur_Tigers(BASE):
    def __init__(self, root='data', test_mode=None,  **kwargs):
        self.root = root
        self.dataset = 'Amur Tigers'
        super().__init__(img_folder=self.dataset, test_mode=test_mode)
        
class SealID_full(BASE):
    def __init__(self, root='data', test_mode=None,  **kwargs):
        self.root = root
        self.dataset = 'SealID_full'
        super().__init__(img_folder='SealID', test_mode=test_mode)


class GZCD(BASE):
    def __init__(self, root='data', test_mode=None, **kwargs):
        self.root = root
        self.dataset = 'GZCD'
        super().__init__(img_folder=self.dataset, retain_box=True, test_mode=test_mode)
                                
class Shark_Whale(BASE):
    def __init__(self, root='data', test_mode=None, **kwargs):
        self.root = root
        self.dataset = 'whaleshark.coco'
        super().__init__(img_folder=self.dataset, test_mode=test_mode)
                     
        
class Pigeons(BASE):
    def __init__(self, root='data', test_mode=None, **kwargs):
        self.root = root
        self.dataset = 'Pigeons'
        super().__init__(img_folder=self.dataset, test_mode=test_mode)
                     
class Petface_Dog(BASE):
    def __init__(self, root='data', test_mode=None, **kwargs):
        self.root = root
        self.dataset = 'Petface_dog'
        super().__init__(img_folder='Petface', test_mode=test_mode)
                     
        
            
        
    

            
            
        
    

    