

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
    def __init__(self, img_folder=None, **kwargs):

        ann_root = self.process_root()
        ann_file = os.path.join(ann_root, 'Datasets', self.dataset)
        self.dataset_dir = osp.join(self.root, img_folder)

        train_ann = os.path.join(ann_file, 'train.csv')
        test_ann = os.path.join(ann_file, 'test.csv')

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

       

    def process_root(self):
        script_path = os.path.realpath(__file__)
        script_path = script_path.split("/")[:-4]
        return "/".join(script_path)

    def _process_dir(self, ann_file, num_clothes = 1):
        df = pd.read_csv(ann_file, )
        pid2label = {e: i for i,e in enumerate(df.id.unique())}
        num_pids = len(pid2label)
        
        dataset = []
        images_info = []
        pid2clothes = np.zeros((num_pids, num_clothes))
        cam_id = 0 
        for image, pid in zip(df.image, df.id):
            cam_id += 1
            pid = pid2label[pid]
            img = os.path.join(self.dataset_dir, image)
            assert os.path.exists(img)
            dataset.append((img, pid, cam_id, 0, None))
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
    def __init__(self, root='data',  **kwargs):
        self.root = root
        self.dataset = 'iPanda-50'
        super().__init__(img_folder=self.dataset)
        
class Amur_Tigers(BASE):
    def __init__(self, root='data',  **kwargs):
        self.root = root
        self.dataset = 'Amur Tigers'
        super().__init__(img_folder=self.dataset)
        
class GZCD(BASE):
    def __init__(self, root='data',  **kwargs):
        self.root = root
        self.dataset = 'GZCD'
        super().__init__(img_folder=self.dataset)
                
class SealID_full(BASE):
    def __init__(self, root='data',  **kwargs):
        self.root = root
        self.dataset = 'SealID_full'
        super().__init__(img_folder='SealID')
                
class Shark_Whale(BASE):
    def __init__(self, root='data',  **kwargs):
        self.root = root
        self.dataset = 'whaleshark.coco'
        super().__init__(img_folder=self.dataset)
                     
        
        
            
        
    

    