# Animal-ReID


Code for 
- TransReID
- RotTrans
- AdaFreq


## ToDo

- Verify Data splitting 
    Train and Test should not use repeated ID 

- Datasets/VIZ_BODY_PARTS
    Verify parts visualization is correct 

- Verify training code 

- Verify Entrie pipeline for training and testing 

- Verify Split dataset 

- Verify "verify script testing everything"

- Verify evaluation metrics code 
    - verify large dataset and chunking 






### Fixed Evaluations 
- R1_mAP_Aniamls_eval -- > R1_mAP_Animals_eval


srun --pty bash
rsync -a ~/Animal-ReID/ICCV-CSCI-Person-ReID/ucf_output/* ucf2:~/Animal-ReID/ICCV-CSCI-Person-ReID/ucf_output/
rsync -a ~/Animal-ReID/AdaFreq/ucf_output/* ucf2:~/Animal-ReID/AdaFreq/ucf_output/
rsync -a ~/Animal-ReID/RotTrans/ucf_output/* ucf2:~/Animal-ReID/RotTrans/ucf_output/
rsync -a ~/Animal-ReID/TransReID/ucf_output/* ucf2:~/Animal-ReID/TransReID/ucf_output/

