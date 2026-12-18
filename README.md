# Animal-ReID


Code for 
- TransReID
- RotTrans
- AdaFreq


## ToDo

- Datasets/Animal_Parts/VIZ_BODY_PARTS
    Verify parts visualization is correct 

- Verify training code 

- Verify Entrie pipeline for training and testing 


- Verify "verify script testing everything"






### Fixed Evaluations 
- R1_mAP_Aniamls_eval -- > R1_mAP_Animals_eval


srun --pty bash
rsync -a ~/Animal-ReID/ICCV-CSCI-Person-ReID/ucf_output/* ucf2:~/Animal-ReID/ICCV-CSCI-Person-ReID/ucf_output/
rsync -a ~/Animal-ReID/AdaFreq/ucf_output/* ucf2:~/Animal-ReID/AdaFreq/ucf_output/
rsync -a ~/Animal-ReID/RotTrans/ucf_output/* ucf2:~/Animal-ReID/RotTrans/ucf_output/
rsync -a ~/Animal-ReID/TransReID/ucf_output/* ucf2:~/Animal-ReID/TransReID/ucf_output/


rsync -a ucf0:~/Animal-ReID/ICCV-CSCI-Person-ReID/ucf_output/* ~/Animal-ReID/ICCV-CSCI-Person-ReID/ucf_output/
rsync -a ucf0:~/Animal-ReID/AdaFreq/ucf_output/* ~/Animal-ReID/AdaFreq/ucf_output/
rsync -a ucf0:~/Animal-ReID/RotTrans/ucf_output/* ~/Animal-ReID/RotTrans/ucf_output/
rsync -a ucf0:~/Animal-ReID/TransReID/ucf_output/* ~/Animal-ReID/TransReID/ucf_output/


