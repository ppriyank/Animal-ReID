## Setup 

Do Git Clone 
`git clone git@github.com:ppriyank/ICCV-CSCI-Person-ReID.git`

```
conda create --name pathak2 python=3.8
conda activate pathak2

python3 -m pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu117

python -m pip install timm==0.9.7 matplotlib tensorboardX Ninja decord gdown termcolor scikit-learn tabulate tensorboard lmdb yacs pandas 
python -m pip install einops albumentations h5py scipy torchcontrib

python -m pip install openmim
mim install 'mmcv==2.0.0'
mim install 'mmengine'
mim install 'mmagic'

python -m pip install pytorch-msssim jpeg4py transformers==4.30.0
python -m pip install torchinfo utilss scikit-learn grad-cam seaborn

python -m pip install transformers --upgrade
python -m pip install diffusers==0.24.0 fastreid
python -m pip install --upgrade timm
```


```
conda create --name pathak2 python=3.10
conda activate pathak2

python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu132
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126

python -m pip install timm==0.9.7 matplotlib tensorboardX Ninja decord gdown termcolor scikit-learn tabulate tensorboard lmdb yacs pandas einops albumentations h5py scipy torchcontrib

python -m pip install "setuptools<82"

python -m pip install openmim
mim install 'mmcv==2.0.0'
mim install 'mmcv==2.1.0'

mim install 'mmengine'
mim install 'mmagic'

python -m pip install pytorch-msssim jpeg4py transformers==4.30.0 torchinfo utilss scikit-learn grad-cam seaborn

python -m pip install transformers --upgrade
python -m pip install diffusers==0.24.0 fastreid
python -m pip install --upgrade timm
python -m pip install numpy==1.26 bytecode
```
