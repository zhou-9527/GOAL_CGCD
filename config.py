import os

# -----------------
# PROJECT ROOT
# -----------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# -----------------
# DATASET ROOTS
# -----------------
# You can either edit these paths directly or set the corresponding
# environment variables before running the scripts.
cifar_10_root = os.environ.get('CIFAR10_ROOT', '/path/to/cifar-10-python')
cifar_100_root = os.environ.get('CIFAR100_ROOT', '/path/to/cifar-100-python')
tiny_imagenet_root = os.environ.get('TINY_IMAGENET_ROOT', '/path/to/tiny-imagenet-200')
cub_root = os.environ.get('CUB_ROOT', '/path/to/CUB')
aircraft_root = os.environ.get('AIRCRAFT_ROOT', '/path/to/fgvc_aircraft')
car_root = os.environ.get('CARS_ROOT', '/path/to/stanford_cars')
herbarium_dataroot = os.environ.get('HERBARIUM_ROOT', '/path/to/herbarium_19')
imagenet_root = os.environ.get('IMAGENET_ROOT', '/path/to/imagenet')

# OSR split directory. By default, use the splits included in this repository.
osr_split_dir = os.environ.get('OSR_SPLIT_DIR', os.path.join(PROJECT_ROOT, 'ssb_splits'))

# -----------------
# OTHER PATHS
# -----------------
dino_pretrain_path = os.environ.get(
    'DINO_PRETRAIN_PATH',
    os.path.join(PROJECT_ROOT, 'pretrained', 'dino_vitbase16_pretrain.pth'),
)
feature_extract_dir = os.environ.get('FEATURE_EXTRACT_DIR', os.path.join(PROJECT_ROOT, 'feature_extract_dir'))

# All logs and checkpoints are saved under the current repository by default:
#   <PROJECT_ROOT>/log_offline/...
#   <PROJECT_ROOT>/log_online/...
exp_root_happy = os.environ.get('EXP_ROOT_HAPPY', os.path.join(PROJECT_ROOT, 'log'))
