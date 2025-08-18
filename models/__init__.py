from .vgg import *
from .densenet import *
from .resnet import *
from .vgg_pretrained import *

models_dict = {
    'densenet': DenseNet,
    'resnet18': ResNet18,
    'resnet34': ResNet34,
    'resnet50': ResNet50,
    'resnet101': ResNet101,
    'resnet152': ResNet152,
    'vgg11': vgg11_bn,
    'vgg13': vgg13_bn,
    'vgg16': vgg16_bn,
    'vgg19': vgg19_bn,
    'vgg_pre':get_modified_vgg16,
}