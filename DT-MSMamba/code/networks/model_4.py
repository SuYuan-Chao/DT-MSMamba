import torch
import torch.nn as nn
from networks.Unet_2 import UNet_DS
from networks.Mamba_1 import VSSM


class StandardUNet(nn.Module):
    def __init__(self, in_chns, class_num):
        super(StandardUNet, self).__init__()
        self.unet_ds = UNet_DS(in_chns=in_chns, class_num=class_num)
    def forward(self, x):
        outputs = self.unet_ds(x)
        main_output = outputs[0]
        aux_output1 = outputs[1] 
        return main_output, aux_output1

class MambaUNet(nn.Module):
    def __init__(self, in_chns, class_num):
        super(MambaUNet, self).__init__()
        self.vssm = VSSM(
            patch_size=4, 
            in_chans=in_chns, 
            num_classes=class_num,
            depths=[2, 2, 9, 2], 
            dims=[96, 192, 384, 768] 
        )
    def forward(self, x):
        outputs = self.vssm(x)
        main_output = outputs[0]
        aux_output1 = outputs[1] 
        return main_output, aux_output1

class DualPathModel(nn.Module):
    def __init__(self, in_chns, class_num, **kwargs):
        super(DualPathModel, self).__init__()
        self.unet_branch = StandardUNet(in_chns, class_num)
        self.mamba_branch = MambaUNet(in_chns, class_num)
    def forward(self, x):
        unet_main, unet_aux1 = self.unet_branch(x)
        mamba_main, mamba_aux1 = self.mamba_branch(x)
        return unet_main, mamba_main, unet_aux1, mamba_aux1

