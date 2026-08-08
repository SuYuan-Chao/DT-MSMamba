from networks.model_4 import DualPathModel

def net_factory(net_type="VNet", in_chns=1, class_num=3, mode="train"):
    if net_type == "DualPathModel" and mode == "train":
        net = DualPathModel(in_chns=in_chns, class_num=class_num)
    else:
        raise NotImplementedError('net_type ' + net_type + ' is not implemented')
        
    net = net.cuda()
    return net
