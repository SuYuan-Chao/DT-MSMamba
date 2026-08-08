import os
import sys
from tqdm import tqdm
from tensorboardX import SummaryWriter
import shutil
import warnings
warnings.filterwarnings('ignore')
import argparse
import logging
import torch 
import torch.nn as nn
from torch.nn.modules.loss import CrossEntropyLoss
import torch.optim as optim
from torchvision import transforms
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image
import random 
import numpy as np 

# ==================================================================
# 导入外部模块
# ==================================================================
from utils import ramps_1, losses_2, metrics_3, test_patch_4
from dataloaders.dataset import *
from networks.net_factory_5 import net_factory 

# ==================================================================
# 参数配置
# ==================================================================
parser = argparse.ArgumentParser()
parser.add_argument('--dataset_name', type=str, default='LA', help='Pancreas_CT,LA')
parser.add_argument('--root_path', type=str, default='../', help='Name of Dataset')
parser.add_argument('--exp', type=str, default='DT-MSMamba_Final', help='exp_name')
parser.add_argument('--model', type=str, default='DualPathModel', help='model_name')
parser.add_argument('--max_iteration', type=int, default=15000, help='maximum iteration to train')
parser.add_argument('--max_samples', type=int, default=80, help='maximum samples to train')
parser.add_argument('--labeled_bs', type=int, default=2, help='batch_size of labeled data per gpu')
parser.add_argument('--batch_size', type=int, default=4, help='batch_size of labeled data per gpu')
parser.add_argument('--base_lr', type=float, default=0.001, help='maximum epoch number to train') 
parser.add_argument('--deterministic', type=int, default=1, help='whether use deterministic training')
parser.add_argument('--labelnum', type=int, default=16, help='trained samples')
parser.add_argument('--seed', type=int, default=1337, help='random seed')
parser.add_argument('--gpu', type=str, default='0', help='GPU to use')
parser.add_argument('--consistency', type=float, default=1, help='consistency_weight')
parser.add_argument('--consistency_rampup', type=float, default=40.0, help='consistency_rampup')
parser.add_argument('--temperature', type=float, default=0.1, help='temperature of sharpening')
parser.add_argument('--lamda', type=float, default=0.5, help='weight to balance all losses')
parser.add_argument('--noise_std', type=float, default=0.1, help='std for noise')
parser.add_argument('--aux_weight', type=float, default=0.4, help='weight for auxiliary loss') 
parser.add_argument('--warmup_steps', type=int, default=500, help='number of warmup steps')

args = parser.parse_args()


os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
snapshot_path = args.root_path + "model/{}_{}_{}_labeled/{}".format(args.dataset_name, args.exp, args.labelnum, args.model)
num_classes = 2

if args.dataset_name == "LA":
    patch_size = (112, 112, 80)
    args.root_path = args.root_path + 'data/LA'
    args.max_samples = 80
elif args.dataset_name == "Pancreas_CT":
    patch_size = (96, 96, 96)
    args.root_path = args.root_path + 'data/Pancreas'
    args.max_samples = 62

train_data_path = args.root_path
labeled_bs = args.labeled_bs
max_iterations = args.max_iteration
base_lr = args.base_lr

if args.deterministic:
    cudnn.benchmark = False
    cudnn.deterministic = True
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)


def get_current_consistency_weight(epoch):
    return args.consistency * ramps_1.sigmoid_rampup(epoch, args.consistency_rampup)

def sharpening(P):
    T = 1 / args.temperature
    P_sharpen = P ** T / (P ** T + (1 - P) ** T)
    return P_sharpen

def add_noise(img, noise_std=0.1):
    noise = torch.randn_like(img) * noise_std
    return img + noise

def compute_entropy(p):
    entropy = -torch.sum(p * torch.log(p + 1e-6), dim=1, keepdim=True)
    return entropy

def update_ema_variables(model, ema_model, alpha, global_step):
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(1 - alpha, param.data)

def calculate_weighted_consistency(pred_log_prob, pred_prob, consensus):
    """ 计算加权一致性损失 (Mutual Learning for CAPA) """
    kl_distance = nn.KLDivLoss(reduction='none')
    variance = torch.sum(kl_distance(torch.log(pred_prob + 1e-8), consensus), dim=1, keepdim=True)
    exp_variance = torch.exp(-variance)
    dist = (pred_prob - consensus) ** 2
    loss = torch.mean(dist * exp_variance) / (torch.mean(exp_variance) + 1e-8) + torch.mean(variance)
    return loss

def compute_multi_scale_supervised_loss(outputs_list, target, criterion_ce, criterion_dice, weights=[1.0, 0.8, 0.5, 0.3]):
    total_loss = 0.0
    for i, pred in enumerate(outputs_list):
        if i >= len(weights): break
        pred_softmax = torch.softmax(pred, dim=1)
        loss_ce = criterion_ce(pred, target.long())
        loss_dice = criterion_dice(pred_softmax, target.unsqueeze(1))
        scale_loss = 0.5 * (loss_ce + loss_dice)
        total_loss += weights[i] * scale_loss
    return total_loss


if __name__ == "__main__":
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)
    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    def create_model(ema=False):
        net = net_factory(net_type=args.model, in_chns=1, class_num=num_classes, mode="train")
        model = net.cuda()
        if ema:
            for param in model.parameters():
                param.detach_()
        return model


    model = create_model(ema=False)
    teacher_model_1 = create_model(ema=True)
    teacher_model_2 = create_model(ema=True)
    

    if args.dataset_name == "LA":
        db_train = LAHeart_no_read(base_dir=train_data_path, split='train', transform=transforms.Compose([RandomRotFlip(), RandomCrop(patch_size), ToTensor()]))
    elif args.dataset_name == "Pancreas_CT":
        db_train = Pancreas_no_read(base_dir=train_data_path, split='train', transform=transforms.Compose([RandomCrop(patch_size), ToTensor()]))
    
    labelnum = args.labelnum
    labeled_idxs = list(range(labelnum))
    unlabeled_idxs = list(range(labelnum, args.max_samples))
    batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, args.batch_size, args.batch_size - labeled_bs)
    
    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)
    
    trainloader = DataLoader(db_train, batch_sampler=batch_sampler, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)

    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)
    writer = SummaryWriter(snapshot_path + '/log')
    

    image_save_path = os.path.join(snapshot_path, "images")
    os.makedirs(image_save_path, exist_ok=True)
    

    MSE_cri = losses_2.mse_loss 
    ce_loss = CrossEntropyLoss() 
    dice_loss = losses_2.DiceLoss(num_classes) 
    
    iter_num, best_dice = 0, 0
    max_epoch = max_iterations // len(trainloader) + 1
    lr_ = base_lr
    iterator = tqdm(range(max_epoch), ncols=70)


    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(trainloader):

            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()
            
            labeled_volume = volume_batch[:args.labeled_bs]
            labeled_label = label_batch[:args.labeled_bs]
            unlabeled_volume = volume_batch[args.labeled_bs:]

            lam = np.random.beta(0.5, 0.5) 
            mix_volume = lam * unlabeled_volume + (1 - lam) * labeled_volume
            
            volume_batch_all = torch.cat([labeled_volume, unlabeled_volume, mix_volume], dim=0)       
            
            model.train()

            out_cnn_list, out_mamba_list = model(volume_batch_all)

            unlabeled_volume_noised = add_noise(unlabeled_volume, args.noise_std)

            with torch.no_grad():
                # Teacher 1
                t1_out_cnn_list, t1_out_mamba_list = teacher_model_1(unlabeled_volume_noised)
                t1_dp0 = (torch.softmax(t1_out_cnn_list[0], dim=1) + torch.softmax(t1_out_mamba_list[0], dim=1)) / 2.0
                t1_entropy = compute_entropy(t1_dp0)

                # Teacher 2
                t2_out_cnn_list, t2_out_mamba_list = teacher_model_2(unlabeled_volume_noised)
                t2_dp0 = (torch.softmax(t2_out_cnn_list[0], dim=1) + torch.softmax(t2_out_mamba_list[0], dim=1)) / 2.0
                t2_entropy = compute_entropy(t2_dp0)


                weight1 = torch.exp(-t1_entropy)
                weight2 = torch.exp(-t2_entropy)
                weight_sum = weight1 + weight2 + 1e-6
                w1_norm = weight1 / weight_sum
                w2_norm = weight2 / weight_sum
                
                best_soft_target = w1_norm * t1_dp0 + w2_norm * t2_dp0
                
                P_average_hard = torch.argmax(sharpening(best_soft_target), dim=1)


            ds_weights = [1.0, 0.8, 0.5, 0.3] 


            cnn_labeled_list = [out[:args.labeled_bs] for out in out_cnn_list]
            mamba_labeled_list = [out[:args.labeled_bs] for out in out_mamba_list]
            
            loss_sup_cnn = compute_multi_scale_supervised_loss(cnn_labeled_list, labeled_label, ce_loss, dice_loss, weights=ds_weights)
            loss_sup_mamba = compute_multi_scale_supervised_loss(mamba_labeled_list, labeled_label, ce_loss, dice_loss, weights=ds_weights)
            supervised_loss = loss_sup_cnn + loss_sup_mamba

            loss_semi = 0.0
            P_hard_float_orig = P_average_hard.float().unsqueeze(1) # [B, 1, H, W, D]
            

            for i in range(len(out_cnn_list)):
                if i >= len(ds_weights): break
                
                dp_i_cnn_mix = out_cnn_list[i][args.labeled_bs*2:]
                dp_i_mamba_mix = out_mamba_list[i][args.labeled_bs*2:]
                
                target_spatial_size = dp_i_cnn_mix.shape[2:]
                

                if P_hard_float_orig.shape[2:] != target_spatial_size:
                    P_hard_float_i = torch.nn.functional.interpolate(P_hard_float_orig, size=target_spatial_size, mode='nearest')
                else:
                    P_hard_float_i = P_hard_float_orig
                    
                P_hard_ce_i = P_hard_float_i.squeeze(1).long()
                P_hard_dice_i = P_hard_float_i.long()

                avg_mix_prob_i = (torch.softmax(dp_i_cnn_mix, dim=1) + torch.softmax(dp_i_mamba_mix, dim=1)) / 2.0
                

                mix_entropy_i = compute_entropy(avg_mix_prob_i)
                

                spatial_weight_i = torch.exp(-mix_entropy_i).squeeze(1) # [B, H, W, D]
                

                ce_loss_none = nn.CrossEntropyLoss(reduction='none')
                
                raw_ce_c = ce_loss_none(dp_i_cnn_mix, P_hard_ce_i)
                loss_mix_ce_c = torch.mean(raw_ce_c * spatial_weight_i) 
                loss_mix_dice_c = dice_loss(torch.softmax(dp_i_cnn_mix, dim=1), P_hard_dice_i)
                
                raw_ce_m = ce_loss_none(dp_i_mamba_mix, P_hard_ce_i)
                loss_mix_ce_m = torch.mean(raw_ce_m * spatial_weight_i) 
                loss_mix_dice_m = dice_loss(torch.softmax(dp_i_mamba_mix, dim=1), P_hard_dice_i)
                
                scale_loss_semi = 0.5 * (loss_mix_ce_c + loss_mix_dice_c + loss_mix_ce_m + loss_mix_dice_m)
                loss_semi += ds_weights[i] * scale_loss_semi


            dp0_cnn_u = out_cnn_list[0][args.labeled_bs : args.labeled_bs*2]
            dp0_mamba_u = out_mamba_list[0][args.labeled_bs : args.labeled_bs*2]
            
            pred_cnn_u_s = torch.softmax(dp0_cnn_u, dim=1)
            pred_mamba_u_s = torch.softmax(dp0_mamba_u, dim=1)

            loss_c_cnn = MSE_cri(pred_cnn_u_s, best_soft_target)
            loss_c_mamba = MSE_cri(pred_mamba_u_s, best_soft_target)
            loss_conssi_unlabeled = (loss_c_cnn + loss_c_mamba) / 2.0
            

            student_consensus = (pred_cnn_u_s + pred_mamba_u_s) / 2.0
            student_consensus = student_consensus.detach()
            
            loss_mutual_cnn = calculate_weighted_consistency(None, pred_cnn_u_s, student_consensus)
            loss_mutual_mamba = calculate_weighted_consistency(None, pred_mamba_u_s, student_consensus)
            loss_mutual_total = (loss_mutual_cnn + loss_mutual_mamba) / 2.0
            

            with torch.no_grad():
                sharp_cnn = sharpening(pred_cnn_u_s).detach()
                sharp_mamba = sharpening(pred_mamba_u_s).detach()
            loss_sharp = 0.5 * (MSE_cri(pred_cnn_u_s, sharp_cnn) + MSE_cri(pred_mamba_u_s, sharp_mamba))


            consistency_weight = get_current_consistency_weight(iter_num // 150)
            loss_consistency_all = loss_conssi_unlabeled + loss_sharp + loss_mutual_total
            
            loss = supervised_loss + args.lamda * loss_semi + consistency_weight * loss_consistency_all

            if iter_num < args.warmup_steps:
                lr_ = base_lr * (iter_num / args.warmup_steps)
            else:
                lr_ = base_lr * (1.0 - (iter_num - args.warmup_steps) / (max_iterations - args.warmup_steps)) ** 0.9
            
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num = iter_num + 1
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=20, norm_type=2)
            optimizer.step()

            update_ema_variables(model, teacher_model_1, 0.99, iter_num)
            update_ema_variables(model, teacher_model_2, 0.999, iter_num)


            if iter_num % 200 == 0:
                logging.info('iteration %d : loss: %03f, loss_s: %03f, loss_semi: %03f, loss_c: %03f' % (
                iter_num, loss, supervised_loss, loss_semi, loss_conssi_unlabeled))
                writer.add_scalar('Loss/Total_Loss', loss, iter_num)
                writer.add_scalar('Loss/Supervised_Loss', supervised_loss, iter_num)
                writer.add_scalar('Loss/Semi_Loss', loss_semi, iter_num)
                writer.add_scalar('Loss/Consistency_Loss', loss_conssi_unlabeled, iter_num)

            if iter_num % 500 == 0:
                slice_idx = slice(20, 61, 10) 

                image_l = labeled_volume[0, 0:1, :, :, slice_idx].permute(3, 0, 1, 2).repeat(1, 3, 1, 1)
                grid_image_l = make_grid(image_l, 5, normalize=True)
                writer.add_image('train/Image_Labeled', grid_image_l, iter_num)

                image_gt = labeled_label[0, :, :, slice_idx].unsqueeze(0).permute(3, 0, 1, 2).repeat(1, 3, 1, 1).float() * 100
                grid_image_gt = make_grid(image_gt, 5, normalize=False)
                writer.add_image('train/GroundTruth', grid_image_gt, iter_num)
                
                with torch.no_grad():

                    avg_logits_u = (dp0_cnn_u + dp0_mamba_u) / 2
                    avg_pred_u = torch.argmax(avg_logits_u, dim=1, keepdim=True).float()
                    image_pred_u = avg_pred_u[0, 0:1, :, :, slice_idx].permute(3, 0, 1, 2).repeat(1, 3, 1, 1) * 100
                    grid_image_pred_u = make_grid(image_pred_u, 5, normalize=False)
                    writer.add_image('train/Prediction_Unlabeled', grid_image_pred_u, iter_num)


            if iter_num % 200 == 0:
                model.eval()
                if args.dataset_name == "LA":
                    dice_sample = test_patch_4.var_all_case(model, num_classes=num_classes, patch_size=patch_size, stride_xy=18, stride_z=4, dataset_name='LA')
                elif args.dataset_name == "Pancreas_CT":
                    dice_sample = test_patch_4.var_all_case(model, num_classes=num_classes, patch_size=patch_size, stride_xy=32, stride_z=32, dataset_name='Pancreas_CT')
                
                if dice_sample > best_dice:
                    best_dice = dice_sample
                    save_mode_path = os.path.join(snapshot_path, 'iter_{}_dice_{}.pth'.format(iter_num, best_dice))
                    save_best_path = os.path.join(snapshot_path, '{}_best_model.pth'.format(args.model))
                    torch.save(model.state_dict(), save_mode_path)
                    torch.save(model.state_dict(), save_best_path)
                    logging.info("save best model to {}".format(save_mode_path))
                writer.add_scalar('Var_dice/Dice', dice_sample, iter_num)
                writer.add_scalar('Var_dice/Best_dice', best_dice, iter_num)
                model.train()

            if iter_num >= max_iterations:
                save_mode_path = os.path.join(snapshot_path, 'iter_' + str(iter_num) + '.pth')
                torch.save(model.state_dict(), save_mode_path)
                logging.info("save model to {}".format(save_mode_path))
                print('best_dice',best_dice)
                break
        if iter_num >= max_iterations:
            iterator.close()
            break
    writer.close()