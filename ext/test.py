import sys
import time
sys.path.append(".")
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import numpy as np
from networks.CardioODE_Track import Lagrangian_motion_estimate_net
import SimpleITK as sitk
from data_set.utils import ACDCDataset
import torch

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def load_dec_weights(model, weights):
    print('Resuming net weights from {} ...'.format(weights))
    w_dict = torch.load(weights, weights_only=True)
    model.load_state_dict(w_dict, strict=True)
    return model


def test_Cardiac_Tagging_ME_net(net, \
                                data_root, \
                                model_path, \
                                dst_root, \
                                case='proposed'):
    test_dataset = ACDCDataset(data_path=data_root, data_type='test')
    test_batch_size = 1
    test_set_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=test_batch_size, shuffle=False)
    if not os.path.exists(dst_root): os.makedirs(dst_root)
    if case == 'proposed':
        model = '/pro_new_model.pth'
    else:
        model = '/end_model.pth'

    ME_model = load_dec_weights(net, model_path + model)
    ME_model = ME_model.to(device)
    ME_model.eval()

    sample_times = []
    for i, data in enumerate(test_set_loader):
        name, cine, context, ed_mask, es_mask, es_value = data

        # wrap input data in a Variable object
        cine = cine.to('cuda')
        context = context.to('cuda')
        ed_mask, es_mask = ed_mask.to('cuda'), es_mask.to('cuda')
        cine, context, ed_mask, es_mask = cine.float(), context.float(), ed_mask.float(), es_mask.float()
        x = cine[:, 1:, ::]  # other frames except the 1st frame
        y = cine[:, 0:-1, ::]  # 1st frame also is the reference frame
        shape = x.shape  # batch_size, seq_length, height, width
        seq_length = shape[1]
        height = shape[2]
        width = shape[3]
        x = x.contiguous()
        x = x.view(-1, 1, height, width)  # batch_size * seq_length, channels=1, height, width
        y = y.contiguous()
        y = y.view(-1, 1, height, width)  # batch_size * seq_length, channels=1, height, width
        
        ed_mask_pre = ed_mask
        ed_mask = ed_mask.repeat(1, seq_length, 1, 1).contiguous()
        ed_mask = ed_mask.view(-1, 1, height, width)  # batch_size * seq_length, channels=1, height, width
        
        with torch.no_grad():
            sample_start_time = time.time()
            val_registered_cine1, val_registered_cine2, val_registered_cine1_lag, val_registered_cine2_lag, val_deformation_matrix,\
            val_deformation_matrix_neg, val_deformation_matrix_lag, val_deformation_matrix_lag_neg = ME_model(y, x)
            sample_end_time = time.time()

            mask_cine_lag = net.spatial_transform(ed_mask, val_deformation_matrix_lag)
            mask_cine_lag_sets = []
            for idx in range(1, 4):
                ed_mask_i = (ed_mask == idx).to(torch.float32)
                mask_cine_lag_sets.append(net.spatial_transform(ed_mask_i, val_deformation_matrix_lag))

            sample_duration = sample_end_time - sample_start_time
        if i != 0:
            sample_times.append(sample_duration)

        y = cine[:, -1, ::]  # the last frame
        val_deformation_matrix_lag2d = val_deformation_matrix_lag.permute(0, 2, 3, 1).cpu().detach().numpy()
        val_registered_cine = val_registered_cine1_lag[:,0,::].cpu().detach().numpy()
        val_mask_cine_lag = mask_cine_lag[:,0,::].cpu().detach().numpy().round()

        val_deformation_matrix_lag0 = torch.cat((val_deformation_matrix_lag[:,0,::], y), dim=0)
        val_deformation_matrix_lag0 = val_deformation_matrix_lag0.cuda()
        val_deformation_matrix_lag0 = val_deformation_matrix_lag0.cpu().detach().numpy()

        val_deformation_matrix_lag1 = torch.cat((val_deformation_matrix_lag[:, 1, ::], y), dim=0)
        val_deformation_matrix_lag1 = val_deformation_matrix_lag1.cuda()
        val_deformation_matrix_lag1 = val_deformation_matrix_lag1.cpu().detach().numpy()

        file_path = name[0]
        file_name = os.path.basename(file_path)
        file_name_path = os.path.splitext(file_path)[0]
        file_name_path = os.path.splitext(file_name_path)[0]
        replace_path = file_name_path.replace('test', 'test_results')
        if not os.path.exists(replace_path): os.makedirs(replace_path)


        cine_image = sitk.ReadImage(file_path)
        spacing1 = cine_image.GetSpacing()
        origin1 = cine_image.GetOrigin()
        direction1 = cine_image.GetDirection()

        cine_img = sitk.GetImageFromArray(val_registered_cine)
        cine_img.SetSpacing(spacing1)
        cine_img.SetDirection(direction1)
        cine_img.SetOrigin(origin1)
        sitk.WriteImage(cine_img, os.path.join(replace_path, file_name))

        val_deformation_matrix_lag_img0 = sitk.GetImageFromArray(val_deformation_matrix_lag0)
        val_deformation_matrix_lag_img0.SetSpacing(spacing1)
        val_deformation_matrix_lag_img0.SetOrigin(origin1)
        val_deformation_matrix_lag_img0.SetDirection(direction1)
        sitk.WriteImage(val_deformation_matrix_lag_img0, os.path.join(replace_path, 'deformation_matrix_x.nii.gz'))

        val_deformation_matrix_lag_img1 = sitk.GetImageFromArray(val_deformation_matrix_lag1)
        val_deformation_matrix_lag_img1.SetSpacing(spacing1)
        val_deformation_matrix_lag_img1.SetOrigin(origin1)
        val_deformation_matrix_lag_img1.SetDirection(direction1)
        sitk.WriteImage(val_deformation_matrix_lag_img1, os.path.join(replace_path, 'deformation_matrix_y.nii.gz'))

        val_deformation_matrix_lag2d_img = sitk.GetImageFromArray(val_deformation_matrix_lag2d)
        sitk.WriteImage(val_deformation_matrix_lag2d_img, os.path.join(replace_path, 'deformation_matrix_lag2d.nii.gz'))

        val_mask_cine_lag = sitk.GetImageFromArray(val_mask_cine_lag)
        val_mask_cine_lag.SetSpacing(spacing1)
        val_mask_cine_lag.SetOrigin(origin1)
        val_mask_cine_lag.SetDirection(direction1)
        sitk.WriteImage(val_mask_cine_lag, os.path.join(replace_path, 'mask_cine_lag.nii.gz'))



if __name__ == '__main__':
    # data loader
    data_path_root = './database/'

    patch_size = 8
    depths = 4
    # proposed model
    vol_size = (160, 160)
    nf_enc = [16, 32, 32, 32]
    nf_dec = [32, 32, 32, 32]

    inverse = True
    int_steps = 3
    time_emb_dim = 32
    net = Lagrangian_motion_estimate_net(vol_size, patch_size, nf_enc, nf_dec, time_emb_dim=time_emb_dim,
                                         int_steps=int_steps, depths=depths,
                                         inverse=inverse)
    
    test_model_path = './models/CardioODE_Track/'
    dst_root = './database/'
    if not os.path.exists(dst_root): os.mkdir(dst_root)

    test_Cardiac_Tagging_ME_net(net=net,
                                data_root=data_path_root,
                                model_path=test_model_path,
                                dst_root=dst_root,
                                case='choosed')










