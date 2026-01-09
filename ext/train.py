import sys
sys.path.append(".")
import os, time
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch
import torch.optim as optim
from networks.CardioODE_Track import Lagrangian_motion_estimate_net
from losses.train_loss import VM_diffeo_loss, NCC
import numpy as np
from data_set.utils import ACDCDataset
from torch.utils.tensorboard import SummaryWriter
import random

def same_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark =False
    torch.backends.cudnn.deterministic = True

same_seeds(24)



def train_Cardiac_Tagging_ME_net(net, \
                                 data_root, \
                                 batch_size, \
                                 n_epochs, \
                                 learning_rate, \
                                 model_path, \
                                 kl_loss, \
                                 recon_loss, \
                                 smoothing_loss,
                                 steps_per_epoch=100):
    net.train()
    net.cuda()
    net = net.float()

    optimizer = optim.Adam(net.parameters(), lr=learning_rate)

    training_start_time = time.time()

    val_dataset = ACDCDataset(data_path=data_root, data_type='val')
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    epoch_loss = 0
    train_loss = 0
    epoch_rec_loss = 0
    epoch_rec_lag_loss = 0
    epoch_smoothing_loss = 0
    epoch_smoothing_loss_neg = 0
    epoch_smoothing_lag_loss = 0
    epoch_smoothing_lag_loss_neg = 0

    for outer_epoch in range(n_epochs):
        # print training log
        print("epochs = ", outer_epoch)
        print("." * 50)
        train_dataset = ACDCDataset(data_path=data_root, data_type='train', random_remove=False)
        train_loader = iter(torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True))

        epoch_loss_0 = 0
        epoch_rec_loss_0 = 0
        epoch_rec_lag_loss_0 = 0
        epoch_smoothing_loss_0 = 0
        epoch_smoothing_loss_neg_0 = 0
        epoch_smoothing_lag_loss_0 = 0
        epoch_smoothing_lag_loss_neg_0 = 0

        for step in range(steps_per_epoch):
            name, cine, context = next(train_loader)
            cine = cine.to('cuda')
            cine = cine.float()
            x = cine[:, 1:, ::]  # other frames except the 1st frame
            y = cine[:, 0:-1, ::]  # 1st frame also is the reference frame

            shape = x.shape  # batch_size, seq_length, height, width
            batch_size = shape[0]
            seq_length = shape[1]
            height = shape[2]
            width = shape[3]
            x = x.contiguous()
            x = x.view(-1, 1, height, width)  # batch_size * seq_length, channels=1, height, width
            y = y.contiguous()
            y = y.view(-1, 1, height, width)  # batch_size * seq_length, channels=1, height, width
            optimizer.zero_grad()
            registered_cine1, registered_cine2, registered_cine1_lag, registered_cine2_lag, deformation_matrix, \
                deformation_matrix_neg, deformation_matrix_lag, deformation_matrix_lag_neg = net(y, x)
            train_smoothing_loss = smoothing_loss(deformation_matrix)
            train_smoothing_loss_neg = smoothing_loss(deformation_matrix_neg)
            train_smoothing_loss_lag = smoothing_loss(deformation_matrix_lag)
            train_smoothing_loss_lag_neg = smoothing_loss(deformation_matrix_lag_neg)

            a = 5
            b = 1
            c = 5
            training_loss = c * recon_loss(x, registered_cine1) + c * recon_loss(y, registered_cine2) \
                            + c * recon_loss(x, registered_cine1_lag) + c * recon_loss(y, registered_cine2_lag)\
                            + a * train_smoothing_loss + a * train_smoothing_loss_neg + b * train_smoothing_loss_lag \
                             + b * train_smoothing_loss_lag_neg

            if training_loss == float('nan'):
                print('loss is too large or nan, stop training!')
                print(name)
                break

            training_loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0, norm_type=2)
            optimizer.step()
            
            epoch_loss_0 += training_loss.item()
            epoch_rec_loss_0 += c * recon_loss(x, registered_cine1).item()
            epoch_rec_loss_0 += c * recon_loss(y, registered_cine2).item()
            epoch_rec_lag_loss_0 += c * recon_loss(x, registered_cine1_lag).item()
            epoch_rec_lag_loss_0 += c * recon_loss(y, registered_cine2_lag).item()
            epoch_smoothing_loss_0 += a * train_smoothing_loss.item()
            epoch_smoothing_loss_neg_0 += a * train_smoothing_loss_neg.item()
            epoch_smoothing_lag_loss_0 += b * train_smoothing_loss_lag.item()
            epoch_smoothing_lag_loss_neg_0 += b * train_smoothing_loss_lag_neg.item()

        epoch_loss_0 = epoch_loss_0 / steps_per_epoch
        epoch_rec_loss_0 = epoch_rec_loss_0 / steps_per_epoch
        epoch_rec_lag_loss_0 = epoch_rec_lag_loss_0 / steps_per_epoch
        epoch_smoothing_loss_0 = epoch_smoothing_loss_0 / steps_per_epoch
        epoch_smoothing_loss_neg_0 = epoch_smoothing_loss_neg_0 / steps_per_epoch
        epoch_smoothing_lag_loss_0 = epoch_smoothing_lag_loss_0 / steps_per_epoch
        epoch_smoothing_lag_loss_neg_0 = epoch_smoothing_lag_loss_neg_0 / steps_per_epoch

        epoch_loss += epoch_loss_0
        epoch_rec_loss += epoch_rec_loss_0
        epoch_rec_lag_loss += epoch_rec_lag_loss_0
        epoch_smoothing_loss += epoch_smoothing_loss_0
        epoch_smoothing_loss_neg += epoch_smoothing_loss_neg_0
        epoch_smoothing_lag_loss += epoch_smoothing_lag_loss_0
        epoch_smoothing_lag_loss_neg += epoch_smoothing_lag_loss_neg_0

        train_loss = epoch_loss / (outer_epoch + 1)
        train_rec_loss = epoch_rec_loss / (outer_epoch + 1)
        train_rec_lag_loss = epoch_rec_lag_loss / (outer_epoch + 1)
        train_smoothing_loss = epoch_smoothing_loss / (outer_epoch + 1)
        train_smoothing_loss_neg = epoch_smoothing_loss_neg / (outer_epoch + 1)
        train_smoothing_lag_loss = epoch_smoothing_lag_loss / (outer_epoch + 1)
        train_smoothing_lag_loss_neg = epoch_smoothing_lag_loss_neg / (outer_epoch + 1)
        print(
            "training loss: {:.6f}, train_rec_loss: {:.6f}, train_rec_lag_loss: {:.6f}, train_smoothing_loss: {:.6f}, train_smoothing_loss_neg: {:.6f}, train_smoothing_lag_loss: {:.6f}, train_smoothing_lag_loss_neg: {:.6f}".format(
                train_loss, train_rec_loss, train_rec_lag_loss, train_smoothing_loss, train_smoothing_loss_neg,train_smoothing_lag_loss, train_smoothing_lag_loss_neg))
        writer.add_scalar('training loss', train_loss, outer_epoch)
        if (outer_epoch) % 20 == 0:
            torch.save(net.state_dict(),
                       os.path.join(model_path, '{:d}_{:.4f}_model.pth'.format(outer_epoch, epoch_loss)))

        # when the epoch is over do a pass on the validation set
        total_val_loss = 0
        total_val_recon_cine1_loss = 0
        total_val_recon_cine2_loss = 0
        total_val_smoothing_loss = 0
        total_val_smoothing_loss_lag = 0
        with torch.no_grad():
            for data in val_loader:
                name, cine, context = data
                val_batch_num_0 = cine.shape
                val_batch_num = val_batch_num_0[0]
                cine = cine.to('cuda')
                cine = cine.float()
                x = cine[:, 1:, ::]  # other frames except the 1st frame
                y = cine[:, 0:-1, ::]  # 1st frame also is the reference frame

                shape = x.shape  # batch_size, seq_length, height, width
                batch_size = shape[0]
                seq_length = shape[1]
                height = shape[2]
                width = shape[3]
                x = x.contiguous()
                x = x.view(-1, 1, height, width)  # batch_size * seq_length, channels=1, height, width
                y = y.contiguous()
                y = y.view(-1, 1, height, width)  # batch_size * seq_length, channels=1, height, width

                val_registered_cine1, val_registered_cine2, val_registered_cine1_lag, val_registered_cine2_lag, val_deformation_matrix, \
                    val_deformation_matrix_neg, val_deformation_matrix_lag, val_deformation_matrix_lag_neg = net(y, x)

                a = 5
                b = 1
                c = 5

                val_recon_cine1_loss = c * recon_loss(x, val_registered_cine1) + c * recon_loss(x, val_registered_cine1_lag)
                val_recon_cine2_loss = c * recon_loss(y, val_registered_cine2) + c * recon_loss(y, val_registered_cine2_lag)
                val_smoothing_loss = a * smoothing_loss(val_deformation_matrix) + a * smoothing_loss(val_deformation_matrix_neg)
                val_smoothing_loss_lag = b * smoothing_loss(val_deformation_matrix_lag) + b * smoothing_loss(val_deformation_matrix_lag_neg)
                val_loss = val_recon_cine1_loss + val_recon_cine2_loss + val_smoothing_loss + val_smoothing_loss_lag

                val_recon_cine1_loss = val_recon_cine1_loss / val_batch_num
                val_recon_cine2_loss = val_recon_cine2_loss / val_batch_num
                val_smoothing_loss = val_smoothing_loss / val_batch_num
                val_smoothing_loss_lag = val_smoothing_loss_lag / val_batch_num
                val_loss = val_loss / val_batch_num

                total_val_loss += val_loss.item()
                total_val_recon_cine1_loss += val_recon_cine1_loss.item()
                total_val_recon_cine2_loss += val_recon_cine2_loss.item()
                total_val_smoothing_loss += val_smoothing_loss.item()
                total_val_smoothing_loss_lag += val_smoothing_loss_lag.item()

        val_epoch_loss = total_val_loss / len(val_loader)
        val_epoch_recon_cine1_loss = total_val_recon_cine1_loss / len(val_loader)
        val_epoch_recon_cine2_loss = total_val_recon_cine2_loss / len(val_loader)
        val_epoch_smoothing_loss = total_val_smoothing_loss / len(val_loader)
        val_epoch_smoothing_lag_loss = total_val_smoothing_loss_lag / len(val_loader)
        print(
            "validation loss: {:.6f}, val_rec_loss1: {:.6f}, val_rec_loss2: {:.6f}, val_smoothing_loss: {:.6f}, val_smoothing_lag_loss: {:.6f}".format(
                val_epoch_loss, val_epoch_recon_cine1_loss, val_epoch_recon_cine2_loss,val_epoch_smoothing_loss,  val_epoch_smoothing_lag_loss))
        writer.add_scalar('validation loss', val_epoch_loss, outer_epoch)

    torch.save(net.state_dict(), os.path.join(model_path, 'end_model.pth'))
    print("Training finished! It took {:.2f}s".format(time.time() - training_start_time))


if __name__ == '__main__':
    os.makedirs('./models/CardioODE_Track/', exist_ok=True)
    os.makedirs('./logs/CardioODE_Track/', exist_ok=True)
    training_model_path = './models/CardioODE_Track/'
    log_dir = './logs/CardioODE_Track/'
    writer = SummaryWriter(log_dir)
    data_path_root = './database'
    if not os.path.exists(training_model_path):
        os.mkdir(training_model_path)

    
    n_epochs = 1000
    learning_rate = 1e-4
    batch_size = 1
    patch_size = 8
    depths = 4
    vol_size = (160, 160)
    nf_enc = [16, 32, 32, 32]
    nf_dec = [32, 32, 32, 32]
    inverse = True
    int_steps = 3
    time_emb_dim = 32

    print("......HYPER-PARAMETERS 4 TRAINING......")
    print("batch size = ", batch_size)
    print("learning rate = ", learning_rate)
    print("." * 30)
    print('int_steps: ', int_steps)
    print('patch_size: ', patch_size)
    print('depths: ', depths)


    net = Lagrangian_motion_estimate_net(vol_size, patch_size, nf_enc, nf_dec, time_emb_dim=time_emb_dim,int_steps=int_steps, depths=depths, inverse=inverse)
    print(net)

    loss_class = VM_diffeo_loss(image_sigma=0.02, prior_lambda=10, flow_vol_shape=vol_size).cuda()
    my_ncc_loss = NCC()

    train_Cardiac_Tagging_ME_net(net=net,
                                 data_root=data_path_root,
                                 batch_size=batch_size,
                                 n_epochs=n_epochs,
                                 learning_rate=learning_rate,
                                 model_path=training_model_path,
                                 kl_loss=loss_class.kl_loss,
                                 recon_loss=my_ncc_loss,
                                 smoothing_loss=loss_class.gradient_loss,
                                 steps_per_epoch=100
                                 )








