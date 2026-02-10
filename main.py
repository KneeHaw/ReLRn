import time
import os
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.distributed as dist
from src.utils import *
from src.data_loaders import get_loaders
from src.evaluations import *
from src import argsparser
from src.model.model_build import topModel
from src.model.loss import Normal

global args
global run_name
args = argsparser.get_parser().parse_args()
save_dir, logs_dir, models_dir, model_args_dir, images_dir = argsparser.create_dirs(args)

# torchrun --nproc_per_node=1 main.py             [ run command ]
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
# os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
# os.environ['TORCH_USE_CUDA_DSA'] = '1'

load_model = None
if len(args.load_model) > 3:
    load_model = args.load_model
    args = argsparser.load_args(args.load_model, model_args_dir, args)
    # args.dataset = "ImageNet"
    run_name = load_model
    args.batch_size = 1
elif args.total_eval:
    pass 
else:
    run_name = ""
    run_name += f"{args.model}_{args.dataset}_{args.epochs}ep_{args.lr}LR_{args.batch_size}batch_"
    run_name += f"{args.n_hid}hid_{args.num_embeddings}emb_{args.embedding_dim}dim_"
    run_name += f"{args.iterations}iter_{args.rank}rank_{args.smooth_conv}smooth_{args.dec_scalar}dec"
    run_name = f"{args.notes}_" + run_name
    run_name = run_name.replace(".", "p")
    log_file = f"{save_dir}logs/{run_name}.txt"
    with open(log_file, "w") as f:
        f.write("Epoch LossAvg LatentLossAvg PerpAvg ClusterUseAvg\n")
    argsparser.save_args(run_name, model_args_dir, args)
    print(f"Running: {run_name}")
    
best_L = 10000

####################################################
# Ensure best test reproducibility
####################################################
SEED = 42
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED)

def worker_init_fn(worker_id):
    # Ensure each worker gets a unique, deterministic seed
    worker_seed = SEED + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)
    # If using CUDA: 
    torch.cuda.manual_seed_all(worker_seed)
    
def setup():
    dist.init_process_group(backend="nccl")

def cleanup():
    dist.destroy_process_group()
####################################################

def main(): 
    setup()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    ########################################
    ##### Some Parameters
    ########################################
    dataset = args.dataset  # CIFAR10 or MNIST
    args.im_size = 32 if dataset in ["CIFAR10", "MNIST"] else 64  # 64 = celebA 64x64 crop
    args.im_size = 256 if dataset in ["ImageNet", "TinyImageNet"] else args.im_size
    ########################################
    ##### Evaluate Compression
    ########################################
    eval_compression(args)

    ########################################
    ##### Load Dataset
    ########################################
    t_1 = time.time()
    train_loader, val_loader, test_loader = get_loaders(dataset, args, worker_init_fn)
    print(f"time to load {dataset}: {time.time() - t_1}")
    
    ########################################
    ##### Declare VQVAE
    ########################################
    criterion = Normal.nll

    input_channels = 1 if dataset=="MNIST" else 3
    vae_model = topModel(args=args, input_channels=input_channels)
    
    vae_model = vae_model.to(local_rank)
    vae_model = torch.nn.parallel.DistributedDataParallel(
        vae_model,
        device_ids=[local_rank],
        output_device=local_rank,
        find_unused_parameters=True
    )
    
    optimizer = torch.optim.Adam(vae_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    ########################################
    ##### Load pretrained VQVAE?
    ########################################
    if load_model:
        load_path = os.path.join(models_dir, load_model + ".th") 
        if os.path.isfile(load_path):
            print("=> loading checkpoint '{}'".format(load_path))
            checkpoint = torch.load(load_path, weights_only=False)
            last_epoch = checkpoint['epoch']
            best_loss = checkpoint['best_loss']
            vae_model.load_state_dict(checkpoint['state_dict'])
            print(f"=> loaded checkpoint '{load_path}' (epoch {last_epoch}) (loss {best_loss:.4f})")
            
            # validation_step(val_loader if test_loader is None else test_loader, vae_model, criterion, optimizer, last_epoch, False)
            sample_result(val_loader if test_loader is None else test_loader, vae_model, "eval_" + run_name, criterion)
            # sample_psnr(val_loader if test_loader is None else test_loader, vae_model, "eval_" + run_name, criterion)
            exit()
        
        else:
            print(f"=> no checkpoint found at '{load_path}', continuing to train...")

    for i in range(args.epochs):
        train_epoch(train_loader, vae_model, criterion, optimizer, epoch=i)
        # loss = None
        if dist.get_rank() == 0:
            # loss, _ = validation_step(val_loader, vae_model, criterion, optimizer, epoch=i)
            if True: #best_L > loss:
                save_checkpoint({
                    'model': vae_model,
                    'epoch': i + 1,
                    'state_dict': vae_model.state_dict(),
                    'best_loss': 0.02,  # FAKE VALUE
                }, filename=os.path.join(models_dir, run_name + ".th"))
            sample_result(val_loader if test_loader is None else test_loader, vae_model, "eval_" + run_name, criterion)
            sample_psnr(val_loader if test_loader is None else test_loader, vae_model, "eval_" + run_name, criterion)
            
            
    ########################################
    ##### Sample Images & Compare
    ########################################
    validation_step(val_loader if test_loader is None else test_loader, vae_model, criterion, optimizer, epoch=i)
    sample_result(val_loader if test_loader is None else test_loader, vae_model, run_name, criterion)
    cleanup()


def train_epoch(train_loader, vae_model, criterion, optimizer, epoch):
    #### Setup 1 epoch of training ####
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    vae_model.train()  # switch to train mode
    total_t = 0
    end = time.time()
    #### Iterate dataloader ####
    for i, (item, target) in enumerate(train_loader):
        # if args.model == "lr-svdinit":
        #     input_var = torch.autograd.Variable(item.cuda())
        # target_var = torch.autograd.Variable(target.cuda())
        data_time.update(time.time() - end)
        
        # Set up input == target
        input_var = torch.autograd.Variable(item.cuda())
        target_var = torch.autograd.Variable(target.cuda())
        
        # Forward pass
        output, latent_loss, ind = vae_model(input_var)
        latent_loss = latent_loss.sum()
        # print(output.shape, target_var.shape)
        loss = criterion(output, target_var).sum() + latent_loss
        
        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # record loss
        loss = loss.float()
        losses.update(loss.item(), target.size(0))
        
        # measure elapsed time
        elapsed_t = time.time() - end
        batch_time.update(elapsed_t)
        total_t += elapsed_t
        end = time.time()
        
        if i % args.print_freq == 0:
            print_str = 'TrainEpoch: [{0}][{1}/{2}]   Time {elapsed_t:.3f} ({batch_time.avg:.3f})   \
                         Loss {loss.val:.3f} ({loss.avg:.3f}), Latent {lat_l:.3f}'.format(
                            epoch + 1, i + 1, len(train_loader), elapsed_t=total_t, batch_time=batch_time,
                            loss=losses, lat_l=latent_loss.item())
            print(print_str)
            with open("temp.txt", "w") as f:
                f.write(f"{epoch + 1} {batch_time.val:.3f} {batch_time.avg:.3f} \
                        {losses.val:.3f} {losses.avg:.3f} {latent_loss.item():.3f}\n") 
                        # Epoch Time TimeAvg Loss LossAvg LatentLossEpoch:
            # global best_L
            # if best_L > loss:
            #     save_checkpoint({
            #         'model': vae_model,
            #         'epoch': epoch + 1,
            #         'state_dict': vae_model.state_dict(),
            #         'best_loss': loss,
            #     }, filename=os.path.join(models_dir, run_name + ".th")) 
            #     best_L = loss
        # break

    return 0

def validation_step(valid_loader, vae_model, criterion, optimizer, epoch, log=True):
    recon_L = AverageMeter()
    latent_L = AverageMeter()
    perplex = AverageMeter()
    cluster_use = AverageMeter()
    vae_model.eval()
    with torch.no_grad():
        for i, (item, target) in enumerate(valid_loader):        
            target = target.cuda()
            
            input_var = torch.autograd.Variable(item.cuda())
            target_var = torch.autograd.Variable(target.cuda())
            
            # Forward pass
            output, latent_loss, ind = vae_model(input_var)
            latent_loss = latent_loss.sum()
            recon_loss = criterion(output, target_var).sum()
            loss = recon_loss + latent_loss
            
            # debugging: cluster perplexity. when perplexity == num_embeddings then 
            # all clusters are used exactly equally
            encodings = F.one_hot(ind, args.num_embeddings).float()
            encodings = encodings.reshape(-1, args.num_embeddings)
            avg_probs = encodings.mean(0)
            perplexity = (-(avg_probs * torch.log(avg_probs + 1e-10)).sum()).exp()
                    
            recon_L.update(recon_loss.item(), target.size(0))
            latent_L.update(latent_loss.item(), target.size(0))
            perplex.update(perplexity.item(), 1)
            cluster_use.update(torch.sum(avg_probs > 0), 1)
        
    print_str = f"ValidEpoch: {epoch + 1}  |  " + \
                f"Recon_Loss: {recon_L.avg:.3f}  |  " + \
                f"Latent_Loss: {latent_L.avg:.3f}  |  " \
                f"Perplexity: {perplex.avg:.3f}  |  " + \
                f"Cluster_Use: {cluster_use.avg:.3f}"
    
    if log:
        print(print_str)
        with open(log_file, "a") as f:
            f.write(print_str + "\n")
    info = {"recon_loss": recon_L.avg,
            "latent_loss": latent_L.avg,
            "perplexity": perplex.avg,
            "cluster_use": cluster_use.avg}
    return loss, info
        
def sample_result(valid_loader, vae_model, run_name, criterion):
    vae_model.eval()
    images = []
    labels = []
    num_samples = 4
    idxs = [i for i in range(num_samples)]
    
    with torch.no_grad():
        for i, (item, target) in enumerate(valid_loader):
            print(i)
            if i >= num_samples:
                break        
            target = target.cuda()
            input_var = torch.autograd.Variable(item.cuda())
            
            # Forward pass
            output, latent_loss, ind = vae_model(input_var)
            out_np = np.transpose(output.cpu().detach().numpy(), (0, 2, 3, 1))  # Change to (B, H, W, C)
            target_np = np.transpose(target.cpu().detach().numpy(), (0, 2, 3, 1))  # Change to (B, H, W, C)))
            
            select_target = target_np[0, :, :, :]
            select_out = out_np[0, :, :, :]
            images.append(select_target)
            images.append(select_out)
            err_mse = np.mean(np.square(select_out - select_target))
            err_mae = np.mean(np.abs(select_out - select_target))
            err_psnr = 10 * np.log10(1 / err_mse)
            labels.append(f"{err_mae:.3f} | {err_mse:.3f} | {err_psnr: .3f}")
             
        fig, axes = plt.subplots(num_samples, 2, figsize=(6, 14))  # 8 rows, 2 columns

        for i, ax in enumerate(axes.flat):
            if i % 2 == 1:
                ax.set_title(labels[i // 2])
            ax.imshow(images[i], cmap='gray' if images[i].ndim == 2 else None)
            ax.axis('off')  # Hide axis ticks and labels

        plt.tight_layout()
        plt.show()
        print("Saving figure...", os.path.join(images_dir, f"{run_name}.png"))
        plt.savefig(os.path.join(images_dir, f"{run_name}.png"))
        

def sample_psnr(valid_loader, vae_model, run_name, criterion):
    vae_model.eval()
    num_samples = 1000
    with torch.no_grad():
        psnrs = []
        for i, item in enumerate(valid_loader):
            if item is None:
                continue
            (input_item, target) = item
            
            if i >= num_samples:
                break        
            target = target.cuda()
            input_var = torch.autograd.Variable(input_item)
            output, latent_loss, ind = vae_model(input_var)
            
            out_np = np.transpose(output.cpu().detach().numpy(), (0, 2, 3, 1))  # Change to (B, H, W, C)
            target_np = np.transpose(target.cpu().detach().numpy(), (0, 2, 3, 1))  # Change to (B, H, W, C)))
            
            select_target = target_np[0, :, :, :]
            select_out = out_np[0, :, :, :]
            err_mse = np.mean(np.square(select_out - select_target))
            err_psnr = 10 * np.log10(1 / err_mse)
            psnrs.append(err_psnr)
            
        print("avg psnr: ", sum(psnrs) / len(psnrs))
    

def sample_MAE_MSE_PSNR(valid_loader, vae_model, _print=True):
    MSE = 0
    MAE = 0
    PSNR = 0
    samples = 0
    for i, (target, label) in enumerate(valid_loader):        
            target = target.cuda()
            input_var = torch.autograd.Variable(target)
            target_np = np.transpose(target.cpu().detach().numpy(), (0, 2, 3, 1))  # Change to (B, H, W, C)))

            output, latent_loss, ind = vae_model(input_var)
            out_np = np.transpose(output.cpu().detach().numpy(), (0, 2, 3, 1))  # Change to (B, H, W, C)
            
            batch_samples = out_np.shape[0]
            samples += batch_samples
            for idx in range(batch_samples):
                select_target = target_np[idx, :, :, :]
                select_out = out_np[idx, :, :, :]
                MSE += np.mean(np.square(select_out - select_target))
                MAE += np.mean(np.abs(select_out - select_target))
                
    MSE = MSE / samples
    MAE = MAE / samples
    PSNR = 10 * np.log10(1 / MSE)
            
    if _print: print(f"MAE: {MAE:.3e} | MSE: {MSE:.3e} | PSNR: {PSNR:.2f} ")               
    return MAE, MSE, PSNR 
    
if __name__ == "__main__":
    gen_3D(args)
    main()