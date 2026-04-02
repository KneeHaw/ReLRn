import argparse
import os
import json

def get_parser():
    parser = argparse.ArgumentParser(description='Hyperparameters for Low Rank Weight Training & Inference')

    parser.add_argument('--total-eval', dest='total_eval', default=False,
                        type=bool, help='Eval all trained models in models dir?')
    ############################################################################
    ## Data  & Control Flow Parameters
    ############################################################################
    parser.add_argument('--model', dest='model', help='Choose a model to run the network on'
                        '{lr-svdinit, lr-fc, lr-conv, lr-trans}', default='lr-trans', type=str)
    parser.add_argument('--dataset', dest='dataset', 
                        help='Choose a dataset to run the z on from'
                             '{MNIST, CIFAR10, CELEBA, ImageNet, AID}', default='AID', type=str)
    parser.add_argument('--load-model', default='',
                        # mobile_test_lr-trans_ImageNet_2ep_0p0003LR_96batch_256hid_8192emb_32dim_1iter_4rank_Truesmooth_3dec 
                        type=str, metavar='PATH',
                        help='model name to load desired checkpoint (default: \'\'). Loads from ./saved/models/[name]')
    parser.add_argument('--save-dir', dest='save_dir',
                        help='The directory used to save models/logs/images. default=./saved/',
                        default='./saved/', type=str)
    parser.add_argument('--notes', dest='notes',
                        help='notes to add to the run name',
                        default='sparse', type=str)
    parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
                        help='number of data loading workers (default: 4)')
    parser.add_argument('--print-freq', default=100, type=int, metavar='N',
                        help='num minibatches before printing statistics. Default: 50.')
    parser.add_argument('-g', '--gpus', default="0,1,2,3", type=str, metavar='N',
                        help='GPUs (e.g. "0", "1,2") to use for training')
    
    ############################################################################
    #### Regular Hyperparameters
    ############################################################################
    parser.add_argument('--epochs', default=20, type=int, metavar='N',
                        help='number of total epochs to run')
    parser.add_argument('-b', '--batch-size', default=16, type=int,
                        metavar='N', help='mini-batch size (default: 128)')
    parser.add_argument('--lr', '--learning-rate', default=0.0003, type=float,
                        metavar='LR', help='initial learning rate')
    parser.add_argument('--weight-decay', '--wd', default=1e-5, type=float,
                        metavar='W', help='weight decay (default: 1e-4)')
    
    ##################
    ## VQVAE Settings 
    ##################
    parser.add_argument("--num-embeddings", type=int, default=8192, 
                        help="vocabulary size; number of possible discrete states")
    parser.add_argument("--embedding-dim", type=int, default=16,
                        help="size of the vector of the embedding of each discrete token. Doubles as patch_size for low rank!")
    parser.add_argument("--n-hid", type=int, default=256, 
                        help="number of channels controlling the size of the model")
    
    parser.add_argument("--prior-num-emb", type=int, default=4096, 
                        help="num of VQ codebook entries for prior latents")
    parser.add_argument("--prior-dim", type=int, default=128, 
                        help="dim of prior latents")
    parser.add_argument("--refine-dim", type=int, default=64, 
                        help="channels lr image expands to during refiner")
    parser.add_argument("--sub-im-size", type=int, default=32, 
                        help="Size of Patch 1")
    
    ######################
    ## Low Rank Settings 
    ######################
    # (3*2*1*1*log2(4096))/(8*8) -> 72/64 -> 9/8 = 1.125
    parser.add_argument("--iterations", type=int, default=1, 
                        help="Number of attempts to reduce reconstruction error")
    parser.add_argument("--rank", type=int, default=8, 
                        help="Number of vectors in each matrix A_i and B_i used for reconstruction")
    parser.add_argument('--smooth-conv', dest='smooth_conv', default=True,
                        type=bool, help='allow smoothing conv?')
    parser.add_argument("--num-smooth-blocks", type=int, default=3, 
                        help="If smoothing, how many blocks?")
    parser.add_argument("--k1", type=int, default=7, 
                        help="kernel size (square) of first smooth conv")
    parser.add_argument("--k2", type=int, default=4, 
                        help="kernel size (square) of first smooth conv")
    parser.add_argument("--dec-scalar", type=int, default=3, 
                        help="scale input channels by this integer during decode")
    return parser

def create_dirs(args):
    assert "main.py" in os.listdir(), "please run in main.py directory"
    save_dir = args.save_dir
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    logs_dir = save_dir + "logs/"
    if not os.path.exists(save_dir + "logs/"):
        os.makedirs(logs_dir)
    models_dir = save_dir + "models/"
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    model_args_dir = save_dir + "model_args/"
    if not os.path.exists(model_args_dir):
        os.makedirs(model_args_dir)
    images_dir = save_dir + "images/"
    if not os.path.exists(images_dir):
        os.makedirs(images_dir)
    
    return save_dir, logs_dir, models_dir, model_args_dir, images_dir

def save_args(run_name, args_dir, args, _print=True):
    name = run_name + ".args"
    file_path = os.path.join(args_dir, name)
    with open(file_path, 'w') as f:
        json.dump(args.__dict__, f, indent=2)
    if _print: print(f"Saved arguments to {file_path}")

def load_args(resume_name, args_dir, args, _print=True):
    name = resume_name + ".args"  # chop off "th" from "resume_name.th"
    file_path = os.path.join(args_dir, name)
    if _print: print(f"Attempting to load args from {file_path}... ", end="")
    try:
        with open(file_path, 'r') as f:
            args.__dict__ = json.load(f)
        if _print: print("Success!")
        return args
    except Exception as e:
        print(f"\nFailed to load arguments of given resume path. \
                Remove the resume argument if file doesn't exist.\n \
                Exception: {e}")