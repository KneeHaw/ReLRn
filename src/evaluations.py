import math

def param_count(model, _print=True, name_filter=""):
    total_params = 0
    for name, param in model.named_parameters():
        if param.requires_grad and name.find(name_filter) > -1:
            if _print:
                print(f"Layer {(name)} has trainable params = {param.numel():,}")
            total_params += param.numel()
    if _print:
        print(f"total trainable params = {total_params:,}")
    return total_params

def eval_compression(args, _print=True):
    input_channels = 1 if args.dataset == "MNIST" else 3
    if args.model.find("lr") > -1:
        num_patches = (args.im_size // args.embedding_dim) ** 2
        bits_per_vec = math.log2(args.num_embeddings)
        num_vecs_per_patch = 2 * args.rank * args.iterations * input_channels
        exp_bits = int(bits_per_vec * num_vecs_per_patch * num_patches)
    else:
        exp_bits = int((args.im_size // 4) ** 2 * math.log2(args.num_embeddings))
    
    reg_bits = 8 * input_channels * args.im_size ** 2  # 8 bits per channel * 3 channels per pixel * pixels 
    ratio = exp_bits / reg_bits
    bpp = exp_bits / (args.im_size ** 2)
    if _print:
        print(f"Regular: {reg_bits} | Compressed: {exp_bits} | Ratio: {ratio:.3f}")
        print(f"Bits per pixel (bpp) = {bpp:.3f}")
    assert bpp == 8 * input_channels * ratio, "check bpp/ratio calc"
    return bpp, ratio

def conv_ops(params: list):
    [height, width, kernel_size, stride, padding, in_c, out_c, name] = params
    # image_height = height + 2*padding
    # image_width = width + 2*padding
    im_len = height + 2*padding
    row_windows = (im_len - (kernel_size - 1).__ceil__()) // stride
    total_windows = row_windows ** 2
    operations_per_window = in_c * out_c * kernel_size ** 2
    num_ops = operations_per_window * total_windows
    print(f"Total operations = {num_ops:,} for {name}")
    return num_ops


def conv_MACs(feat_size_h, feat_size_w, c_in, c_out, k_size, padding, stride):
    out_size_h = 1 + (feat_size_h + 2 * padding - k_size) / stride
    out_size_w = 1 + (feat_size_w + 2 * padding - k_size) / stride
    mac_count = (out_size_h * out_size_w) * c_out * k_size ** 2 * c_in
    return mac_count

def conv_MACSperpixel(feat_size, c_in, c_out, k_size, padding, stride):
    out_size = 1 + (feat_size + 2 * padding - k_size) / stride
    mac_count = (out_size ** 2) * c_out * k_size ** 2 * c_in
    return mac_count
    

def t_conv_MACs(feat_size, c_in, c_out, k_size, padding, stride):
    out_size = (feat_size - 1) * stride - 2 * padding + k_size
    mac_count = (out_size ** 2) * c_out * k_size ** 2 * c_in
    return mac_count
    
def calc_MACs(model_name, args):
    if model_name.find("lowrank_") > -1:
        im_size = 64 if args.dataset == "CELEBA" else 32
        im_c = 1 if args.dataset == "MNIST" else 3
        inter_c = im_c * args.dec_scalar
        total_macs = (im_size // args.embedding_dim) ** 2 * (args.embedding_dim ** 2 * args.rank) * args.iterations * im_c
        if args.smooth_conv:
            total_macs += conv_MACs(im_size, im_c, inter_c, args.k1, (args.k1-1)//2, 2)
            total_macs += t_conv_MACs(im_size // 2, inter_c, im_c, args.k2, 1, 2)
        return total_macs
    
    else:
        im_size = 64 if args.dataset == "CELEBA" else 32
        im_c = 1 if args.dataset == "MNIST" else 3
        n_hid = args.n_hid
        total_macs = conv_MACs(im_size // 4, args.embedding_dim, 2*n_hid, 3, 1, 1)
        total_macs += conv_MACs(im_size // 4, 2*n_hid, n_hid, 3, 1, 1)
        total_macs += conv_MACs(im_size // 4, n_hid, 2*n_hid, 3, 1, 1)
        total_macs += conv_MACs(im_size // 4, 2*n_hid, n_hid, 3, 1, 1)
        total_macs += conv_MACs(im_size // 4, n_hid, 2*n_hid, 3, 1, 1)
        total_macs += t_conv_MACs(im_size // 4, 2*n_hid, n_hid, 4, 1, 2)
        total_macs += t_conv_MACs(im_size // 2, n_hid, im_c, 4, 1, 2)
        return total_macs
    
    
def gen_3D(args):
    # from mpl_toolkits.mplot3d import Axes3D
    hidden = 3*args.dec_scalar
    im_h = 768
    im_w = 512
    args.k1 = 7
    def get_residual_MACs() -> int:
        total_macs = 0
        total_macs += conv_MACs(im_h, im_w, 3, hidden, args.k1, (args.k1-1)//2, 1)
        total_macs += conv_MACs(im_h, im_w, hidden, hidden, 1, 0, 1)
        total_macs += conv_MACs(im_h, im_w, hidden, 3, args.k1, (args.k1-1)//2, 1)
        return int(total_macs)
    
    def get_mobile_MACs() -> int:
        total_macs = 0
        total_macs += conv_MACs(im_h, im_w, 3, hidden, 1, 0, 1)
        total_macs += conv_MACs(im_h, im_w, hidden, hidden, 3, (args.k1-1)//2, 1)
        total_macs += conv_MACs(im_h, im_w, hidden, 3, 1, 0, 1)
        
        return int(total_macs)
    
    print(f"{get_mobile_MACs():,}")
    print(f"{get_residual_MACs():,}")