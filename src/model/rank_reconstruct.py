import torch
from torch import Tensor


def reconstruct(x: Tensor, iterations: int, rank: int, in_c: int) -> Tensor:
    # x = torch.stack(x.chunk(in_c, 2), 2)
    if iterations == 1:
        left_tens = x[:, :, :rank, :].transpose(-1, -2)
        right_tens = x[:, :, rank:, :]
        lr_approx = left_tens @ right_tens
        return lr_approx
    else:
        raise NotImplementedError("Fix rank reconstruct with iter")
    x_iters = x.split(1, 0)
    output = []
    # iter_tens size -> (Batch, Chann, 2*rank, img_H/W)
    for iter_tens in x_iters:
        iter_tens = iter_tens.squeeze()
        # if len(iter_tens.size()) < 4:
        #     iter_tens = iter_tens.unsqueeze(1)
        left_tens = iter_tens[:rank, :].transpose(0, 1)
        right_tens = iter_tens[rank:, :]
        
        print(x.shape, iter_tens.shape, left_tens.shape, right_tens.shape)
        exit()
        lr_approx = left_tens @ right_tens
        output.append(lr_approx)
    output = torch.stack(output)
    return output