import torch
import numpy as np
from src.utils import Timer
import pandas as pd

def rank_rep(input_tensor, rank):
    U, S, V = torch.linalg.svd(input_tensor)
    Um = U[:, :rank]
    Sm = S[:rank]
    Vm = V[:rank, :]
    Wm_a = Um
    Wm_b = torch.diag(Sm) @ Vm
    return (Wm_a @ Wm_b)

def rank_vecs(input_tensor, rank):
    input_channel_list = torch.split(input_tensor, 1, dim=0)
    input_channel_list = [t.squeeze() for t in input_channel_list]
    output_channel_list = []
    for t_c in input_channel_list:
# print(len(input_tensor_list), input_tensor_list[0].shape)
        U, S, V = torch.linalg.svd(t_c)
        Um = U[:, :rank]
        Sm = S[:rank]
        Vm = V[:rank, :]
        Wm_a = Um
        Wm_b = torch.diag(Sm) @ Vm
        combined_rank = torch.cat([Wm_a.transpose(0, 1), Wm_b])
        output_channel_list.append(combined_rank)
    combined_channel = torch.stack(output_channel_list)
    return combined_channel
    

def compare_rank_series_to_og(og_tens, lr_tensor_list, prev_error=None):
    temp_reconstruction = torch.sum(torch.stack(lr_tensor_list, 0), dim=0)
    return torch.dist(og_tens, temp_reconstruction)
    
def run_successive_rank_test(og_tens: torch.Tensor, ranks: list, iterations: list) -> dict:
    # print(f"Proceeding with rank={rank}, iterations={iterations}")
    
    data = {}
    with Timer(len(ranks)*len(iterations)) as timer:
        for rank in ranks:
            for i in iterations:
                reduced_tensors = []
                master_tens = og_tens
                for _ in range(i):
                    reduced_tens = rank_rep(master_tens, rank)
                    reduced_tensors.append(reduced_tens)
                    master_tens = master_tens - reduced_tens
                
                #iteration_error = torch.dist(master_tens, reduced_tens)
                sum_p2norm_err = compare_rank_series_to_og(og_tens, reduced_tensors)                
                if str(rank) not in data:
                    data[str(rank)] = {}
                data[str(rank)][str(i)] = f"{sum_p2norm_err:.1}"
                timer.update()

    return data

def main():
    N = 32
    sample_tens = torch.rand((N, N))
    ranks = [1, 2, 4, 8, 16]
    iterations = [1, 2, 4, 8, 16]
    
    data = run_successive_rank_test(sample_tens, ranks, iterations)
            
    df = pd.DataFrame(data)
    # df.to_excel("./results.xlsx", index=False)
    print(df)
    
if __name__ == "__main__":
    main()
    
