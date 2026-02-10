import numpy as np
import matplotlib.pyplot as plt

def load_csv(filename):
    # Epoch Time TimeAvg Loss LossAvg LatentLoss
    data = []
    with open(f"./logs/{filename}.txt", "r") as f:
        lines = f.readlines()
        for line in lines[1:201*5]:
            parts = line.strip().split()
            if len(parts) != 6:
                parts.append('0')
            data.append([float(x) for x in parts])
    data = np.array(data)
    # data = np.genfromtxt(f"./logs/{filename}.txt", skip_header=1, filling_values=np.nan, delimiter=' ')
    def remove_every_nth_row(arr, n):
        idxs = np.arange(n - 1, arr.shape[0], n)
        return np.delete(arr, idxs, axis=0)
    data_valid = data[4::5, :]
    data_train = remove_every_nth_row(data, 5)
    
    plot_valid1 = data_valid[:, 0], [data_valid[:, 1], data_valid[:, 2]], ["Loss", "Latent Loss"]
    plot_valid2 = data_valid[:, 0], [data_valid[:, 3], data_valid[:, 4]], ["Perplexity", "Cluster Use"]
    plot_train = data_train[:, 0], [data_train[:, 4], data_train[:, 5]], ["Loss", "Latent Loss"]
    
    return [(plot_train, "Train_Data"), (plot_valid1, "Valid_Data"), (plot_valid2, "Valid_Emb_Data")]

def plot_data(axis, data):
    x = data[0]
    yx = data[1]
    ylabels = data[2]
    for i, item in enumerate(yx):
        axis.plot(x, item, label=ylabels[i], marker='x', linestyle='-', linewidth=1)
        axis.grid(True)
    # plt.plot(data[0], data[:, 1], label='Data Series', color='blue', marker='o')
    
    
def main():
    data = load_csv("log_file_test")
    fig, axes = plt.subplots(len(data), 1, figsize=(12, 15))
    for i, item in enumerate(data):
        axes[i].set_title(item[1])
        plot_data(axes[i], item[0])
        # plt.grid(True)
    plt.xlabel('Epochs')
    plt.ylabel('Magnitude')
    plt.legend()
    fig.suptitle("CIFAR10 through VQVAE", fontsize=16, y=1.02)
    plt.tight_layout()
    fig.savefig(f'figure200.png', dpi=300)
    plt.show()
    
if __name__ == "__main__":
    main()