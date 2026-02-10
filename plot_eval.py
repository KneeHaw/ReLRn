import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
import numpy as np

def thin_points(df, x_col, y_col, min_dist=0.1):
    """Remove points closer than min_dist (in data coords)."""
    kept = []
    used = np.zeros(len(df), dtype=bool)
    for i in range(len(df)):
        if not used[i]:
            kept.append(i)
            dx = df[x_col].values - df.loc[i, x_col]
            dy = df[y_col].values - df.loc[i, y_col]
            dist = np.sqrt(dx**2 + dy**2)
            used |= (dist < min_dist)  # mark nearby points as used
    return df.iloc[kept]


def scatter_from_csv(
        csv_file,
        x_col,
        y_col,
        z_col=None,       # for color (continuous)
        w_col=None,       # for size (continuous)
        name_col="name",  # column to decide shape (circle vs. triangle)
        circle_name=None,
        triangle_name=None,
        manual_point=None # dict: {"x":.., "y":.., "z":.., "w":.., "name":..}
    ):
    # Load CSV
    df = pd.read_csv(csv_file).dropna(how="all")
    df = thin_points(df, x_col, y_col, 0.1)
    # print(df)
    # exit()
    # Flag for manual point
    has_manual = manual_point is not None

    # Optional manual point (add to dataframe for consistency)
    if has_manual:
        df = pd.concat([df, pd.DataFrame([manual_point])], ignore_index=True)

    fig, ax = plt.subplots(figsize=(8, 4), dpi=300)

    # Loop through rows and plot
    for idx, row in df.iterrows():
        # Skip manual point (plot separately with gold star)
        if has_manual and row.equals(pd.Series(manual_point)):
            continue  
        # Shape based on name
        if circle_name and row[name_col].find(circle_name) > -1:
            marker = "o"
        elif triangle_name and row[name_col].find(triangle_name) > -1:
            marker = "^"
        else:
            marker = "s"  # fallback square

        # Size
        size = 50
        if w_col:
            try:
                size = max(20, float(row[w_col]) * 20)
            except:
                pass

        # Color
        color = "blue"
        if z_col:
            try:
                color = float(row[z_col])
            except:
                pass

        print(row[x_col], row[y_col])
        ax.scatter(
            row[x_col],
            row[y_col],
            c=color if z_col else "blue",
            norm=Normalize(vmin=0, vmax=0.01) if z_col else None,
            s=size,
            marker=marker,
            cmap="summer" if z_col else None,
            alpha=0.7,
            edgecolors="k"
        )
        datasets = ["CELEBA", "CIFAR10", "MNIST"]
        labels = ["CE", "C10", "MN"]
        
        label=""
        for i, dataset in enumerate(datasets):
            if row[name_col].find(dataset) > -1:
                label = labels[i] 
                break
            
        ax.text(
                row[x_col] * 1.35,
                row[y_col] - .2,
                label,
                fontsize=8,
                horizontalalignment="left")
        
    # Plot manual point as gold star
    if has_manual:
        ax.scatter(
            manual_point[x_col],
            manual_point[y_col],
            c="gold",
            s=200,
            marker="*",
            edgecolors="k",
            linewidths=1.5,
            label="Manual Point"
        )

    # Legend for shapes
    legend_handles = []
    if circle_name:
        legend_handles.append(mlines.Line2D([], [], color='green', marker='o',
                                            linestyle='None', markersize=6, label='Low-Rank VQVAE'))
    if triangle_name:
        legend_handles.append(mlines.Line2D([], [], color='yellowgreen', marker='^',
                                            linestyle='None', markersize=6, label='Reg. VQVAE'))
    if has_manual:
        legend_handles.append(mlines.Line2D([], [], color='gold', marker='*',
                                            linestyle='None', markersize=8, label='Uncompressed Image'))

    if legend_handles:
        ax.legend(handles=legend_handles, title="Legend")

    # Color guide
    if z_col:
        sm = plt.cm.ScalarMappable(cmap="summer")
        sm.set_array(df[z_col])
        plt.colorbar(sm, ax=ax, label=z_col)

    # Size guide
    if w_col:
        sizes = [20, 100, 200]
        labels = [f"{s/20:.1f}" for s in sizes]  # reverse scaling from earlier
        size_handles = [plt.scatter([], [], s=s, c="gray", alpha=0.5, edgecolors="k") for s in sizes]
        ax.legend(size_handles, labels, title=w_col, loc="upper right", fontsize=8)

    # Labels
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    # ax.set_title("Customizable Scatter Plot")
    ax.set_xlim((1e4, 100000000000))  # tuple (xmin, xmax)
    ax.set_ylim(0, 6) 
    ax.set_xscale("log")
    ax.set_yscale("linear")
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    # ax.set_title("bpp Compression Given Reconstruction MACs")
    plt.show()
    plt.savefig("test.png")


import seaborn as sns

def grouped_bar_from_csv(csv_file, model_col, mse_col, macs_col):
    df = pd.read_csv(csv_file)
    df["dataset"] = ""
    for idx, row in df.iterrows():
        # bpp_val = row["bpp"]
        # bpp = f"{bpp_val:.2}"
        datasets = ["CELEBA", "CIFAR10", "MNIST"]
        for dataset in datasets:
            if row[model_col].find(dataset) > -1:
                row["dataset"] = dataset
                break
        row[model_col] = f"Low Rank | {dataset}" if row[model_col].find("lowrank") > -1 else f"Reg VQVAE | {dataset}" 
        df.loc[idx] = row
        
    df_sorted = df.sort_values(by=[model_col, mse_col])
    # print(df_sorted)
    # exit()
    # Group by model type
    model_types = df_sorted[model_col].unique()
    bar_width = 0.4 / df_sorted[model_col].nunique()  # shrink for groups
    x = np.arange(len(model_types))
    
    num_model_types = [8, 5, 5, 1]
    # print(x)
    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)

    for i, (_, row) in enumerate(df_sorted.iterrows()):
        idx = np.where(model_types == row[model_col])[0][0]
        offset = (i % num_model_types[idx]) * bar_width
        print(x[idx], offset)
        # print(row)
        # exit()
        ax.bar(
            x[idx] + offset, row[macs_col],
            width=bar_width, label=f"MSE {row[mse_col]:.3g}"
        )
        # datasets = ["CELEBA", "CIFAR10", "MNIST"]
        # for dataset in datasets:
        #     if row[model_col].find(dataset) > -1:
        dataset = "dataset"
        ax.text(x[idx] + offset, row[macs_col] * 1.1, f"{row[mse_col]:.1e}",
                ha="center", va="bottom", fontsize=7, rotation=90)

    ax.set_xticks(x + bar_width * len(model_types) / 2)
    ax.set_xticklabels(model_types)
    ax.set_ylabel("MACs")
    ax.set_ylim((0, 100000000000))
    ax.set_yscale("symlog", linthresh=1e5)
    ax.set_xlabel("Model Type")
    ax.set_title("MACs by Model Type (with MSE)")
    plt.tight_layout()
    plt.savefig("test_group.png")    
    exit()
    # df = pd.read_csv(csv_file)

    # # Sort within each group by MSE
    # for idx, row in df.iterrows():
    #     # datasets = ["CELEBA", "CIFAR10", "MNIST"]
    #     # for i, dataset in enumerate(datasets):
    #     #     if row[name_col].find(dataset) > -1:
    #     #         dataset = labels[i] 
    #     #         break
            
    #     bpp_val = row["bpp"]
    #     bpp = f"{bpp_val:.2}"
    #     row[model_col] = f"Low Rank" if row[model_col].find("lowrank") > -1 else f"Deepmind"
    #     df.loc[idx] = row
        
    # df_sorted = df.sort_values(by=[model_col, mse_col, macs_col])
    # print(df_sorted)
    # # Initialize plot
    # plt.figure(figsize=(12, 6))
    # ax = sns.barplot(
    #     data=df_sorted,
    #     x=model_col,
    #     y=macs_col,
    #     # hue=mse_col,        # color encodes MSE
    #     dodge=True,
    #     # palette="viridis",
    #     estimator=None
    # )

    # for p, (_, row) in zip(ax.patches, df_sorted.iterrows()):
    #     ax.text(
    #         p.get_x() + p.get_width() / 2,
    #         p.get_height() + (0.01 * df_sorted[macs_col].max()),  # small offset
    #         f"{row[mse_col]:.2e}",    # scientific/short format
    #         ha="center", va="bottom", fontsize=8, rotation=0
    #     )
        
    # # Improve labels and legend
    # ax.set_xlabel("Model Type")
    # ax.set_ylabel("MACs")
    # ax.set_yscale("log")
    # ax.set_title("MACs by Model Type (sorted by MSE)")
    # # ax.legend(title="MSE", bbox_to_anchor=(1.05, 1), loc="upper left")

    # # Rotate x-ticks if names are long
    # plt.xticks(rotation=30, ha="left")

    # plt.tight_layout()
    # plt.savefig("test_group.png")
    
    
if __name__ == "__main__":
    scatter_from_csv(
        "./eval_scatter.csv",
        x_col="MACs",
        y_col="bpp",
        z_col="MSE",
        w_col=None,
        name_col="ModelName",
        circle_name="lowrank_",
        triangle_name="deepmind_",
        manual_point=None
    )
    
    # grouped_bar_from_csv("./eval.csv", "ModelName", "MSE", "MACs")
    
# Example usage:
# scatter_from_csv(
#     "data.csv",
#     x_col="feature1",
#     y_col="feature2",
#     z_col="feature3",         # controls color
#     w_col="feature4",         # optional: controls size
#     name_col="name",
#     circle_names=["sourceA"],
#     triangle_names=["sourceB"],
#     manual_point={"feature1": 5, "feature2": 7, "feature3": 0.8, "feature4": 2, "name": "manual"}
# )
