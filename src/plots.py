import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
import seaborn as sns
from pathlib import Path
import time


csv_path=Path("../data/obesity_data.csv")

def plot_engine_similarity():

    # Define engines to test
    engines = ["sklearn", "scipy", "fbpca"]

    # Define plot parameters
    engine_yticklabels = [f"{engine}" for engine in engines]
    engine_title = "Cosine Similarity of Components (Reference: sklearn)"
    engine_ylabel = "Engines"

    # Store results
    engine_results = []

    # Run pipeline for each engine
    for engine in engines:
        print(f"Run with {engine} engine")
        # pipeline = PreprocessingPipeline(sample_fraction=0.9, engine=engine, csv_path=csv_path)
        # _, _, _, _, famd = pipeline.run_pipeline()
        
        # Store column coordinates
        # engine_results.append(famd.column_coordinates_.values.T)

    # Plot similarity heatmap
    plot_similarity_heatmap(engine_results, engine_ylabel, engine_title, engine_yticklabels)


def plot_iteration_similarity():

    # Define number of iterations to test
    n_iterations = 12

    # Define sequence of iterations to test that always starts with 1
    iter_sequence = [1] + list(range(2, n_iterations + 1, 2))

    # Define plot parameters
    iter_yticklabels = [f"{n_iter} iters" for n_iter in iter_sequence]
    iter_title = "Cosine Similarity of Components (Reference: 1 Iteration)"
    iter_ylabel = "Iterations"

    # Store results
    iter_results = []
    
    # Run pipeline for each iteration in sequence
    for n_iter in iter_sequence:
        print(f"Run with {n_iter} iterations")
        # pipeline = PreprocessingPipeline(sample_fraction=0.9, n_iter=n_iter, csv_path=csv_path)
        # _, _, _, _, famd = pipeline.run_pipeline()

        # Store column coordinates
        # iter_results.append(famd.column_coordinates_.values.T)

    # Plot similarity heatmap
    plot_similarity_heatmap(iter_results, iter_ylabel, iter_title, iter_yticklabels)


def plot_similarity_heatmap(results_list, ylabel, title, yticklabels):

    # Store similarity scores
    similarity_scores = []

    # Iterate over results
    for result in results_list:
        # Calculate cosine similarity between column coordinates
        sim = cosine_similarity(results_list[0], result)
        # Take diagonal elements
        diag_sim = np.diag(sim)
        similarity_scores.append(diag_sim)


    # Update the heatmap to use iter_sequence directly
    plt.figure(figsize=(12, 8))
    sns.heatmap(
        np.array(similarity_scores),
        annot=True,
        fmt='.2f',
        cmap="RdBu",
        xticklabels=[f"{i+1}" for i in range(32)],
        yticklabels=yticklabels,
        annot_kws={'size': 8}
    )
    plt.title(title)
    plt.xlabel('Component')
    plt.ylabel(ylabel)
    plt.tight_layout()
    # plt.show()
    plt.savefig(f'plots/{ylabel}_similarity_matrix.png')
    plt.close()


def plot_eigenvalues(eigenvalues_summary):
    # Plot eigenvalues of FAMD object
    plt.figure(figsize=(10, 6))

    # Convert eigenvalues to float before plotting
    eigenvalues = eigenvalues_summary['eigenvalue'].values.astype(float)
    plt.plot(range(1, len(eigenvalues)+1), eigenvalues, marker='o', color='darkblue')
    plt.xlabel('Component')
    plt.ylabel('Eigenvalue')
    plt.title('Eigenvalues by Component')
    plt.grid(True)
    plt.xticks(range(2, len(eigenvalues)+1, 2))
    plt.yticks(np.arange(0, max(eigenvalues)+0.5, 0.5))
    plt.gca().invert_yaxis()
    # plt.show()
    plt.savefig('plots/eigenvalues.png')
    plt.close()


def plot_explained_variance(eigenvalues_summary):
    # Plot explained variance of FAMD object
    plt.figure(figsize=(10, 6))

    # Extract values and remove percentage symbols before converting to float
    explained_var = eigenvalues_summary['% of variance (cumulative)'].str.rstrip('%').astype(float)
    plt.plot(range(1, len(explained_var)+1), explained_var, marker='o', color='darkgreen')
    plt.xlabel('Number of Components')
    plt.ylabel('Cumulative Explained Variance (%)')
    plt.title('Cumulative Explained Variance by Component')
    plt.grid(True)
    plt.xticks(range(2, len(explained_var)+1, 2))
    plt.yticks(np.arange(0, 101, 10))
    plt.ylim(0, 101)
    # plt.show()
    plt.savefig('plots/explained_variance.png')
    plt.close()


# def plot_eigenvalues_and_explained_variance():
    # Run pipeline
    # pipeline = PreprocessingPipeline(sample_fraction=0.9, csv_path=csv_path)
    # _, _, _, _, famd = pipeline.run_pipeline()
    
    # Plot eigenvalues and explained variance
    # plot_eigenvalues(famd.eigenvalues_summary)
    # plot_explained_variance(famd.eigenvalues_summary)



def save_loss_plot(loss_vals, dataset_name):
    fig, ax = plt.subplots()
    ax.plot(range(len(loss_vals)), loss_vals, label="Loss")
    ax.set_title(f"Loss vs Iteration - {dataset_name}")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(True)
    plot_path = Path(f"plots/loss_plot_{dataset_name}_{time.strftime('%y%m%d%H%M')}.png")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path)
    plt.close(fig)

    return plot_path





def main():
    # Ensure plots directory exists
    plots_dir = Path('plots')
    plots_dir.mkdir(exist_ok=True)
    
    # Run all plotting functions
    plot_engine_similarity()
    plot_iteration_similarity()
    # plot_eigenvalues_and_explained_variance()

if __name__ == '__main__':
    main()