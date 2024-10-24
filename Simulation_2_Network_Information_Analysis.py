# Replace the call to plot_mi_heatmap with plot_mi_histogram for the histogram method
for method, scores in mi_scores.items():
    if isinstance(scores, list):
        plot_mi_timeseries({method: scores}, p, n, output_subdir / f'mi_timeseries_{method}.png')
        plot_dyad_traces(mi_scores, p, n, output_subdir / f'dyad_traces_{method}.png')
        if method == 'histogram':
            plot_mi_histogram(np.array(scores[-1]), p, n, output_subdir / f'mi_histogram_{method}.png')
        else:
            plot_mi_heatmap(np.array(scores[-1]), p, n, output_subdir / f'mi_heatmap_{method}.png')
    else:
        logger.error(f"Unexpected data format for {method} scores in {file_path.name}")
