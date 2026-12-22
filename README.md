# 13525033_Makalah_Aljabar_Linier

Code for a linear algebra paper that measures how reliable the Java-Bali 500 kV power grid is by counting its spanning trees with the Matrix-Tree theorem.

`Java_Grid.py` does the following:

- Models the grid as a graph with 23 buses and 28 lines, then counts its spanning trees from the determinant of the reduced Laplacian matrix
- Checks the count on graphs with known answers (complete graphs K_n and cycles C_n) and against the Laplacian eigenvalues
- Ranks every line by the share of spanning trees lost when that line fails, both unweighted and weighted by 1/X
- Finds the pairs of lines whose failure splits the grid, including the pair from the 2019 blackout
- Tests candidate new lines and the Pemalang substation scenario

## Requirements

- Python 3
- numpy
- matplotlib

```
pip install numpy matplotlib
```

## Usage

```
python Java_Grid.py
```

The script prints its results to the terminal and writes these files to the current folder:

- `results.csv`: spanning-tree loss for each line
- `fig_map.png`, `fig_rank.png`, `fig_split.png`, `fig_new.png`: figures for the paper

Figure labels are in Indonesian by default. To get them in English, set `FIG_LANG=en` before running the script.
