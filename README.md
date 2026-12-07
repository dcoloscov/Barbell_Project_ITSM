# Random walks on barbell graphs: mixing and "echo chambers"

Individual simulation project for *Introduction to Stochastic Methods* (USI, Autumn 2026).

**Model.** Two communities, each a complete graph $K_k$, joined by a single bridge edge.
A message starts at an interior node $v_0$ and is passed at each step to a uniformly
random neighbor (simple random walk). The extension $G_{k,b}$ joins the communities by $b$ bridges.

  ![Barbell graph, k = 4](poster/images/barbell.png)

**Questions.**
1. How long until the message reaches the other community (hitting time of community B)?
2. How fast does the walk settle to its stationary distribution (mixing time)?
3. What changes with a second bridge?

**Results.**

- **Crossing time.** First-step analysis gives exactly $\mathbb{E}[T] = k^2$. Simulations with $N = 10^4$ walkers for $k \in \lbrace 3, 4, 7, 8, 15 \rbrace$ match it within $\pm 2$ standard errors (e.g. $k = 15$: $226.6 \pm 2.3$ vs. $225$).

  ![Running mean of the crossing time for k = 4](poster/images/cross_plot.png)

- **Mixing.** For $k = 4$ the total variation distance to equilibrium decays as $\Delta(n) \approx \tfrac12 \lambda_\star^n$ with $\lambda_\star = \lambda_2 = 0.887$, giving $t_{\text{mix}} = 7$ (threshold $1/4$). The simulated distance ($R = 30$ runs of $N = 10^4$ walkers) follows the exact curve; the spectral gap is close to the two-state estimate $1 - \lambda_2 \approx 2/k^2$.

  ![Distance to equilibrium for k = 4](poster/images/dist_plot.png)

- **Stationary mass of A.** One walk of $10^6$ steps estimates $\pi(A) = \tfrac12$. The naive standard error is about 4.2 times too small (the walk stays in one community for about $k^2$ steps); batch means give an honest one, as predicted by $\sqrt{(1+\lambda_2)/(1-\lambda_2)} \approx 4.1$.

- **Two bridges.** With $b$ bridges, $\mathbb{E}[T] = (k^2 + b - 1)/b$, so a second bridge roughly halves the crossing time and roughly doubles the spectral gap. Simulations for $k \in \lbrace 3, 4, 7, 8 \rbrace$ agree with the formula.

  ![Distance to equilibrium with one and two bridges, k = 4](poster/images/bridges_dist_plot.png)

- **Commute time.** Replication of the commute time identity $\mathbb{E}_u[\tau_v] + \mathbb{E}_v[\tau_u] = 2|E|\,R(u \leftrightarrow v)$ (Levin, Peres & Wilmer, Prop. 10.7) for $k = 4$: the effective resistance gives 52 (one bridge) and 35 (two bridges), equal to the exact hitting times and matched by simulation.

Paper: [paper/paper.pdf](paper/paper.pdf) · Poster: [poster/poster.pdf](poster/poster.pdf)

## Reproduce

All parameters are set at the top of `code/main.py`; all randomness comes from one generator with seed 2026.

```bash
pip install -r code/requirements.txt
python code/main.py
```

This regenerates every table (`poster/tables/*.tex`) and figure (`poster/images/`, `paper/images/`) used in the poster and the paper.

To rebuild the PDFs, run `pdflatex` twice in each folder (the second pass resolves references and citations):

```bash
cd paper  && pdflatex paper.tex  && pdflatex paper.tex  && cd ..
cd poster && pdflatex poster.tex && pdflatex poster.tex && cd ..
```

With `latexmk` installed, `latexmk -pdf -cd poster/poster.tex paper/paper.tex` does the same in one step.

## Structure

```
code/
  graph.py      barbell graph with b bridges, transition matrix, checks
  theory.py     exact crossing/hitting times, eigenvalues, distance, effective resistance
  simulate.py   random walkers: crossing times, distance estimates, long walk, commute times
  main.py       runs everything and writes the tables and figures
poster/         poster source, generated tables and figures
paper/          paper source and figures
```
