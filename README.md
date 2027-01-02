# Unstable periodic orbits of chaotic recurrent networks: programs and data

Abdoulaye Thiam, School of Mathematics and Natural Sciences, Allen University, Columbia, SC 29204, USA

This repository belongs to the paper

> A. Thiam, *Computer-assisted proofs and search with linear and learned return maps for unstable periodic orbits of
> chaotic recurrent networks*, preprint, 2027.

It contains the networks, the programs of the searches and of the proofs, and the data of all the proved orbits. One command checks
all the proofs again.

The programs and data of the companion paper

> A. Thiam, *Computer-assisted proofs with certified itineraries and Floquet multipliers for crossing periodic orbits of
> piecewise-smooth systems*, preprint, 2027

are in the repository [Crossing-Periodic-Orbits](https://github.com/Abdoulaye2210/Crossing-Periodic-Orbits).

<p align="center"><img src="docs/orbits.png" width="680" alt="Three proved periodic orbits of the random network and its return map"></p>

*Three of the proved periodic orbits of the random network with 24 units on two principal components, over a simulated trajectory, and the
return map with the letters A, B and C and the path of the orbit AABAC, as in Figure 1 of the paper. The program `docs/orbits.py` draws this
picture from the files in `results/` and `data/`.*

## What is proved

| Network | Orbits | In the paper | Files |
|---|---|---|---|
| Random network R24 with 24 units | 381 orbits, or 762 with their mirror images | Theorem&nbsp;1.1 | `results/certified_R24.json` |
| Three-cell network Z3 | 119 orbits | Theorem&nbsp;1.2 | `results/certified_ZN3.json` |
| Network L24 trained on the Lorenz system | 39 orbits, one for every word of length two to seven | Theorem&nbsp;1.3 | `results/certified_L24.json` |
| 18 random networks with 24, 48 and 96 units | 191 orbits | Theorem&nbsp;5.2 | `results/networks/*_orbits.json` |

## Contents

1. `figures/` the eight figures of the paper as PDF and PNG files. [This page](figures/README.md) shows all of them.
2. `tables/` the tables of the paper. [This page](tables/README.md) shows all of them, and `tables/csv/` contains each of them as a CSV file.
   The LaTeX files `tab_*.tex` and `numbers.tex` are written by `make_tables.py`, and `printed_tables.tex`
   contains the tables as they are printed in the paper (a few of them in another arrangement, with the same numbers).
3. `code/plnet/` the library.
   1. `nets.py` the networks with rational weights: the random networks and the three-cell network Z3.
   2. `cap.py` the computer-assisted proofs in ball arithmetic: shooting map with exact exponentials of the active units
      (Theorem 3.1, Lemma 3.2), itinerary certificate (Theorem 3.4), Floquet multipliers (Theorem 3.7).
   3. `plsim.c`, `plsim.py` simulation with the exact flow of each region: trajectories, returns to a section, Lyapunov
      exponents, averages of observables, and a fast return map with its derivative.
   4. `symbolic.py` one-dimensional models of a return map, the list of all their cycles by words, and the position along a
      curve (Sections 4.4 and 4.5).
   5. `search.py` the multiple shooting Newton method, close returns, bookkeeping of distinct orbits.
   6. `learn.py` the encoder, decoder and latent map (small multilayer perceptrons written with NumPy) and their training.
   7. `flow.py`, `sim.c`, `fastsim.py` an older floating point flow and a Runge-Kutta simulation (used for some figures).
4. `code/scripts/`
   1. `config.py` the networks R24 and Z3, their sections and the parameters of the searches.
   2. `make_data.py` section points of a long trajectory.
   3. `searches.py NAME METHOD ...` all searches of Sections 5.5 and 5.6; `results/searches_NAME.json`.
   4. `certify_all.py NAME` proofs for the orbits found by the searches; `results/certified_NAME.json`.
   5. `averages.py` averages from trajectories and from the proved orbits, cycle expansions (Section 5.4), with
      `cycleexp.py`.
   6. `ensemble.py` the family of random networks (Section 5.8); `results/networks/`.
   7. `trained.py` training, orbits and proofs of the network L24 (Section 5.9).
   8. `make_tables.py`, `make_figures.py` the tables, numbers and figures of the paper; `pubstyle.py` the colours, lines and
      legends of the figures, and the texts with arrows on their panels.
   9. `check_all.py` one command for all the checks (see below); `distinct.py` the finite comparisons in the proofs of the main
      theorems (the orbits are distinct, mirror images, words, the rank of V), in rational arithmetic.
   10. `independent_check.py` nine proved orbits compared with an adaptive Runge-Kutta method (one minute).
   11. `audit_tables.py` follows all the 730 proved orbits with a simulator of its own, written from the equations of the paper, and
       compares Tables 2 to 5 and 8 to 10 and the list of Appendix D with the result; not part of the proofs. It reads the tables from
       `tables/printed_tables.tex`.
   12. `second_trajectory.py`, `missing_words.py` tests of the one-dimensional models quoted in Sections 5.2, 5.5 and 5.6.
   13. `audit_figures.py` draws the figures once more, reads every curve and point back from the drawings, and compares them with
       values that it computes itself with the simulator of `audit_tables.py`; not part of the proofs. It also checks the legends,
       and that the arrow of every text on a figure ends at the object that the text names (`read_figures.py`).
   14. `test_statements.py` compares the formulas and lemmas of Sections 2 to 5 with second computations on examples (a few minutes on
       one core); not part of the proofs.
   15. `old/` the programs of the grid search of Appendix E.
5. `data/` weights of the networks (`net_*.json`) and section points (`sec_*.npz`; `sec_R24b.npz` is the second trajectory,
   `sec_R24c.npz` the section $`\{z_5 = -1\}`$), the distributions of Figure 2 (`measure_*.npz`), and the section points of the
   random networks of Figure 7 (`sections_ensemble.npz`; `make_figures.py` computes this file again if it is missing).
6. `results/` the results of the searches and the certificates (`certified_*.json` and `networks/*_orbits.json`), which
   contain for each orbit its itinerary and numerical solution in hexadecimal notation, the radius of the proof, and the
   enclosures of the period, of the section points and of the multipliers.

In the programs the units are numbered from 0, in the paper from 1.

## Requirements

Python 3.12 or later, with the versions of the packages used for the paper, and the C compiler `gcc` for the simulator:

    pip install -r requirements.txt

These are numpy 2.5.3, scipy 1.18.1, matplotlib 3.11.2, scikit-learn 1.9.1 and python-flint 0.9.0.

The figures use the letters of CMU Serif, that is, Computer Modern as in the paper (on Debian and Ubuntu the package `fonts-cmu`). Without this font
matplotlib takes its own copy of Computer Modern.

## Checking everything with one command

    cd code/scripts
    python3 check_all.py

This does all the 730 proofs again from the stored numerical solutions, compares the new periods and multipliers with the stored ones,
runs `distinct.py`, rebuilds all the tables in a temporary directory and compares them with those in `tables/`. The searches play no role. The time on
two cores at 2.1 GHz is about 30 minutes, half of it for a few long orbits of the networks with 48 units.
`python3 check_all.py --every 20` checks every twentieth orbit in about two minutes, and `python3 check_all.py R24`,
`python3 check_all.py ZN3`, `python3 check_all.py L24` and `python3 check_all.py ensemble` check one part.

    python3 audit_tables.py

checks the printed tables in another way, with code that is not used by the proofs (a few minutes on two cores). It reports every printed
number that differs from its own value by more than the rounding of the last digit.

    python3 audit_figures.py

does the same for the eight figures (about four minutes on two cores). It prints one line for each check and ends with the number of checks
that failed. `python3 audit_figures.py R24 Z3` checks single figures; the names are those of the files `figs/fig_NAME.pdf`.

## Running everything again

    cd code/scripts
    python3 make_data.py R24 R24c; python3 make_data.py R24 --second
    python3 searches.py R24 linear --K 15 --label linear15                     # words up to length 15
    python3 certify_all.py R24
    python3 averages.py traj; python3 averages.py orbits
    python3 searches.py R24 close random1 linear curve kernel1 \
            linear_nn1 learned1 rollout1 --K 13                                # and other seeds
    python3 searches.py R24 linear learned1 --data B --K 13
    python3 searches.py R24c close random1 linear curve kernel1 \
            linear_nn1 learned1 rollout1 --K 10
    python3 second_trajectory.py; python3 missing_words.py
    python3 ensemble.py survey 24 48 96; python3 ensemble.py exponents
    python3 ensemble.py run E24 E48 E96
    python3 trained.py train; python3 trained.py orbits 7
    python3 trained.py prove; python3 trained.py lorenz
    python3 make_tables.py; python3 make_figures.py

The figures are written to `figs/`, the tables to `tables/`.

## How to cite

Please cite the paper:

```bibtex
@unpublished{Thiam2027RecurrentNetworks,
  author = {Thiam, Abdoulaye},
  title  = {Computer-assisted proofs and search with linear and learned return maps
            for unstable periodic orbits of chaotic recurrent networks},
  note   = {Preprint},
  year   = {2027}
}
```

The programs and data can be cited as

```bibtex
@misc{Thiam2026RecurrentNetworksCode,
  author       = {Thiam, Abdoulaye},
  title        = {Unstable periodic orbits of chaotic recurrent networks: programs and data},
  howpublished = {GitHub repository,
                  \url{https://github.com/Abdoulaye2210/Periodic-Orbits-Recurrent-Networks}},
  year         = {2026}
}
```

## License

Copyright 2026, 2027 Abdoulaye Thiam.

Everything in this repository (programs, data, results, figures and tables) is published under the license
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
You may use, share and change the material if you name the author, give a link to the license and say what you changed.
The full text of the license is in the file `LICENSE`.
