# Tables of the paper

> A. Thiam, *Computer-assisted proofs and search with linear and learned return maps for unstable periodic orbits of chaotic recurrent networks*, preprint, 2027.

This page shows the 11 numbered tables of the paper. Each of them is also a CSV file in `csv/`, with plain names and numbers such as `2.8e-13`; the words of the orbits
are to be read as text there, since some of them begin with the digit 0. The files `tab_*.tex`, `numbers.tex` and `printed_tables.tex` are the LaTeX tables.
The tables are published under the license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Table 1

Numerical data of the attractors of $R24$ and $Z3$: Lyapunov exponents, Lyapunov dimension $D$ and mean return time $\bar T$ to the section, with standard errors in units of the last digit in parentheses. [CSV](csv/table_01_attractors.csv)

| network | λ<sub>1</sub> | λ<sub>2</sub> | λ<sub>3</sub> | D | T̄ |
|---|---|---|---|---|---|
| R<sub>24</sub> | 0.0615(1) | −0.000001(9) | −0.6732(3) | 2.09 | 7.1659(7) |
| Z<sub>3</sub> | 0.1407(3) | 0.00000(1) | −0.6349(2) | 2.22 | 6.12(1) |

## Table 2

The network $R24$: number of cycles with $k$ points of the one-dimensional map $\psi$, number of the proved orbits with $k$ crossings, smallest and largest number $M$ of switching events per period, smallest and largest modulus of the unstable multiplier $\mu_1$, and number of orbits found by close returns, which were used for $k\le13$. [CSV](csv/table_02_R24_orbits.csv)

| k | cycles of ψ | orbits | M | \|μ<sub>1</sub>\| | close returns |
|---|---|---|---|---|---|
| 1 | 1 | 1 | 8 | 2.33 | 1 |
| 2 | 1 | 1 | 16 | 3.76 | 1 |
| 3 | 0 | 0 |  |  | 0 |
| 4 | 1 | 1 | 32 | 15.7 | 1 |
| 5 | 4 | 4 | 42 to 44 | 4.99 to 26.8 | 4 |
| 6 | 2 | 2 | 48 to 50 | 58.7 to 73.2 | 2 |
| 7 | 4 | 4 | 56 to 60 | 24.9 to 159 | 4 |
| 8 | 5 | 5 | 64 to 66 | 37.7 to 382 | 3 |
| 9 | 12 | 12 | 72 to 76 | 29.8 to 879 | 7 |
| 10 | 16 | 16 | 80 to 88 | 41.9 to 2.06·10<sup>3</sup> | 9 |
| 11 | 24 | 24 | 88 to 94 | 48.4 to 4.80·10<sup>3</sup> | 7 |
| 12 | 33 | 33 | 96 to 104 | 135 to 1.12·10<sup>4</sup> | 12 |
| 13 | 54 | 54 | 104 to 110 | 191 to 2.61·10<sup>4</sup> | 18 |
| 14 | 88 | 88 | 112 to 122 | 147 to 6.09·10<sup>4</sup> | – |
| 15 | 140 | 136 | 120 to 132 | 214 to 1.42·10<sup>5</sup> | – |
| total | 385 | 381 |  |  | 69 |

## Table 3

The network $R24$: number $O_k$ of proved orbits with $k$ crossings, number $N_k$ of the corresponding periodic points of $P^k$, and growth rate. [CSV](csv/table_03_R24_growth.csv)

| k | O<sub>k</sub> | N<sub>k</sub> | (1/k) log N<sub>k</sub> | k | O<sub>k</sub> | N<sub>k</sub> | (1/k) log N<sub>k</sub> |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 1 | 0.00 | 9 | 12 | 109 | 0.52 |
| 2 | 1 | 3 | 0.55 | 10 | 16 | 183 | 0.52 |
| 3 | 0 | 1 | 0.00 | 11 | 24 | 265 | 0.51 |
| 4 | 1 | 7 | 0.49 | 12 | 33 | 415 | 0.50 |
| 5 | 4 | 21 | 0.61 | 13 | 54 | 703 | 0.50 |
| 6 | 2 | 15 | 0.45 | 14 | 88 | 1263 | 0.51 |
| 7 | 4 | 29 | 0.48 | 15 | 136 | 2061 | 0.51 |
| 8 | 5 | 47 | 0.48 |  |  |  |  |

## Table 4

The network $R24$: number $N_k$ of fixed points of $P^k$ on the proved orbits, sum $\Gamma_k$, weighted average $\lambda^{(k)}$, average with equal weights divided by $\bar T$, and largest difference between the distribution function of the first principal component along a trajectory and over the fixed points of $P^k$, with the weights $1/\lvert \Lambda\rvert$ and with equal weights. [CSV](csv/table_04_R24_averages.csv)

<table>
<tr><th rowspan="2">k</th><th rowspan="2">N<sub>k</sub></th><th rowspan="2">Γ<sub>k</sub></th><th colspan="2">average of log |Λ|</th><th colspan="2">distance of distributions</th></tr>
<tr><th>λ<sup>(k)</sup></th><th>equal weights</th><th>weights 1/|Λ|</th><th>equal weights</th></tr>
<tr><td>1</td><td>1</td><td>0.429</td><td>0.1262</td><td>0.1182</td><td>0.551</td><td>0.551</td></tr>
<tr><td>2</td><td>3</td><td>0.716</td><td>0.0995</td><td>0.1010</td><td>0.205</td><td>0.218</td></tr>
<tr><td>3</td><td>1</td><td>0.079</td><td>0.1262</td><td>0.1182</td><td>0.551</td><td>0.551</td></tr>
<tr><td>4</td><td>7</td><td>0.431</td><td>0.0974</td><td>0.0981</td><td>0.146</td><td>0.146</td></tr>
<tr><td>5</td><td>21</td><td>2.448</td><td>0.0551</td><td>0.0659</td><td>0.093</td><td>0.068</td></tr>
<tr><td>6</td><td>15</td><td>0.228</td><td>0.0980</td><td>0.0980</td><td>0.138</td><td>0.138</td></tr>
<tr><td>7</td><td>29</td><td>0.613</td><td>0.0726</td><td>0.0831</td><td>0.153</td><td>0.142</td></tr>
<tr><td>8</td><td>47</td><td>0.496</td><td>0.0735</td><td>0.0872</td><td>0.170</td><td>0.123</td></tr>
<tr><td>9</td><td>109</td><td>1.192</td><td>0.0638</td><td>0.0776</td><td>0.084</td><td>0.074</td></tr>
<tr><td>10</td><td>183</td><td>1.478</td><td>0.0598</td><td>0.0771</td><td>0.046</td><td>0.056</td></tr>
<tr><td>11</td><td>265</td><td>1.114</td><td>0.0605</td><td>0.0798</td><td>0.036</td><td>0.079</td></tr>
<tr><td>12</td><td>415</td><td>0.676</td><td>0.0696</td><td>0.0819</td><td>0.076</td><td>0.088</td></tr>
<tr><td>13</td><td>703</td><td>0.669</td><td>0.0692</td><td>0.0817</td><td>0.046</td><td>0.086</td></tr>
<tr><td>14</td><td>1263</td><td>1.033</td><td>0.0636</td><td>0.0796</td><td>0.036</td><td>0.072</td></tr>
<tr><td>15</td><td>2061</td><td>1.003</td><td>0.0632</td><td>0.0800</td><td>0.025</td><td>0.071</td></tr>
</table>

## Table 5

The network $R24$: the cycle expansions (5.3) truncated at the length $N$: value $Q_N(0,0)$, mean return time, Lyapunov exponent, and averages of $z_{16}$, $z_{16}^2$, $z_5z_{16}$ and $z_3^2$. The last two rows give the averages (5.2) over the fixed points of $P^{15}$ and the averages over trajectories of total length $10^6$, with standard errors in units of the last digit in parentheses. [CSV](csv/table_05_R24_cycle_expansions.csv)

| N | Q<sub>N</sub>(0,0) | T̄ | λ<sub>1</sub> | z<sub>16</sub> | z<sub>16</sub><sup>2</sup> | z<sub>5</sub>z<sub>16</sub> | z<sub>3</sub><sup>2</sup> |
|---|---|---|---|---|---|---|---|
| 5 | −0.1039 | 7.1784 | 0.0662 | 0.9529 | 0.9648 | −1.4731 | 1.6641 |
| 8 | 0.0707 | 7.1381 | 0.0691 | 0.9519 | 0.9625 | −1.4705 | 1.6535 |
| 10 | 0.0361 | 7.1575 | 0.0665 | 0.9522 | 0.9632 | −1.4716 | 1.6570 |
| 11 | −0.0127 | 7.1587 | 0.0630 | 0.9523 | 0.9635 | −1.4718 | 1.6583 |
| 12 | 0.0080 | 7.1618 | 0.0640 | 0.9524 | 0.9637 | −1.4719 | 1.6592 |
| 13 | 0.0187 | 7.1614 | 0.0646 | 0.9524 | 0.9637 | −1.4719 | 1.6591 |
| 14 | 0.0152 | 7.1598 | 0.0645 | 0.9524 | 0.9636 | −1.4718 | 1.6585 |
| 15 | 0.0184 | 7.1602 | 0.0647 | 0.9524 | 0.9636 | −1.4718 | 1.6586 |
| weights, k=15 | – | 7.1740 | 0.0632 | 0.9532 | 0.9656 | −1.4732 | 1.6665 |
| trajectory | – | 7.1659(7) | 0.0615(1) | 0.95259(3) | 0.96413(6) | −1.47226(5) | 1.6608(3) |

## Table 6

The network $R24$, section $\{z_{16}=1\}$, $k\le13$: error of the one-dimensional model in percent (Section 4.4), training time of the model in seconds, Newton runs, converged runs, distinct orbits, orbits with $k=13$, evaluations of the $k$ return maps with their derivatives, and wall-clock time in seconds. The random segments were run five times and the models with random initial weights three times. A dash means that the search uses no model or no training. [CSV](csv/table_06_R24_searches.csv)

| first guesses | error | training | runs | converged | orbits | k=13 | evaluations | time |
|---|---|---|---|---|---|---|---|---|
| close returns | – | – | 780 | 775 | 69 | 18 | 3726 | 39 |
| random segments | – | – | 260 | 154 to 167 | 53 to 61 | 7 to 10 | 8462 to 9560 | 83 to 126 |
| linear coordinate | 2.1 | – | 157 | 157 | 157 | 54 | 669 | 14 |
| position along the curve | 1.8 | – | 157 | 157 | 157 | 54 | 653 | 14 |
| kernel principal component | 40.7 | 3 | 8 | 8 | 2 | 0 | 36 | 4 |
| linear coordinate, neural map | 2.2 | 27 to 34 | 159 | 157 | 157 | 54 | 1126 to 1156 | 53 to 55 |
| learned latent map | 1.5 | 45 to 48 | 163 | 157 | 157 | 54 | 1998 to 2086 | 73 to 82 |
| learned, rollout loss | 1.6 to 10.4 | 120 to 123 | 107 to 149 | 95 to 145 | 61 to 144 | 17 to 49 | 1521 to 3782 | 142 to 181 |
| fitted to the second trajectory |  |  |  |  |  |  |  |  |
| linear coordinate | 2.1 | – | 157 | 157 | 157 | 54 | 668 | 13 |
| learned latent map | 1.5 | 49 | 169 | 157 | 157 | 54 | 3423 | 117 |

## Table 7

The network $R24$, section $\{z_5=-1\}$, $k\le10$: the same quantities as in Table 6, with the orbits with $k=10$ in the sixth column of numbers. Theorem 1.1 gives 46 orbits with $k\le10$, of which 16 have $k=10$. [CSV](csv/table_07_R24_bent_section.csv)

| first guesses | error | training | runs | converged | orbits | k=10 | evaluations | time |
|---|---|---|---|---|---|---|---|---|
| close returns | – | – | 600 | 600 | 34 | 10 | 1939 | 16 |
| random segments | – | – | 200 | 118 to 134 | 30 to 35 | 7 to 10 | 6012 to 7348 | 43 to 57 |
| linear coordinate | 13.6 | – | 36 | 36 | 34 | 12 | 165 | 2 |
| position along the curve | 0.4 | – | 46 | 46 | 46 | 16 | 147 | 3 |
| kernel principal component | 37.3 | 3 | 373 | 373 | 15 | 2 | 2317 | 28 |
| linear coordinate, neural map | 13.7 | 26 | 34 | 34 | 33 to 34 | 12 | 157 to 162 | 29 |
| learned latent map | 9.1 to 9.9 | 44 | 20 to 40 | 20 to 40 | 20 | 6 | 94 to 194 | 45 to 47 |
| learned, rollout loss | 15.1 to 19.3 | 116 to 122 | 34 to 36 | 33 to 36 | 22 to 36 | 7 to 12 | 157 to 445 | 119 to 127 |

## Table 8

The network $Z3$: Newton runs and distinct orbits obtained by close returns and by the learned map, number of proved orbits in the union, number $M$ of switching events per period, and modulus of the unstable multiplier. [CSV](csv/table_08_Z3_orbits.csv)

<table>
<tr><th rowspan="2">k</th><th colspan="2">close returns</th><th colspan="2">learned map</th><th rowspan="2">proved</th><th rowspan="2">M</th><th rowspan="2">|μ<sub>1</sub>|</th></tr>
<tr><th>runs</th><th>orbits</th><th>runs</th><th>orbits</th></tr>
<tr><td>1</td><td>60</td><td>1</td><td>2</td><td>1</td><td>1</td><td>6</td><td>2.96</td></tr>
<tr><td>2</td><td>60</td><td>1</td><td>4</td><td>1</td><td>1</td><td>12</td><td>7.99</td></tr>
<tr><td>3</td><td>60</td><td>7</td><td>2</td><td>2</td><td>7</td><td>18 to 72</td><td>21.2 to 9.86·10<sup>4</sup></td></tr>
<tr><td>4</td><td>60</td><td>14</td><td>11</td><td>8</td><td>18</td><td>24 to 96</td><td>6.61 to 1.09·10<sup>4</sup></td></tr>
<tr><td>5</td><td>60</td><td>12</td><td>12</td><td>10</td><td>15</td><td>30 to 88</td><td>14.3 to 1.14·10<sup>3</sup></td></tr>
<tr><td>6</td><td>60</td><td>2</td><td>9</td><td>5</td><td>7</td><td>36 to 84</td><td>6.61 to 1.24·10<sup>5</sup></td></tr>
<tr><td>7</td><td>60</td><td>14</td><td>28</td><td>21</td><td>32</td><td>42 to 130</td><td>44.3 to 4.17·10<sup>5</sup></td></tr>
<tr><td>8</td><td>60</td><td>7</td><td>42</td><td>32</td><td>38</td><td>48 to 134</td><td>54.8 to 1.45·10<sup>6</sup></td></tr>
<tr><td>total</td><td>480</td><td>58</td><td>110</td><td>80</td><td>119</td><td></td><td></td></tr>
</table>

## Table 9

Random networks with $n$ units: seed, largest Lyapunov exponent and Lyapunov dimension $D$ with standard errors in units of the last digit, section, number of pieces of the section set, smallest error of a one-dimensional model on the planes considered, in percent (Section 4.4; no value if it is above one hundred), number of cycles of the model and of orbits obtained from them (only for the two networks with a section near a curve), number of orbits obtained from close returns, number of proved orbits, and ranges of the number $M$ of switching events and of the number of units that leave saturation. [CSV](csv/table_09_random_networks.csv)

| n | seed | λ<sub>1</sub> | D | section | pieces | error | cycles / orbits | close | proved | M | active |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 24 | 6 | 0.0618(8) | 2.092(1) | z<sub>16</sub>=−1 | 1 | 0.2 | 46 / 46 | 24 | 30 | 8 to 76 | 7 to 8 |
| 24 | 9 | 0.301(4) | 4.24(2) | z<sub>14</sub>=−1 | 1 | – | – | 14 | 14 | 142 to 584 | 24 |
| 24 | 14 | 0.171(3) | 2.86(2) | z<sub>2</sub>=1 | 1 | – | – | 33 | 20 | 112 to 516 | 24 |
| 24 | 17 | 0.107(3) | 2.39(1) | z<sub>18</sub>=−1 | 1 | – | – | 18 | 18 | 102 to 582 | 24 |
| 24 | 26 | 0.226(2) | 3.441(7) | z<sub>23</sub>=−1 | 1 | – | – | 26 | 20 | 58 to 298 | 14 to 22 |
| 24 | 28 | 0.038(1) | 2.103(3) | z<sub>5</sub>=1 | 1 | 13.7 | – | 5 | 5 | 132 to 424 | 24 |
| 24 | 42 | 0.044(1) | 2.230(6) | z<sub>23</sub>=1 | 4 | 18.2 | – | 9 | 9 | 180 to 490 | 24 |
| 24 | 51 | 0.276(3) | 4.29(1) | z<sub>14</sub>=1 | 1 | – | – | 8 | 8 | 132 to 752 | 22 to 24 |
| 24 | 61 | 0.048(1) | 2.247(5) | z<sub>21</sub>=1 | 1 | – | – | 7 | 7 | 102 to 226 | 11 to 12 |
| 24 | 62 | 0.0250(4) | 2.0537(8) | z<sub>3</sub>=1 | 3 | 0.02 | 20 / 20 | 13 | 20 | 144 to 1002 | 24 |
| 48 | 1 | 0.252(5) | 4.03(3) | z<sub>30</sub>=−1 | 1 | – | – | 3 | 3 | 46 to 344 | 20 to 45 |
| 48 | 5 | 0.285(4) | 4.46(3) | z<sub>4</sub>=1 | 1 | – | – | 4 | 4 | 122 to 608 | 34 to 47 |
| 48 | 8 | 0.183(3) | 3.67(3) | z<sub>26</sub>=−1 | 1 | – | – | 17 | 11 | 278 to 594 | 48 |
| 48 | 10 | 0.177(4) | 3.14(2) | z<sub>7</sub>=1 | 1 | – | – | 8 | 8 | 12 to 402 | 11 to 47 |
| 48 | 12 | 0.144(2) | 3.121(8) | z<sub>39</sub>=1 | 1 | – | – | 36 | 12 | 14 to 124 | 12 to 15 |
| 96 | 1 | 0.424(4) | 8.63(5) | z<sub>93</sub>=1 | 1 | – | – | 0 | 0 | – | – |
| 96 | 2 | 0.435(4) | 8.76(4) | z<sub>57</sub>=1 | 1 | – | – | 0 | 0 | – | – |
| 96 | 3 | 0.293(7) | 5.8(1) | z<sub>42</sub>=1 | 1 | – | – | 4 | 2 | 98 to 110 | 29 to 30 |

## Table 10

The trained network $L24$: words with two to five letters, number $M$ of switching events, minimal period $T$ of the orbit of the network, period $T_{\mathrm{Lor}}$ of the orbit of the Lorenz system with the same word, relative difference in percent, and unstable multipliers of the two orbits. The columns $M$, $T$ and $\mu_1$ refer to the proved orbits, and the values for the Lorenz system are numerical. The words with six and seven letters are in Appendix C. [CSV](csv/table_10_trained_network.csv)

| word | M | T | T<sub>Lor</sub> | % | μ<sub>1</sub> | μ<sub>Lor</sub> |
|---|---|---|---|---|---|---|
| LR | 64 | 1.542826 | 1.55865 | −1.02 | 5.9713 | 4.71 |
| LLR | 92 | 2.290049 | 2.30591 | −0.69 | 8.9470 | 9.17 |
| LRR | 90 | 2.315943 | 2.30591 | +0.44 | 9.7011 | 9.17 |
| LLLR | 118 | 3.001098 | 3.02358 | −0.74 | 14.922 | 16.11 |
| LLRR | 126 | 3.071165 | 3.08428 | −0.43 | 17.000 | 19.84 |
| LRRR | 106 | 3.064498 | 3.02358 | +1.35 | 22.646 | 16.11 |
| LLLLR | 136 | 3.694029 | 3.72564 | −0.85 | 21.102 | 26.91 |
| LLLRR | 152 | 3.800574 | 3.82025 | −0.52 | 36.733 | 37.12 |
| LLRLR | 160 | 3.836514 | 3.86954 | −0.85 | 49.161 | 43.94 |
| LLRRR | 144 | 3.839098 | 3.82025 | +0.49 | 28.720 | 37.12 |
| LRLRR | 158 | 3.857378 | 3.86954 | −0.31 | 53.208 | 43.94 |
| LRRRR | 120 | 3.773288 | 3.72564 | +1.28 | 43.541 | 26.91 |

## Table 11

The network $R24$: the searches with a grid. Training time of the model in seconds (for the adaptive training, with the first training included), Newton runs, converged runs, distinct orbits with $k\le13$, orbits with $k=13$, Newton iterations, and evaluations of the $k$ return maps with their derivatives. [CSV](csv/table_11_R24_grid_searches.csv)

| first guesses | training | runs | converged | orbits | k=13 | iterations | evaluations |
|---|---|---|---|---|---|---|---|
| close returns | – | 780 | 779 | 69 | 18 | 2588 | 2800 |
| random segments | – | 260 | 157 | 53 | 6 | 2127 | 9183 |
| linear coordinate | – | 156 | 156 | 156 | 53 | 666 | 666 |
| linear coordinate, neural map | 29 | 158 | 156 | 156 | 53 | 747 | 1157 |
| kernel principal component | 2 | 29 | 29 | 2 | 0 | 137 | 137 |
| learned latent map | 50 | 163 | 152 | 152 | 50 | 979 | 3109 |
| learned, rollout loss | 118 | 152 | 150 | 150 | 51 | 649 | 1043 |
| learned, adaptive training | 77 | 167 | 152 | 152 | 50 | 1099 | 4071 |
| fitted to the second trajectory |  |  |  |  |  |  |  |
| linear coordinate | – | 161 | 159 | 157 | 54 | 736 | 1110 |
| learned latent map | 45 | 167 | 152 | 152 | 50 | 1108 | 4085 |
| all searches |  |  |  | 157 | 54 |  |  |

## Tables of the appendices

1. Weights of the network R24 (Appendix B): [CSV](csv/appendix_B_weights_R24.csv)
2. Weights of the network L24 (Appendix C): [CSV](csv/appendix_C_weights_L24.csv)
3. The 39 orbits of the network L24 (Table 10 and its continuation in Appendix C): [CSV](csv/appendix_C_orbits_L24.csv)
4. The 381 orbits of the network R24 (Appendix D), with the words written out: [CSV](csv/appendix_D_orbits_R24.csv)
