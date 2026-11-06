# Predicting the Syracuse Fall Time

For an odd integer $n\ge 3$, define the **Syracuse map** by

$$
\operatorname{Syr}(n)=\frac{3n+1}{2^{\nu_2(3n+1)}},
$$

where $\nu_2(m)$ is the largest nonnegative integer $a$ such that $2^a$ divides $m$.

Starting at $n_0=n$, let $n_{j+1}=\operatorname{Syr}(n_j)$. The **fall time** is

$$
\sigma(n)=\min\{j\ge 1 : n_j<n\},
$$

provided that at least for once the orbit falls below $n$. For example,

$$
7\longrightarrow11\longrightarrow17\longrightarrow13\longrightarrow5,
$$

so $\sigma(7)=4$.

We study whether the fall time can be predicted using low binary digits and related arithmetic features. The models include linear regression, residue-class lookup, and a feedforward neural network.