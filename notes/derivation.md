# Kalman filter for a time-varying hedge ratio

## 1. Model

Let $y_t = \log P^{MA}_t$ and $x_t = \log P^{V}_t$. A static pairs model assumes
$y_t = \alpha + \beta x_t + \varepsilon_t$ with fixed $\alpha, \beta$. Here both are
allowed to drift. Stack them into the state $\theta_t = (\alpha_t, \beta_t)^\top$.

**State (transition) equation**, a random walk:

$$\theta_t = \theta_{t-1} + w_t, \qquad w_t \sim \mathcal N(0, W), \qquad W = \tfrac{\delta}{1-\delta} I_2$$

**Observation equation**, linear in the state:

$$y_t = H_t \theta_t + v_t, \qquad H_t = (1,\; x_t), \qquad v_t \sim \mathcal N(0, V)$$

$w_t$ and $v_t$ are independent of each other and over time. $\delta$ controls how
fast the hedge ratio may move, and $V$ is the noise of the spread around its
current mean.

Because the model is linear and Gaussian, the posterior of $\theta_t$ given
$y_{1:t}$ stays Gaussian, $\theta_t \mid y_{1:t} \sim \mathcal N(\hat\theta_{t|t}, P_{t|t})$,
so it is fully described by its mean and covariance. The filter updates these two
recursively.

## 2. Predict step

Given $\theta_{t-1} \mid y_{1:t-1} \sim \mathcal N(\hat\theta_{t-1|t-1}, P_{t-1|t-1})$, the
transition equation gives

$$\hat\theta_{t|t-1} = \mathbb E[\theta_{t-1} + w_t \mid y_{1:t-1}] = \hat\theta_{t-1|t-1}$$

$$P_{t|t-1} = \operatorname{Var}(\theta_{t-1} + w_t \mid y_{1:t-1}) = P_{t-1|t-1} + W$$

The covariance adds because $w_t$ is independent of $\theta_{t-1}$. Intuitively, the
best guess does not move, but uncertainty grows, because the hedge ratio may have
drifted since yesterday.

## 3. Joint distribution of state and new observation

From the observation equation, conditional on $y_{1:t-1}$:

$$\mathbb E[y_t] = H_t \hat\theta_{t|t-1}$$

$$S_t := \operatorname{Var}(y_t) = H_t P_{t|t-1} H_t^\top + V$$

$$\operatorname{Cov}(\theta_t, y_t) = \operatorname{Cov}(\theta_t, H_t\theta_t + v_t) = P_{t|t-1} H_t^\top$$

so $(\theta_t, y_t)$ is jointly Gaussian:

$$\begin{pmatrix}\theta_t \\ y_t\end{pmatrix} \Bigg|\, y_{1:t-1}
\sim \mathcal N\!\left(\begin{pmatrix}\hat\theta_{t|t-1} \\ H_t\hat\theta_{t|t-1}\end{pmatrix},
\begin{pmatrix} P_{t|t-1} & P_{t|t-1}H_t^\top \\ H_t P_{t|t-1} & S_t\end{pmatrix}\right)$$

## 4. Update step (multivariate Gaussian conditioning)

For a jointly Gaussian $(a, b)$, the conditional distribution is
$a \mid b \sim \mathcal N\big(\mu_a + \Sigma_{ab}\Sigma_{bb}^{-1}(b - \mu_b),\; \Sigma_{aa} - \Sigma_{ab}\Sigma_{bb}^{-1}\Sigma_{ba}\big)$.
Applying this with $a = \theta_t$, $b = y_t$:

**Innovation** (one-step prediction error):
$$e_t = y_t - H_t \hat\theta_{t|t-1}$$

**Kalman gain:**
$$K_t = P_{t|t-1} H_t^\top S_t^{-1}$$

**Posterior mean and covariance:**
$$\hat\theta_{t|t} = \hat\theta_{t|t-1} + K_t e_t$$
$$P_{t|t} = P_{t|t-1} - K_t S_t K_t^\top = (I - K_t H_t) P_{t|t-1}$$

The gain is large when the state is uncertain ($P$ large) relative to the
observation noise ($V$ small). The filter then trusts the new price more and moves
the hedge ratio further.

In code, the covariance update uses the algebraically equivalent **Joseph form**,
$P_{t|t} = (I - K_tH_t)P_{t|t-1}(I - K_tH_t)^\top + K_t V K_t^\top$, which stays
symmetric and positive semi-definite despite rounding errors.

## 5. Trading signal: standardised innovations

Under the model, $e_t \mid y_{1:t-1} \sim \mathcal N(0, S_t)$, so

$$z_t = \frac{e_t}{\sqrt{S_t}} \sim \mathcal N(0, 1)$$

and the $z_t$ are independent over time. A large $|z_t|$ means the spread is
unusually far from where the filter expected it to be. The strategy goes short the
spread (short MA, long $\hat\beta_t$ of V) when $z_t > z_{entry}$, long it when
$z_t < -z_{entry}$, and closes the position when $z_t$ crosses 0.

$z_t$ uses only $y_{1:t}$ and the hedge is $\hat\beta_{t|t}$, so a position decided
at the close of day $t$ earns day $t+1$ returns, with no look-ahead.

## 6. Estimating $\delta$ and $V$

The innovations give the exact Gaussian log-likelihood
(prediction-error decomposition):

$$\log L(\delta, V) = -\tfrac12 \sum_t \left[\log(2\pi S_t) + \frac{e_t^2}{S_t}\right]$$

This is maximised numerically over $(\log\delta, \log V)$ using formation-window data
only. In the walk-forward variant, it is re-maximised each January on all
earlier data.

## 7. Calibration check

If the model is right, $z_t$ should have mean 0, standard deviation 1 and no
autocorrelation. On the formation window, the fitted model gives std 1.00. In the
test period it falls to about 0.4–0.9. As $x_t$ trends upward, the
$x_t^2 \operatorname{Var}(\beta_t)$ term in $S_t$ grows, so the filter overstates its
own uncertainty. The test-period signal is therefore conservative, firing less
often than the nominal threshold implies. Walk-forward re-estimation reduces this
but doesn't remove it.
