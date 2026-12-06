# Training-Sequence-Aided Channel Estimation and Equalization

## Channel Estimation and Equalization Based on Training Sequences: A Modular Simulation Platform for End-to-End Baseband Links

A pure-Python **baseband communication link simulation platform**. The transmitter modulates an arbitrary file into QPSK symbols and prepends a known training sequence to the head of the frame; the channel layer applies multipath convolution and Gaussian noise; the receiver, with nothing but the received signal and pre-agreed protocol parameters, completes frame timing, channel estimation, equalization, and bit-by-bit recovery.

The design goal of the platform is **one continuous link in which every stage can be swapped out**: from training sequence, modulation, channel, noise, synchronization, estimation, and equalization through evaluation, the stages are independent of one another and their interfaces are fixed. A researcher who wants to test a new training sequence, a new equalization algorithm, or a new channel model need only replace the corresponding module; nothing else has to change. The audio file serves here as **a payload for verifying end-to-end correctness**, not as the system's intended purpose.

---

## Table of Contents

1. Motivation and Scope
2. Platform Architecture
3. Signal Model
4. Protocol Specification
5. Receiver Algorithms
6. Channel and Noise Models
7. Extension Guide
8. Module and Function Reference
9. Command-Line Reference
10. Data Artifacts
11. Complexity and Scale
12. Known Issues
13. Limitations
14. Environment and Reproduction
- Appendix A: A Complete Run Log

---

## 1. Motivation and Scope

### 1.1 Purpose of the Project

A noisy multipath channel inflicts two kinds of damage at once: **intersymbol interference (ISI)** and **additive noise**. To recover bits from it, the receiver must perform:

1. Timing
2. Channel estimation
3. Equalization

The standard engineering practice is to have the transmitter first send a block of symbols **known to both ends** — the training sequence (also commonly called the pilot or probe) — which the receiver uses to accomplish all three tasks at once. This is exactly the mechanism used by dial-up modems, GSM, LTE, and similar systems.

The platform implements this mechanism in full and splits the link into several **mutually independent modules with fixed interfaces**:

> **What is fixed is the data contract between modules (symbol arrays + protocol parameters), not any particular algorithm.
The training sequence, modulation, channel, noise, synchronization, estimation, equalization, and evaluation can each be replaced.**
> 

It can therefore be used to experiment with "how far a given channel degrades the link", as well as with "how much a different equalization algorithm can win back" or "whether a different training sequence improves timing" — the object of comparison is up to the user, and the link itself need not be rebuilt.

### 1.2 Common Misconceptions

To prevent misreading, the boundaries are stated plainly:

- It is not a hardware system; it has **not** been validated through a sound card, an oscilloscope, or an SDR;
- It is not a complete communication-standard implementation; it has **no** error-correcting coding, interleaving, carrier synchronization, or timing tracking;
- It is not a denoising tool — "recovery" means **recovering bits**, not beautifying audio;
- The channel acts on the **symbol sequence** and has no physical correspondence to the audio sample rate; the audio is merely payload bytes.

### 1.3 What Is Fixed Is the Interface, Not the Algorithm

The platform's reusability does not come from "some module being hard-coded" but from **the stability of the data contract between modules**. The entire link rests on only two conventions:

1. Modules exchange only two kinds of data: a one-dimensional `complex128` symbol array (`.npy`) and protocol parameters in JSON.
2. The receiver is allowed to see only `out/rx.npy` and `out/probe.json`; the true channel and the original file are invisible to it.

As long as these two conventions hold, any stage can be replaced. By "how many places must change", replacements fall into four categories:

| Category | Modules | Where to change | Typical replacements |
| --- | --- | --- | --- |
| **Protocol** (transmitter and receiver must agree) | training sequence, modulation scheme, frame structure | transmitter + receiver | m-sequence, 16QAM, cyclic prefix |
| **Physical** (affects propagation only) | channel, noise | channel side only | measured impulse response, Rayleigh fading with Doppler |
| **Receiver algorithm** | timing, channel estimation, equalization, decision | receiver side only | MMSE, RLS, decision-feedback equalization, maximum-likelihood sequence detection |
| **Evaluation** | metrics, visualization | evaluation side only | PSNR, error vector magnitude (EVM), throughput |

> This table answers "where do I start if I want to study X": first identify which category X belongs to, and you know whether one place or two must change. Protocol changes must be made at both ends; otherwise the transmitter and receiver operate under inconsistent assumptions and the link fails outright. The other three categories need only one side changed.
> 

**What already works**: every stage above has a working implementation and passes end-to-end verification (§7). This means any replacement is compared against **a baseline that already runs**, rather than debugging a link from scratch — which is precisely what distinguishes this platform from "a few scattered algorithm implementations".

---

## 2. Platform Architecture

### 2.1 Layers

```mermaid
flowchart TB
    subgraph L1["① Offline design · probe_*.py / prime_and_m.py"]
        direction LR
        A1["Length feasibility<br/>prime_and_m.py"] --> A2["Sequence selection<br/>probe_m / probe_zc / probe_random"] --> A3["Seven-candidate comparison<br/>probe_compare.py"]
    end
    subgraph L2["② Protocol layer · transmitter · transform.py"]
        direction LR
        B1["File → bits"] --> B2["QPSK mapping"] --> B3["Framing"]
    end
    subgraph L3["③ Physical layer · channel.py"]
        direction LR
        C1["Multipath convolution"] --> C2["AWGN"]
    end
    subgraph L4["④ Protocol layer · receiver · restore.py"]
        direction LR
        D1["Timing"] --> D2["Channel estimation"] --> D3["Equalization"] --> D4["Decision"]
    end
    subgraph L5["⑤ Evaluation layer · evaluate.py"]
        direction LR
        E1["Byte level"] --> E2["Bit level"] --> E3["Audio level"]
    end

    A3 -.->|"out/probe_for_transform.json"| B3
    B3 -->|"out/tx.npy"| C1
    C2 -->|"out/rx.npy"| D1
    D4 -->|"Recovered file"| E1
```

### 2.2 Data Flow

```mermaid
flowchart TD
    SRC["Source file<br/>48 kHz · stereo · 16-bit WAV"] -->|"transform.py"| TX["out/tx.npy<br/>[ training sequence Np=127 / QPSK data ]"]
    TX -->|"channel.py"| RX["out/rx.npy<br/>zeros(37) ++ conv(tx, h) + AWGN"]
    RX -->|"restore.py"| REC["Recovered file<br/>out/recovered.wav / recovered_no.wav"]
    REC -->|"evaluate.py"| EV["out/evaluate.json<br/>+ plot windows"]
    REC -->|"fix_wav_header.py<br/>only if the container header is damaged"| FIX["out/*_playable.wav"]
    FIX -.-> EV

    TX -.- CFG[("out/probe.json<br/>protocol parameters")]
    RX -.- TRU[("out/channel_truth.json<br/>true taps")]
    REC -.- EST[("out/channel_estimate*.json<br/>estimation results")]
```

### 2.3 Module Inventory

| File | Role | Input | Output |
| --- | --- | --- | --- |
| `prime_and_m.py` | Solves for the feasible set of lengths | — | terminal |
| `probe_m.py` | Optimal m-sequence configuration search | — | terminal |
| `probe_zc.py` | ZC root-index search | — | terminal |
| `probe_random.py` | Optimal-seed search for random sequences | — | terminal |
| `probe_compare.py` | Compares seven candidates and picks the winner | best configurations of the three families | `out/probe_for_transform.json`, plot windows |
| `transform.py` | Modulation and framing | source file, `out/probe_for_transform.json` | `out/tx.npy`, `out/probe.json` |
| `channel.py` | **Physical layer**: multipath + noise | `out/tx.npy` | `out/rx.npy`, `out/channel_truth.json` |
| `restore.py` | Receiver | `out/rx.npy`, `out/probe.json` | recovered file, `out/channel_estimate*.json` |
| `fix_wav_header.py` | Container header reconstruction | damaged recovered file | playable WAV |
| `evaluate.py` | Evaluation and visualization | original file, recovered file | `out/evaluate.json`, plot windows |

### 2.4 File Contracts

The information visible to the receiver is strictly limited to two items: **the received signal** and **the protocol parameters**. The true channel parameters and the original file are invisible to the receiver.

| File | Writer | Reader | Content |
| --- | --- | --- | --- |
| `out/probe_for_transform.json` | `probe_compare.py` | `transform.py` (read only) | probe design decision: `kind`, `n`, `u`, PSLR |
| `out/probe.json` | `transform.py` | `restore.py`, `evaluate.py` | probe + frame: `n_bytes`, `n_data_symbols`, `source_name` |
| `out/channel_truth.json` | `channel.py` | `evaluate.py` | true taps (amplitude/phase), SNR, delay, seed |
| `out/channel_estimate.json` | `restore.py` | researcher, `evaluate.py` | timing, channel estimate, equalizer parameters |
| `out/evaluate.json` | `evaluate.py` | researcher | three-level metrics, list of windows |

> **No ordering constraint**: the probe design decision and the per-transmission protocol parameters live in two separate files, so re-running `probe_compare.py` never clobbers frame parameters. `transform.py` must still be re-run for a new probe choice to take effect.
> 

---

## 3. Signal Model

### 3.1 Notation

| Symbol | Meaning |
| --- | --- |
| $N_p$ | Training sequence length, taken as 127 |
| $L$ | Number of channel taps (delay spread, in symbols) |
| $M$ | Equalizer order, taken as 16 |
| $N_d$ | Number of data symbols |
| $s[m]$ | The $m$-th QPSK data symbol |
| $p[k]$ | The $k$-th training symbol |
| $h[l]$ | The $l$-th channel tap (complex) |
| $n[k]$ | Complex Gaussian noise |
| $r[k]$ | Received symbol |
| $c[m]$ | Cross-correlation between the training sequence and the received signal |
| $\hat\tau$ | Estimated frame start |
| $d$ | Inherent equalizer delay |
| $\mathbf{w}$ | Equalizer weight vector, length $M$ |
| $\mathbf{x}_n$ | Input vector at time $n$, $[r[n],\dots,r[n-M+1]]^{T}$ |

### 3.2 Transmitter

The frame is the concatenation of a training segment and a data segment:

$$
x[k]=
\begin{cases}
p[k], & 0 \le k < N_p \\
s[k-N_p], & N_p \le k < N_p + N_d
\end{cases}
$$

QPSK mapping turns every two bits into one complex symbol:

$$
s[m]=\frac{1}{\sqrt2}\Big[(2b_{2m}-1)+j\,(2b_{2m+1}-1)\Big],
\qquad b_i\in\{0,1\}
$$

The normalization factor $1/\sqrt2$ makes the symbol magnitude 1:

$$
\big|p[k]\big|=\big|s[m]\big|=1
$$

If the data symbols had amplitude $\sqrt2$ (unnormalized QPSK), the equalizer derived from the training segment would introduce a fixed $1/\sqrt2$ gain error when applied to the data segment, and the decisions would go wrong accordingly.

### 3.3 Channel

The multipath is a tapped delay line and the noise is additive complex Gaussian:

$$
y[k]=\sum_{l=0}^{L-1} h[l]\,x[k-l],
\qquad
r[k]=y[k]+n[k]
$$

What is actually fed to the receiver is the array after zero symbols have been prepended to the frame:

$$
r_{\text{arr}}=\big[\underbrace{0,\dots,0}_{\text{delay}=37},\; r[0],r[1],\dots\big]
$$

### 3.4 Receiver

$$
\hat\tau=\arg\max_{m}\left|\sum_{t=0}^{N_p-1}p^{\ast}[t]\,r[m+t]\right|
$$

$$
\hat h[l]=\frac{c[\hat\tau+l]}{N_p},\qquad l=0,1,\dots,L-1
$$

$$
\mathbf{w}=\arg\min_{\mathbf{w}}\ \mathbb{E}\Big[\big|p[n-d]-\mathbf{w}^{H}\mathbf{x}_n\big|^{2}\Big]
$$

$$
\hat s[n]=\mathrm{sgn}\!\big(\Re\,\hat y[n]\big)+j\,\mathrm{sgn}\!\big(\Im\,\hat y[n]\big),
\qquad
\hat y[n]=\sum_{k=0}^{M-1} w^{\ast}[k]\,r[n-k]
$$

The derivation of each step is given in §5.

### 3.5 Metric Definitions

**Peak sidelobe ratio** (aperiodic autocorrelation; measures the timing sharpness of the training sequence):

$$
R[m]=\sum_{k=0}^{N-1-m}p^{\ast}[k]\,p[k+m]
$$

$$
\mathrm{PSLR}=20\log_{10}\frac{\displaystyle\max_{m\neq 0}\big|R[m]\big|}{\big|R[0]\big|}\ \ \text{[dB]}
$$

**Peak-to-second-peak ratio** (measures the reliability of the current timing estimate):

$$
\mathrm{PeakRatio}=20\log_{10}\frac{\big|c[\hat\tau]\big|}{\displaystyle\max_{m\neq\hat\tau}\big|c[m]\big|}\ \ \text{[dB]}
$$

**Signal-to-interference-plus-noise ratio** (the criterion for choosing the equalizer delay; see §5.4):

$$
\mathrm{SINR}=10\log_{10}\frac{\big|g[d]\big|^{2}}{\displaystyle\sum_{j\neq d}\big|g[j]\big|^{2}+\sigma^{2}\|\mathbf{w}\|^{2}},
\qquad g=h\ast\mathbf{w}^{\ast}
$$

**Bit error ratio**:

$$
\mathrm{BER}=\frac{N_{\text{err}}}{N_{\text{total}}}
$$

where $N_{\text{err}}$ is the number of erroneously decided bits and $N_{\text{total}}$ is the total number of bits compared.

**Normalized mean square error and reconstruction signal-to-noise ratio** (waveform fidelity of the audio payload):

$$
\mathrm{NMSE}=\frac{\displaystyle\sum_{n}\big|y[n]-x[n]\big|^{2}}{\displaystyle\sum_{n}\big|x[n]\big|^{2}},
\qquad
\mathrm{SNR}_{\text{rec}}=-10\log_{10}\mathrm{NMSE}\ \ \text{[dB]}
$$

---

## 4. Protocol Specification

### 4.1 Frame Format

```mermaid
flowchart LR
    P["Training sequence p[0 … Np−1]<br/>Zadoff-Chu, u = 1<br/>Np = 127 symbols"]
    D["Data symbols s[0 … Nd−1]<br/>QPSK<br/>2 bit / symbol"]
    P --- D
```

There is no length field. Because $8\,\text{bit}=1\,\text{byte}$, the bit count is always a multiple of 8 (hence even) and QPSK pairs bits naturally; the receiver can infer the original length from

$$
N_{\text{bytes}}=\frac{N_{\text{symbols}}\times 2}{8}
$$

Payload information is carried by the protocol parameter file.

### 4.2 Modulation

**Quadrature Phase Shift Keying** with Gray mapping; the four constellation points lie at $(\pm 1\pm 1j)/\sqrt2$:

| $b_0$ (I) | $b_1$ (Q) | Symbol |
| --- | --- | --- |
| 0 | 0 | $(-1-1j)/\sqrt2$ |
| 0 | 1 | $(-1+1j)/\sqrt2$ |
| 1 | 0 | $(+1-1j)/\sqrt2$ |
| 1 | 1 | $(+1+1j)/\sqrt2$ |

The decision is simply a quadrant test:

$$
b_0=\mathbf{1}\big[\Re\,\hat y>0\big],\qquad
b_1=\mathbf{1}\big[\Im\,\hat y>0\big]
$$

Mapping and demapping must be exact inverses, so both are implemented in the same module (`transform.py`) and the receiver imports them directly.

> Storage cost: symbols are stored as `complex128` (16 bytes per symbol), and each byte maps to 4 symbols, so the `.npy` file is about $16\times 4=64$ times the source file.
> 

### 4.3 Selecting the Training Sequence

The basis for the length $N_p=127$ is **controlling the variables**: it simultaneously satisfies the length constraints of all three candidate families —

- m-sequences require $N=2^{m}-1$;
- Legendre sequences require $N$ to be an odd prime;
- Zadoff-Chu requires $N$ to be odd.

`prime_and_m.py` searches $[100,1000]$ and finds that 127 is the only number satisfying all three at once, so every candidate can be compared directly at the same length.

**Selection method**: for each family, search its **full design space** for the best configuration, then compare across families under the same metric $\mathrm{PSLR}$. The seven sequences are defined as follows ($k=0,1,\dots,N-1$):

| Sequence | Definition ($k=0,1,\dots,N-1$) | Length constraint |
|---|---|---|
| All ones | $p[k]=1$ | any $N$ |
| Single impulse | $p[k]=\delta[k]$ | any $N$ |
| Random $\pm1$ | $p[k]\in\{-1,+1\}$, equiprobable | any $N$ |
| m-sequence | $s[n]=s[n-m]\oplus s[n-1]$, $p[k]=1-2s[k]$ | $N=2^{m}-1$ |
| Linear chirp | $p[k]=\exp\left(j\pi k^{2}/N\right)$ | any $N$ |
| Legendre | $p[k]=\left(\frac{k}{N}\right)$ | $N$ an odd prime |
| Zadoff-Chu | $p[k]=\exp\left(-j\pi u\,k(k+1)/N\right)$ | $N$ odd, $\gcd(u,N)=1$ |

Comparison results:

| Sequence | Search space | Best PSLR | Remark |
| --- | --- | --- | --- |
| Single impulse | 1 | $-\infty$ | Perfect sidelobes, but the main peak is only 1, i.e. 0 dB processing gain; excluded |
| **Zadoff-Chu ($u=1$)** | 126 root indices | **−27.37 dB** | selected |
| Linear chirp | 1 | −27.37 dB | equivalent to ZC (see below) |
| m-sequence | 2286 (18 polynomials × 127 initial states) | −24.01 dB | distribution −17.99 to −24.01, $\sigma=0.85$ dB |
| Random $\pm1$ | 5000 seeds | −19.80 dB | distribution −7.59 to −19.80, $\sigma=1.51$ dB |
| Legendre | 1 | −16.50 dB | sidelobes too high |
| All ones | 1 | −0.07 dB | any shift still aligns; indistinguishable |

**Equivalence of ZC and chirp.** The two satisfy

$$
p_{zc}[k]=p^{\ast}_{chirp}[k]\cdot e^{-j\pi k/N}
$$

i.e. they differ by a conjugation and a linear phase. Consider how these two operations affect the autocorrelation magnitude:

$$
R_{p^{\ast}}[m]=\sum_k p[k]\,p^{\ast}[k+m]=\overline{R_{p}[m]}
\;\Longrightarrow\;
\big|R_{p^{\ast}}[m]\big|=\big|R_{p}[m]\big|
$$

$$
R_{p\,e^{j\omega k}}[m]
=\sum_k p^{\ast}[k]e^{-j\omega k}\,p[k+m]e^{j\omega(k+m)}
=e^{j\omega m}R_{p}[m]
\;\Longrightarrow\;
\big|R_{p\,e^{j\omega k}}[m]\big|=\big|R_{p}[m]\big|
$$

Neither operation changes the magnitude, so the aperiodic autocorrelations agree pointwise and the $\mathrm{PSLR}$ values must be equal. The two are interchangeable in this experiment.

**On the "best within a family" convention.** All three families take the best configuration within their design space, under a consistent standard. Note that this convention favors families with many free parameters — yet even searching 20000 seeds, random sequences do not break −20 dB, more than 7 dB away from ZC; that is a structural gap, not insufficient search.

### 4.4 Why the First Path Must Be the Strongest

When generating taps, $h_0=1$ is imposed and each later path is set to $0.3\sim0.8$ times the previous one. If a later path were allowed to be stronger than the first, the main peak of

$$
c[m]\approx\sum_l h[l]\,N_p\,\delta[m-l]
$$

could appear at $l\neq 0$, $\hat\tau$ would shift by several symbols, and the whole frame would be decoded incorrectly. This is a constraint imposed by the model, not a defect of the algorithm.

---

## 5. Receiver Algorithms

### 5.1 Timing

$$
c[m]=\sum_{t=0}^{N_p-1}p^{\ast}[t]\,r[m+t],
\qquad
\hat\tau=\arg\max_{m}\big|c[m]\big|
$$

The peak position of $c$ is the starting sample of the training sequence. Reliability is measured by the peak-to-second-peak ratio (see §3.5):

| Peak/Second | Meaning |
| --- | --- |
| $>20$ dB | Peak extremely sharp; timing is almost never wrong |
| $10\sim20$ dB | Peak clear; generally reliable |
| $<10$ dB | Peak not prominent; timing may land in the wrong place |

### 5.2 Channel Estimation

**Derivation**. The received signal is the training sequence passed through the channel, plus noise:

$$
r[k]=\sum_{l=0}^{L-1}h[l]\,p[k-l]+n[k]
$$

Substituting into the definition of the cross-correlation:

$$
\begin{aligned}
c[m]
&=\sum_{t=0}^{N_p-1}p^{\ast}[t]\left(\sum_{l=0}^{L-1}h[l]\,p[m+t-l]+n[m+t]\right)\\
&=\sum_{l=0}^{L-1}h[l]\underbrace{\sum_{t=0}^{N_p-1}p^{\ast}[t]\,p[m+t-l]}_{R_p(m-l)}
+\underbrace{\sum_{t}p^{\ast}[t]\,n[m+t]}_{\text{noise term}}
\end{aligned}
$$

that is,

$$
c[m]=\sum_{l=0}^{L-1}h[l]\,R_p(m-l)+w[m]
$$

where $R_p(d)$ is the autocorrelation of the training sequence. An ideal training sequence satisfies

$$
R_p(d)=N_p\,\delta[d]
$$

Substituting gives

$$
c[m]\approx N_p\,h[m]+w[m]
$$

At high SNR the noise term can be dropped; including the frame start $\hat\tau$:

$$
c[m]\approx N_p\,h[m-\hat\tau]
\;\Longrightarrow\;
\hat h[l]=\frac{c[\hat\tau+l]}{N_p},\quad l=0,1,\dots,L-1
$$

**A single cross-correlation yields both timing and channel**; this is the core advantage of the training-sequence mechanism.

### 5.3 Equalizer

#### 5.3.1 Wiener Solution (Default)

Let $\mathbf{x}_n=[r[n],r[n-1],\dots,r[n-M+1]]^{T}$; the equalizer output and the error are

$$
y[n]=\mathbf{w}^{H}\mathbf{x}_n=\sum_{k=0}^{M-1}w^{\ast}[k]\,r[n-k],
\qquad
e[n]=p[n-d]-y[n]
$$

The objective is to minimize the mean square error:

$$
\mathbf{w}_{\text{opt}}=\arg\min_{\mathbf{w}}\ \mathbb{E}\Big[\big|p[n-d]-\mathbf{w}^{H}\mathbf{x}_n\big|^{2}\Big]
$$

Differentiating with respect to $\mathbf{w}^{\ast}$ and setting the result to zero yields the Wiener–Hopf normal equations

$$
\mathbf{R}\,\mathbf{w}=\mathbf{p},
\qquad
\mathbf{R}=\mathbb{E}\big[\mathbf{x}_n\mathbf{x}_n^{H}\big],\quad
\mathbf{p}=\mathbb{E}\big[\mathbf{x}_n\,d^{\ast}[n]\big]
$$

**Implementation**. Let $\mathbf{u}=\mathbf{w}^{\ast}$; then $y[n]=\mathbf{x}_n^{T}\mathbf{u}$, and the problem is equivalent to linear least squares

$$
\min_{\mathbf{u}}\ \big\|\mathbf{X}\mathbf{u}-\mathbf{d}\big\|^{2},
\qquad
\hat{\mathbf{u}}=\big(\mathbf{X}^{T}\mathbf{X}\big)^{-1}\mathbf{X}^{T}\mathbf{d},
\qquad
\hat{\mathbf{w}}=\hat{\mathbf{u}}^{\ast}
$$

where the $n$-th row of $\mathbf{X}$ is $\mathbf{x}_n^{T}$ and the $n$-th entry of $\mathbf{d}$ is $p[n-d]$.

In practice `numpy.linalg.lstsq` is called directly instead of constructing $\mathbf{R}$ explicitly: whether an entry of $\mathbf{R}$ corresponds to $\mathbb{E}[x_ix_j^{\ast}]$ or to $\mathbb{E}[x_i^{\ast}x_j]$ is extremely easy to get backwards, and delegating to a least-squares solver avoids this class of error.

**Tikhonov regularization** (`reg`, default $10^{-3}$). When the channel has deep nulls, the training sequence is too short, or the noise is strong, $\mathbf{X}^{T}\mathbf{X}$ approaches singularity and the weights blow up. Construct the augmented problem:

$$
\Big\|\mathbf{A}\mathbf{u}-\mathbf{b}\Big\|^{2}
=\left\|
\begin{bmatrix}\mathbf{X}\\ \sqrt{\lambda}\,\mathbf{I}\end{bmatrix}\mathbf{u}
-\begin{bmatrix}\mathbf{d}\\ \mathbf{0}\end{bmatrix}
\right\|^{2}
=\big\|\mathbf{X}\mathbf{u}-\mathbf{d}\big\|^{2}+\lambda\|\mathbf{u}\|^{2}
$$

whose solution is

$$
\hat{\mathbf{u}}=\arg\min_{\mathbf{u}}\ \big\|\mathbf{X}\mathbf{u}-\mathbf{d}\big\|^{2}+\lambda\|\mathbf{u}\|^{2}
$$

#### 5.3.2 LMS (Optional)

- Input vector: $\mathbf{x}_n=[r[n],r[n-1],\dots,r[n-M+1]]^{T}$
- Filter output: $y[n]=\mathbf{w}^{H}\mathbf{x}_n$
- Instantaneous error: $e[n]=p[n-d]-y[n]$
- Weight update: $\mathbf{w}\leftarrow\mathbf{w}+\mu\,e^{\ast}[n]\,\mathbf{x}_n$

$\mu$ is the step size. The filter iterates symbol by symbol with the training sequence as the desired response. The default solver is Wiener; LMS is retained for comparison.

### 5.4 Delay Selection

A multipath channel may be non-minimum-phase, and a causal filter cannot invert it with zero delay, so $y[n]\approx p[n-d]$ must be allowed; but too large a $d$ introduces more noise. `search_delay()` traverses all candidate delays and selects by signal-to-interference-plus-noise ratio.

**Composite response and SINR.** Convolving the estimated channel with the equalizer gives the equivalent response from data symbols to the equalizer output:

$$
g=h\ast\mathbf{w}^{\ast},
\qquad
g[j]=\sum_{l}h[l]\,w^{\ast}[j-l]
$$

Ideally $g$ is an impulse; in practice residual intersymbol interference remains. Let $d$ be the target tap; then

$$
\mathrm{SINR}=10\log_{10}\frac{\big|g[d]\big|^{2}}{\displaystyle\sum_{j\neq d}\big|g[j]\big|^{2}+\sigma^{2}\|\mathbf{w}\|^{2}}
$$

The first term of the denominator is residual ISI and the second is the equalizer's amplification of noise. What is returned is the **actual peak position** of $g$, not the candidate delay itself — multipath shifts the best sampling point after equalization:

$$
d_{\text{ret}}=\arg\max_{j}\big|g[j]\big|
$$

**Why not use the training MSE as the criterion.** With $N_p=127$ and $M=16$, the training error is dominated by "fitting this one realization of the training sequence". Measured results with 8 paths at 35 dB:

| delay | Training MSE | BER |
| --- | --- | --- |
| 11 | 0.0353 | $\mathbf{0}$ |
| 12 | 0.0307 | $2.6\times10^{-7}$ |
| 13 | $\mathbf{0.0302}$ (lowest) | $4.2\times10^{-3}$ |

The training MSE differs by only about 15%, yet the BER differs by four orders of magnitude. Here

$$
\arg\min_{d}\ \mathrm{MSE}_{\text{train}}(d)=13,
\qquad
\arg\min_{d}\ \mathrm{BER}(d)=11
$$

If the training MSE were the criterion, the result would be non-monotonic — "the higher the SNR, the more errors". $\mathrm{SINR}$ penalizes residual ISI and noise amplification together, and moves in the same direction as the BER.

### 5.5 Decision and Recovery

$$
\hat s[n]=\mathrm{sgn}\!\big(\Re\,\hat y[n]\big)+j\,\mathrm{sgn}\!\big(\Im\,\hat y[n]\big)
$$

Bits are recovered by the inverse mapping of §4.2:

$$
\hat b_{2m}=\mathbf{1}\big[\Re\,\hat s[m]>0\big],
\qquad
\hat b_{2m+1}=\mathbf{1}\big[\Im\,\hat s[m]>0\big]
$$

`np.packbits` converts to bytes; the result is truncated to the original length $N_{\text{bytes}}$ according to the protocol parameters and written out.

---

## 6. Channel and Noise Models

### 6.1 Tapped Delay Line

$$
h_0=1,\quad
h_i=\Big(\prod_{k=1}^{i}u_k\Big)e^{j\varphi_i},
\quad
u_k\sim\mathcal{U}(0.3,\,0.8),\quad
\varphi_i\sim\mathcal{U}(0,\,2\pi)
$$

| Setting | Rationale |
| --- | --- |
| $h_0=1$ | Provides a reference level; prevents the entire signal from being scaled by a random factor |
| Per-path decay | Later arrivals are reflections with less energy; also guarantees that the first path is the strongest (see §4.4) |
| Uniformly random phase | Avoids the two degenerate cases in which multipath adds in phase or cancels out |

The default is $L=3$. `--paths 8` produces a channel with pronounced ISI, useful for demonstrating why equalization is needed.

### 6.2 Noise Calibration

$$
P_{\text{sig}}=\mathbb{E}\big[|y|^{2}\big],
\quad
\mathrm{SNR}_{\text{dB}}=10\log_{10}\frac{P_{\text{sig}}}{\mathbb{E}\big[|n|^{2}\big]},
\quad
\sigma=\sqrt{P_{\text{sig}}\cdot10^{-\mathrm{SNR}_{\text{dB}}/10}}
$$

The complex noise is constructed as

$$
n=\frac{\sigma}{\sqrt2}\big(n_{\text{re}}+j\,n_{\text{im}}\big),
\quad
n_{\text{re}},n_{\text{im}}\sim\mathcal{N}(0,1)
$$

so that

$$
\mathbb{E}\big[|n|^{2}\big]
=\frac{\sigma^{2}}{2}\Big(\mathbb{E}\big[n_{\text{re}}^{2}\big]+\mathbb{E}\big[n_{\text{im}}^{2}\big]\Big)
=\frac{\sigma^{2}}{2}\cdot 2=\sigma^{2}
$$

which is self-consistent with the definition of $\mathrm{SNR}_{\text{dB}}$.

**Omitting the $\sqrt2$ factor makes the measured SNR 3 dB too high**. `add_awgn()` therefore recomputes the measured SNR:

$$
\mathrm{SNR}_{\text{meas}}=10\log_{10}\frac{P_{\text{sig}}}{\hat\sigma^{2}},
\qquad
\big|\mathrm{SNR}_{\text{meas}}-\mathrm{SNR}_{\text{dB}}\big|<0.1\ \text{dB}
$$

Any deviation triggers a warning — this self-check is the precondition for the credibility of every BER conclusion that follows.

### 6.3 Decision Margin: Why the Two Kinds of Multipath Behave So Differently

Let the $n$-th received symbol be

$$
r_n=\underbrace{h_0 s_n}_{\text{signal}}+\underbrace{\sum_{l\ge1}h_l s_{n-l}}_{I_n\text{ (ISI)}}+\underbrace{n_n}_{\text{noise}},
\qquad h_0=1
$$

Consider the real part. QPSK symbols satisfy $\Re\{s_n\}=\pm 1/\sqrt2$, so an error occurs when the sum of interference and noise pushes that component across zero:

$$
\Big|I_n+\Re\{n_n\}\Big|>\frac{1}{\sqrt2}
$$

and the interference must also be directed opposite to the signal.

Define the **decision margin**

$$
\mu=\frac{1}{\sqrt2}-\max_{\text{realizable}}\big|I_n\big|
$$

$I_n$ is not a continuous random variable but a **discrete lattice** formed from finite combinations of $s_{n-l}\in\{\pm1\pm1j\}/\sqrt2$. Hence:

| Case | $\mu$ | Dominant factor | BER vs. SNR |
| --- | --- | --- | --- |
| 3 paths ($L=3$) | $\mu>0$ (measured about $0.26$) | noise | exactly **0** with no noise; rises gradually only as SNR falls |
| 8 paths ($L=8$) | $\mu<0$ | interference | **floors** at about $10^{-1}$ no matter how high the SNR |

For the measured channel $h=\{1,\;0.62e^{j99^\circ},\;0.17e^{j9^\circ}\}$, enumerating the 16 symbol combinations gives the worst case

$$
I_n^{\max}\approx -0.445
\;\Longrightarrow\;
\mu\approx 0.707-0.445=0.262
$$

i.e. with no noise it never errs; only when the noise amplitude approaches $0.262$ does it begin to cross the boundary. This explains the observation in §7.3 that "with 3 paths at 40 dB there are zero errors even without equalization".

### 6.4 Leading Zero Symbols

$\text{delay}=37$ zero symbols are inserted before the frame. Without them,

$$
\hat\tau=\arg\max_m|c[m]|
$$

would equal 0 identically, obtained with no search at all, making the timing stage meaningless.

## 7. Extension Guide

This section works through the four categories of §1.3 item by item. Each entry states which function to change, which interface must be preserved, and what happens if the change is missed.

### 7.1 Replacing the Training Sequence (Protocol)

**Two places to change.**

- `transform.py::seq_zc(n, u)` — generation at the transmitter;
- the same call in `restore.py::main()` (and the visualization branch of `evaluate.py`) — reconstruction at the receiver.

**Interface to preserve**: return a `complex128` array of length `n` with unit magnitude; the length is written to the `n` field of `out/probe_for_transform.json` and the root index to `u` (or generalized to `kind` plus a parameter dictionary).

**Consequence of a missed change**: the two ends generate different sequences, the cross-correlation has no peak, `τ̂` lands on the noise floor, and the BER ≈ 0.5. Such errors raise no exception and are extremely hard to locate, so **the sequence generation function must have exactly one implementation**, imported by both transmitter and receiver.

**Suggestion**: add a `probes.py` implementing `make(kind, n, **kw) -> ndarray` that unifies ZC / m-sequence / chirp / Legendre / random behind a single entry point; the `kind` field written by `probe_compare.export_config` is exactly what dispatches there.

### 7.2 Replacing the Modulation Scheme (Protocol)

**Two places to change.**

- `transform.py::bits_to_qpsk / qpsk_to_bits` — mapping and demapping must be exact inverses and must stay in the same file;
- `restore.py` and `evaluate.py` use them by import, so no call sites change.

**Interface to preserve**: `bits_to_qpsk` accepts a `uint8` array of 0/1 and returns `complex128` symbols; the average symbol power must match that of the training sequence (which is always unit magnitude). When switching to 16QAM, normalize the constellation to unit average power; otherwise the data segment and the training segment have different energies and the equalizer weights acquire a fixed gain error.

**Typical extensions**: 16QAM, 8PSK, π/4-QPSK, or differential encoding to sidestep phase ambiguity.

### 7.3 Replacing the Channel Model (Physical)

**Three places to change, all within `channel.py`.**

1. `make_channel(n_paths, rng)` — return the new tap vector;
2. the line `np.convolve(tx, h)` in `main()` — if the channel cannot be expressed as a linear convolution (time-varying, frequency offset, nonlinear), replace it with the corresponding operator;
3. the `truth` dictionary at the end of `main()` — keep the `Amplitude` / `Phase` fields being written, otherwise the "true vs. estimated" comparison in `evaluate.py` is unavailable.

**Interface to preserve**: `out/rx.npy` is written as a one-dimensional `complex128` array of length ≥ `delay + Np + N_data`, with `delay` zero symbols preserved before the frame.

**Typical extensions**: measured room impulse responses, bridged-tap telephone-line models, Rayleigh fading with Doppler, sparse multipath of underwater acoustic channels.

### 7.4 Replacing the Noise Model (Physical)

**One place to change**: `channel.py::add_awgn(y, snr_db, rng)`.

**Interface to preserve**: return the 4-tuple `(y+noise, noise, sigma, measured_db)`. The fourth item, `measured_db`, drives the self-check: a warning is raised if the measured SNR deviates from the target by more than 0.1 dB. This self-check is the precondition for the credibility of every BER conclusion that follows; **do not delete it** when replacing the noise model.

**Typical extensions**: band-limited noise (filter first, then add), impulsive noise, periodic narrowband interference, ambient noise taken from real recordings.

### 7.5 Replacing the Synchronization or Channel Estimation Algorithm (Receiver Algorithm)

**One place to change, all within `restore.py`.**

| Stage | Current implementation | How to replace |
| --- | --- | --- |
| Timing | `find_frame_start()`, peak of the cross-correlation | matched filtering plus threshold detection, or cyclic-prefix-based timing |
| Channel estimation | `estimate_channel()`, correlation method | LS (solving the Toeplitz equations), MMSE, or frequency-domain LS |

**Interface to preserve**: `find_frame_start(rx, probe)` returns `(tau, c)`, where `c` is used for plotting; `estimate_channel(c, tau, n_taps, np_len)` returns a complex tap vector of length `n_taps`. The downstream equalizer depends only on these two.

**Note**: `search_delay()` evaluates the SINR from a composite response computed with `ĥ`, so the accuracy of the channel estimate directly affects delay selection. If a more accurate estimator is substituted, delay selection will usually improve as well.

### 7.6 Replacing the Equalizer (Receiver Algorithm)

**Two places to change, all within `restore.py`.**

1. add `solve_xxx(rx_probe, probe, m_taps, ...) -> (w, mse)`;
2. add a branch to the `--solver` dispatch in `main()`.

**Interface to preserve**: return a complex weight vector `w` of the same length as `m_taps`, satisfying `y[n] = Σ_k conj(w[k])·rx[n−k]`. The downstream `equalize()` and the decision need no change.

**Optional replacements**: MMSE (requires the noise variance), RLS (faster convergence), decision-feedback equalization (DFE, robust against deep fading), maximum-likelihood sequence detection (MLSE, high complexity but optimal).

> Note: different equalizers have different inherent delays. When `--eq-delay` is `None`, `search_delay()` searches automatically; if the new algorithm has a fixed delay, passing it explicitly saves the search.
> 

### 7.7 Extending the Evaluation Metrics (Evaluation)

**One place to change**: `evaluate.py::compare()` and `build_manifest()`.

Adding a metric only requires adding a field to the dictionary returned by `compare()` and classifying it into the appropriate level in `build_manifest()`. `main()` needs no change — the terminal only prints the manifest path and the list of windows.

**Typical extensions**: error vector magnitude (EVM), constellation convergence, throughput at different SNRs, algorithm runtime.

### 7.8 Modularization Suggestions

The current implementation has achieved "stable interfaces", but several coupling points are still worth pulling apart:

| Current state | Problem | Suggestion |
| --- | --- | --- |
| The training sequence type is invoked separately in `transform.py` and `restore.py` | changing the sequence means two edits, easy to miss one | extract `probes.py` with a single entry point |
| The channel has only the single function `make_channel()` | multiple channel models must be implemented side by side | extract `channels.py`, organized as classes or factory functions |
| The noise has only `add_awgn()` | as above | extract `noise.py` |
| The equalizer is dispatched by the `--solver` string | adding one means editing an `if/elif` chain | switch to a dictionary registry `{"wiener": solve_wiener, ...}` |

Once these splits are done, "replacing a stage" drops from "editing code" to "switching a configuration item", and the platform's experimental efficiency gains substantially.

---

## 8. Module and Function Reference

### 8.1 `prime_and_m.py`

Searches a given interval for integers that are simultaneously prime and of the form `2^m − 1`, in order to determine the training sequence length.

| Function | Signature | Description |
| --- | --- | --- |
| `is_prime` | `is_prime(n) -> bool` | Trial division; skips even numbers, upper bound `isqrt(n)` |
| `is_mersenne_number` | `is_mersenne_number(n) -> bool` | `n > 0 and (n & (n+1)) == 0` |

The script intersects the two sets over `100 ~ 1000` and outputs `[127]`.

### 8.2 `probe_m.py`

Optimal-configuration search for m-sequences. For `N = 127` the space is 18 primitive polynomials × 127 nonzero initial states = **2286 sequences**.

| Function | Signature | Description |
| --- | --- | --- |
| `lfsr_period` | `lfsr_period(taps, m) -> int` | Runs the LFSR starting from `1,0,…,0` and returns the number of steps to return to the initial state; a maximum-length configuration returns `2^m−1` |
| `run_lfsr` | `run_lfsr(taps, state, steps) -> ndarray` | Produces `steps` 0/1 outputs; `taps` are the stage numbers entering the XOR |
| `aperiodic_pslr` | `aperiodic_pslr(p) -> float` | Aperiodic peak sidelobe ratio (dB) |
| `find_polynomials` | `find_polynomials(m) -> list` | Enumerates all maximum-length feedback configurations |
| `main` | `main() -> int` | Double loop over "polynomial × initial state", sorted by PSLR and printed |

**Results**: best `taps = (7,1,2,3)` with an all-ones initial state, PSLR = −24.01 dB; worst −17.99 dB, mean −20.75 ± 0.85 dB. `--m` generalizes to other orders (`m = 8 → N = 255`).

### 8.3 `probe_zc.py`

| Function | Signature | Description |
| --- | --- | --- |
| `zc` | `zc(n, u) -> ndarray` | `p[k] = exp(−jπu·k(k+1)/n)`, unit magnitude |
| `aperiodic_pslr` | `aperiodic_pslr(p) -> float` | Aperiodic peak sidelobe ratio |
| `periodic_pslr` | `periodic_pslr(p) -> float` | Periodic peak sidelobe ratio; should be near 0 for every `u`, serving as a control |
| `main` | `main() -> int` | Iterates over root indices in 1..N−1 that are coprime to N |

**Results**: `u = 1` (tied with `u = 126`) is best, PSLR = −27.37 dB; the worst, `u = 125`, is −9.94 dB, mean −13.99 ± 3.93 dB.

> The aperiodic sidelobes depend strongly on the root index, whereas the periodic sidelobes vanish for every `u`. Frame timing uses aperiodic cross-correlation, so **`u` must be specified**.
> 

### 8.4 `probe_random.py`

| Function | Signature | Description |
| --- | --- | --- |
| `aperiodic_pslr` | `aperiodic_pslr(p) -> float` | as above |
| `make_random` | `make_random(n, seed) -> ndarray` | `default_rng(seed).choice([-1, +1], n)` |
| `main` | `main() -> int` | Iterates over `base_seed .. base_seed + trials − 1` |

**Results**: among 5000 seeds the best is `seed = 1739`, PSLR = −19.80 dB; worst −7.59 dB, mean −14.11 ± 1.51 dB. Extending to 20000 seeds found no better value; this family has a floor of about −20 dB at `N = 127`.

### 8.5 `probe_compare.py`

Compares the best configuration of each of the three families against the remaining candidates under a single metric, and exports the winner.

| Name | Description |
| --- | --- |
| `N = 127` | Common length (control) |
| `FLOOR = −60.0` | Plot floor, to keep `−inf` from blowing up the axes |
| `MSEQ_TAPS` / `MSEQ_STATE` / `MSEQ_SPACE` | Best m-sequence configuration and search space 2286 |
| `ZC_U` / `ZC_SPACE` | Best ZC root index and search space 126 |
| `RANDOM_SEED` / `RANDOM_SPACE` | Best random seed and search space 5000 |

| Function | Signature | Description |
| --- | --- | --- |
| `aperiodic_autocorr` | `aperiodic_autocorr(p) -> ndarray` | `R[m] = Σ_k conj(p[k])·p[k+m]`, using `np.vdot` to guarantee conjugation |
| `to_db` | `to_db(R) -> ndarray` | Values in dB relative to the main peak, clipped to `FLOOR` |
| `seq_ones` / `seq_impulse` / `seq_chirp` / `seq_legendre` | `(n) -> ndarray` | The four candidates with no free parameters |
| `seq_random` | `seq_random(n, seed) -> ndarray` | Random ±1 |
| `seq_mseq` | `seq_mseq(n, taps, state) -> ndarray` | Generates an m-sequence from the feedback taps and initial state, mapped to ±1 |
| `seq_zc` | `seq_zc(n, u) -> ndarray` | Zadoff-Chu |
| `choose_best` | `choose_best(rows) -> (dict, int)` | Selects by PSLR; excludes the single impulse (no processing gain); breaks ties in favor of `zc` |
| `export_config` | `export_config(winner) -> Path` | Writes the protocol configuration that `transform.py` reads |
| `main` | `main() -> int` | Compute, sort, print, export, plot |

### 8.6 `transform.py`

| Function | Signature | Description |
| --- | --- | --- |
| `seq_zc` | `seq_zc(n, u=ZC_U) -> ndarray` | Training sequence |
| `bytes_to_bits` | `bytes_to_bits(raw) -> ndarray` | `np.unpackbits`, 8 bits per byte, most significant bit first |
| `bits_to_qpsk` | `bits_to_qpsk(bits) -> ndarray` | One symbol per 2 bits, `b0 → real part`, `b1 → imaginary part`, multiplied by `QPSK_SCALE = 1/√2` |
| `qpsk_to_bits` | `qpsk_to_bits(sym) -> ndarray` | Denormalizes, then decides by quadrant; exact inverse of `bits_to_qpsk` |
| `bits_to_bytes` | `bits_to_bytes(bits) -> bytes` | `np.packbits` |
| `main` | `main() -> int` | Read config → generate training sequence → frame → save `tx.npy` → write config back |

`main` flow: read `out/probe_for_transform.json` (falling back to the default `ZC/127/1` when the file is absent or a field is missing) → read the source file's bytes → convert to bits → QPSK mapping → prepend the training sequence → `np.save` → merge `source_name / n_bytes / n_data_symbols / n_total_symbols` into `out/probe.json`.

### 8.7 `channel.py`

| Function | Signature | Description |
| --- | --- | --- |
| `make_channel` | `make_channel(n_paths, rng) -> ndarray` | Tapped delay line; the first path is 1, each subsequent one is multiplied by `U(0.3, 0.8)` with a random phase |
| `add_awgn` | `add_awgn(y, snr_db, rng) -> (y+noise, noise, sigma, measured_db)` | Generates complex noise per §6.2 and returns the measured SNR for self-check |
| `main` | `main() -> int` | Convolve → add noise → prepend zero symbols → save `rx.npy` and `channel_truth.json` |

### 8.8 `restore.py`

The receiver uses only `out/rx.npy` and `out/probe.json`.

| Function | Signature | Description |
| --- | --- | --- |
| `find_frame_start` | `find_frame_start(rx, probe) -> (tau, c)` | Cross-correlates and takes the peak position, also returning the correlation sequence for plotting |
| `estimate_channel` | `estimate_channel(c, tau, n_taps, np_len) -> ndarray` | `ĥ[l] = c[τ+l] / Np` |
| `solve_wiener` | `solve_wiener(rx_probe, probe, m_taps, reg, delay) -> (w, mse)` | Builds `X` and `d`, solves with `lstsq` after Tikhonov augmentation, returns `conj(u)` and the training MSE |
| `search_delay` | `search_delay(rx_probe, probe, h_hat, m_taps, reg, noise_var) -> (delay, w, sinr, table)` | Traverses delays to maximize the SINR of the composite response, returning the actual peak position |
| `lms_train` | `lms_train(rx_probe, probe, m_taps, mu, epochs, delay) -> (w, mse_hist)` | Symbol-by-symbol LMS, returning the MSE per epoch |
| `equalize` | `equalize(rx, w) -> ndarray` | `np.convolve(rx, conj(w))` |
| `main` | `main() -> int` | Timing → estimation → equalization → decision → write file → write estimate file |

With `--no`, steps 2 and 3 (channel estimation and equalization) are skipped and the data segment is decided directly; the output file name gets a `_no` suffix and the estimate file is written as `channel_estimate_no.json` (timing information only).

The estimate file corresponds one-to-one with the console output:

```json
{
  "Received signal": "11528344 symbols",
  "Protocol": "ZC probe 127 symbols, QPSK, data 11528176 symbols",
  "Timing": { "Frame start tau": 37, "Peak": 123.9, "Second peak": 78.3, "Peak/second": "4.0 dB" },
  "Channel estimation (c[tau:tau+L] / Np)": { "Amplitude": "0.98  0.62  0.17 ...", "Phase": "-1°  +99°  +9° ..." },
  "Equalizer": { "Method": "Wiener (auto delay)", "Order": 16, "Selected delay": 11, "SINR": "11.2 dB", "Noise variance": "1.65e-02" },
  "Output": { "Wrote": "out/recovered.wav  (2882044 bytes)" }
}
```

With `--no`, only the four sections `Received signal`, `Protocol`, `Timing`, and `Output` are kept.

### 8.9 `fix_wav_header.py`

The 44-byte WAV header is also payload, and bit errors destroy it (at the measured 11% BER, on average 21 of the 44 bytes were wrong), leaving the file unopenable by players.

| Function | Signature | Description |
| --- | --- | --- |
| `make_header` | `make_header(data_bytes, rate, channels, bits) -> bytes` | Builds a standard 44-byte PCM header (RIFF / fmt / data) |
| `main` | `main() -> int` | Discards the first `--data-offset` bytes of the input, rebuilds the header from the parameters, and concatenates |

Justification for its legitimacy: the container format is a **public convention** (16-bit PCM / 48 kHz / stereo) that the receiver can rebuild on its own; this is the same kind of prior as "knowing the modulation is QPSK". **Not a single byte of the audio samples is modified**, so the repaired file still carries the full effect of multipath and noise — it only makes the file parseable by a player, and provides no error correction.

### 8.10 `evaluate.py`

Metrics and plotting are combined. No images are saved; results are shown in windows. Metrics are written to `out/evaluate.json`, and the terminal reports only the save path and the list of windows.

| Function | Signature | Description |
| --- | --- | --- |
| `bit_errors` | `bit_errors(ref, rec) -> (int, int)` | Bit-by-bit comparison; returns the number of erroneous bits and the number of bits compared |
| `byte_differences` | `byte_differences(ref, rec) -> int` | Number of differing bytes |
| `first_difference` | `first_difference(ref, rec) -> int \| None` | Index of the first differing byte |
| `read_wav` | `read_wav(path) -> (ndarray \| None, int \| None)` | 16-bit PCM → mono float; returns `(None, None)` for non-WAV input |
| `audio_metrics` | `audio_metrics(x, y) -> dict` | Correlation coefficient, normalized MSE, reconstruction SNR, max/RMS error |
| `_field` | `_field(t, *names)` | Case-insensitive field lookup |
| `h_from_truth` | `h_from_truth(t) -> ndarray` | Rebuilds complex taps from `Amplitude`/`Phase` (also accepting `Magnitude`/`Phase`, `h_real`/`h_imag`) |
| `compare` | `compare(ref_path, rec_path) -> dict` | Aggregates the byte and bit levels, adding the audio level when possible |
| `stft_db` | `stft_db(x, n_fft=256, hop=128) -> ndarray` | Short-time Fourier transform, returning the dB magnitude spectrum |
| `build_manifest` | `build_manifest(m, ref_path, rec_path, windows) -> dict` | Organizes the results into an archivable evaluation manifest |
| `main` | `main() -> int` | Compute → windows → write manifest |

**Three-level metrics**

| Level | Fields | Interpretation |
| --- | --- | --- |
| Byte level | `Different bytes`, `First difference` | If the first difference falls within bytes 0–43, the container header is destroyed and the file cannot be opened; if it is hundreds of bytes in, the header is intact and only the audio segment is noisy |
| Bit level | `Erroneous bits`, `BER` | Final link performance |
| Audio level | `Correlation coefficient`, `Normalized MSE`, `Reconstruction SNR`, `Max absolute error`, `RMS error` | `Correlation coefficient` measures waveform shape similarity; `Max absolute error` near 1.0 indicates pops |

**Evaluation manifest**

```json
{
  "Original":  { "File": "test_audio.wav", "Bytes": 2882044, "MD5": "4a587ead..." },
  "Recovered": { "File": "recovered.wav", "Bytes": 2882044, "MD5": "4a587ead..." },
  "MD5 match": true,
  "Same length": true,
  "Byte level": { "Different bytes": 0, "Total bytes": 2882044, "First difference": "None (identical)" },
  "Bit level":  { "Erroneous bits": 0, "Total bits": 23056352, "BER": 0.0 },
  "Audio level": { "Sample rate": 48000, "Samples": 720500,
                   "Correlation coefficient": 1.0, "Normalized MSE": 0.0,
                   "Reconstruction SNR": "inf (identical)",
                   "Max absolute error": 0.0, "RMS error": 0.0 },
  "Conclusion": "BER = 0, byte-for-byte identical",
  "Windows": [ { "Window": "Waveform fit", "Content": "..." } ]
}
```

**Three plots**

| Window | Content |
| --- | --- |
| Waveform fit | Local waveform, sample scatter (`y = x` reference line), error waveform, per-frame RMS |
| Spectrum comparison | Three spectrograms: original / recovered / difference |
| Signal level (requires `--rx`) | Cross-correlation peak, true vs. estimated channel, constellations before and after equalization |

---

## 9. Command-Line Reference

| Program | Argument | Default | Description |
| --- | --- | --- | --- |
| `probe_m.py` | `--m` | 7 | LFSR order, determines `N = 2^m − 1` |
|  | `--top` | 10 | How many top entries to print |
| `probe_zc.py` | `--n` | 127 | Sequence length |
|  | `--top` | 10 | As above |
| `probe_random.py` | `--n` | 127 | Sequence length |
|  | `--trials` | 1000 | Number of seeds to search |
|  | `--base-seed` | 0 | Starting seed |
|  | `--top` | 10 | As above |
| `probe_compare.py` | — | — | No arguments; configuration is given as constants |
| `transform.py` | `--file` | required | Source file path |
|  | `--np` | 127 | Training sequence length (the config file takes precedence when present) |
|  | `--out` | `out/tx.npy` | Output path |
| `channel.py` | `--tx` / `--out` | `out/tx.npy` / `out/rx.npy` | Input / output |
|  | `--truth` | `out/channel_truth.json` | True-parameter output |
|  | `--snr` | 15.0 | SNR in dB |
|  | `--paths` | 3 | Number of paths |
|  | `--delay` | 37 | Number of zero symbols inserted before the frame |
|  | `--seed` | 0 | Random seed (determines both taps and noise) |
|  | `--no-truth` | off | Do not write the true-parameter file |
| `restore.py` | `--rx` / `--meta` | `out/rx.npy` / `out/probe.json` | Input |
|  | `--out` | `out/recovered<ext>` | Output path |
|  | `--l` | 8 | Number of channel estimation taps (should be ≥ the true number of paths) |
|  | `--m` | 16 | Equalizer order |
|  | `--solver` | `wiener` | `wiener` or `lms` |
|  | `--reg` | 1e-3 | Tikhonov regularization coefficient |
|  | `--eq-delay` | automatic | Inherent equalizer delay |
|  | `--mu` / `--epochs` | 0.02 / 10 | LMS step size and number of training epochs |
|  | `--no` | off | Skip channel estimation and equalization |
| `fix_wav_header.py` | `--in` / `--out` | required / `<in>_playable.wav` | Input / output |
|  | `--rate` / `--channels` / `--bits` | 48000 / 2 / 16 | Header parameters |
|  | `--data-offset` | 44 | Offset at which the audio data begins |
| `evaluate.py` | `--original` / `--recovered` | required | Files to compare |
|  | `--rx` / `--meta` / `--truth` | — / `out/probe.json` / `out/channel_truth.json` | Needed for signal-level plots |
|  | `--json` | `out/evaluate.json` | Evaluation manifest path |

---

## 10. Data Artifacts

| Path | Type | Description |
| --- | --- | --- |
| `out/tx.npy` | `complex128` one-dimensional array | Transmitted symbols, length `Np + N_data` |
| `out/rx.npy` | `complex128` one-dimensional array | Received symbols, length `delay + Np + N_data + L − 1` |
| `out/probe_for_transform.json` | JSON | Probe design decision (written by `probe_compare.py`, read by `transform.py`) |
| `out/probe.json` | JSON | Protocol parameters (training sequence + frame length) |
| `out/channel_truth.json` | JSON | True channel parameters (evaluation only) |
| `out/channel_estimate.json` | JSON | Receiver estimation results |
| `out/channel_estimate_no.json` | JSON | Estimation results with `--no` (timing only) |
| `out/evaluate.json` | JSON | Evaluation manifest |
| `out/recovered.wav` / `out/recovered_no.wav` | WAV | Recovered files |

`.npy` is NumPy's binary array format: a 128-byte header records `dtype`, `shape`, and byte order, after which the raw data maps directly to an array, so reading and writing incur almost no parsing overhead. `complex128` means each complex number occupies 128 bits (16 bytes).

---

## 11. Complexity and Scale

With `N` the frame length (in symbols), `Np` the training sequence length, and `M` the equalizer order:

| Stage | Complexity | Description |
| --- | --- | --- |
| Framing | `O(N)` | Concatenation |
| Multipath convolution | `O(N·L)` | `np.convolve` |
| Noise addition | `O(N)` | Vectorized |
| Cross-correlation (timing) | `O(N·Np)` | About 0.03 s measured for 960k symbols |
| Channel estimation | `O(Np·L)` | Division |
| Wiener solution | `O(K·M² + M³)`, `K ≈ Np − M` | One small `lstsq` per delay |
| Delay search | `O(M · the above)` | At most `M` times |
| Equalization | `O(N·M)` | One convolution |
| Decision | `O(N)` | Quadrant test |

Typical scale: a 15 s / 48 kHz / stereo WAV → 11 528 000 data symbols → an `rx.npy` of about 176 MB; the full `transform + channel + restore` pipeline takes about 5 s (single core, pure NumPy). Memory is the main constraint; compute time is not the bottleneck.

---

## 12. Known Issues

| Issue | Impact | Workaround |
| --- | --- | --- |
| `probe_compare.py` does `import matplotlib` at module level | Any program importing a function from it pulls in the plotting dependency | Import `seq_zc` from `transform.py` instead |
| The training sequence type is hard-coded as ZC in `transform.py` / `restore.py` | Changing the sequence requires two edits, and the two ends easily diverge | See §7.8, modularization |
| `--seed` determines both taps and noise | Across SNRs the noise is the same realization scaled proportionally, so the BER curve may show steps | Change the seed point by point when sweeping, or average over realizations |
| Single frame, static channel | The model breaks down when the frame is longer than the channel coherence time | Split into frames and resend the training sequence between frames |

---

## 13. Limitations

1. **No synchronization algorithm**: localization relies solely on cross-correlation; carrier frequency offset estimation and timing tracking are not implemented.
2. **No error-correcting coding**: all bits are raw, and the BER is the final error rate.
3. **Single carrier**: OFDM and frequency-domain equalization are not implemented.
4. **Symbol-level baseband**: no oversampling, pulse shaping, or matched filtering is involved.
5. **Static channel**: the channel is constant within a frame; fading and Doppler are not modeled.
6. **Pure software**: not validated over real lines, sound cards, or SDRs.
7. **Sample rate is unrelated to the channel**: parameters such as `48 kHz` determine only the payload size and the audible bandwidth, with no physical correspondence to multipath or noise.

---

## 14. Environment and Reproduction

- Python 3.9+
- Dependencies: `numpy`, `matplotlib`
- The Windows console defaults to GBK; every script calls `ensure_utf8_console()` to reconfigure stdout/stderr as UTF-8
- All paths are relative to the working directory; output is written uniformly to `out/`, which must be writable

### Reproduction Order

```bash
# 0) Training sequence selection (once only)
python probe_compare.py

# 1) Modulation
python transform.py --file test_audio.wav

# 2) Channel
python channel.py

# 3) Recovery
python restore.py                      # equalization
python restore.py --no                 # baseline
python fix_wav_header.py --in out/recovered_no.wav

# 4) Evaluation
python evaluate.py --original test_audio.wav --recovered out/recovered.wav --rx out/rx.npy
```

### Additional Experiments

```bash
# Necessity of equalization (same received signal, two processing paths)
python restore.py --no --out out/noeq.wav
python fix_wav_header.py --in out/noeq.wav --out out/noeq_playable.wav

# SNR sweep
for snr in 20 25 30 35; do
  python channel.py --snr $snr --paths 8 --out out/rx_$snr.npy
  python restore.py --rx out/rx_$snr.npy --out out/rec_$snr.wav
  python evaluate.py --original test_audio.wav --recovered out/rec_$snr.wav --json out/eval_$snr.json
done

# Changing the training sequence length
python probe_m.py --m 8                # N = 255
python transform.py --file test_audio.wav --np 255
```

---

## Appendix A: A Complete Run Log

```
$ python transform.py --file test_audio.wav
Probe config  out/probe_for_transform.json -> kind=zc, n=127, u=1   [file]
Source file  test_audio.wav  (2882044 bytes)
  Bits         23056352
  Data symbols 11528176
Probe         ZC, length 127 symbols (N=127, u=1)
Frame length  11528303 symbols  (probe overhead 0.001%)

$ python channel.py --snr 35 --paths 8
Channel  8 paths, tapped delay line
Amplitude  1.00  0.70  0.39  0.13  0.06  0.02  0.01  0.01
Phase     +0°  -69°  +103°  +138°  +16°  -0°  +84°  -9°
Target SNR      35.000 dB
Measured SNR    35.000 dB

$ python restore.py
Received  11528344 symbols
Protocol  ZC probe 127 symbols, QPSK, data 11528176 symbols
1) Timing
   Frame start tau = 37
   Peak 123.9, second 78.3, peak/second = 4.0 dB
2) Channel estimate
   Amplitude: 0.98  0.62  0.17  0.11  0.13  0.06  0.07  0.07
   Phase:     -1°  +99°  +9°  -45°  -118°  -169°  -158°  -129°
3) Wiener solution (M=16, auto delay)
   Selected delay = 11
   SINR = 11.2 dB, noise variance = 1.65e-02
Output
   Wrote  out/recovered.wav  (2882044 bytes)
   Estimate  out/channel_estimate.json

$ python evaluate.py --original test_audio.wav --recovered out/recovered.wav
Evaluation manifest  out/evaluate.json
Windows opened  3
   1  Waveform fit        local waveform / sample scatter / error / per-frame RMS
   2  Spectrum comparison original / recovered / difference
   3  Signal level        cross-correlation / channel impulse response / constellations
```
