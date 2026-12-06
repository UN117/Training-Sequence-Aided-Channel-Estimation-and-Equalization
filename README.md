# README

# Training-Sequence-Aided Channel Estimation and Equalization

## 基于训练序列的信道估计与均衡：端到端基带链路的模块化仿真平台

一套纯 Python 的**基带通信链路仿真平台**。发端把任意文件调制为 QPSK 符号并在帧首前置一段已知训练序列；信道层施加多径卷积与高斯噪声；收端仅凭接收信号与预先约定的协议参数，完成帧同步、信道估计、均衡与逐比特还原。

平台的设计目标是**整条链路贯通、每个环节可拆换**：从训练序列、调制、信道、噪声、同步、估计、均衡到评估，各环节彼此独立、接口固定。研究者若想验证一种新的训练序列、一种新的均衡算法、或一种新的信道模型，只需替换对应模块，其余部分无需改动。音频文件在此充当**端到端正确性的验证载荷**，而非系统的限定用途。

---

## 目录

1. 动机与适用范围
2. 平台架构
3. 信号模型
4. 协议规范
5. 接收机算法
6. 信道与噪声模型
7. 扩展指南
8. 模块与函数参考
9. 命令行参考
10. 数据产物
11. 复杂度与规模
12. 已知问题
13. 局限
14. 环境与复现
- 附录 A 一次完整运行记录

---

## 1. 动机与适用范围

### 1.1 项目目的

一个含噪多径信道会同时带来两类损伤：**符号间干扰（ISI）**与**加性噪声**。若要从中恢复比特，接收机需要完成：

1. 定时
2. 信道估计
3. 均衡

工程上的标准做法是让发端先发送一段**收发双方都已知**的符号——训练序列（training sequence，亦常称导频 pilot 或探针 probe）——接收端用它同时完成上述三件事。这正是拨号调制解调器、GSM、LTE 等系统的实际机制。

本平台把这套机制完整实现，并把链路拆成若干**彼此独立、接口固定**的模块：

> **固定的是模块之间的数据契约（符号数组 + 协议参数），不是任何一个算法。
训练序列、调制、信道、噪声、同步、估计、均衡、评估，每一环都可以替换。**
> 

因此它既可以用来实验“某种信道会让链路退化到什么程度”，也可以用来实验“换一种均衡算法能挽回多少”、“换一种训练序列能否改善定时”——比较对象由使用者决定，链路本身不必重建。

### 1.2 误区声明

为避免误读，明确边界：

- 不是硬件系统，**没有**经过声卡、示波器或 SDR 验证；
- 不是完整的通信标准实现，**没有**纠错编码、交织、载波同步、定时跟踪；
- 不是信号增强（denoising）工具——“还原”指**恢复比特**，而非美化音频；
- 信道作用于**符号序列**，与音频采样率无物理对应关系；音频只是载荷字节。

### 1.3 固定的是接口，不是算法

平台的可复用性并不来自“某个模块写死了”，而来自**模块间数据契约的稳定**。整条链路只依赖两条约定：

1. 模块之间只传递两类数据：`complex128` 一维符号数组（`.npy`）与 JSON 格式的协议参数。
2. 接收端只允许看到 `out/rx.npy` 与 `out/probe.json`；真实信道与原始文件对它不可见。

守住这两条，任何一环都可以被替换。按“需要改几处”可分为四类：

| 类别 | 模块 | 改动位置 | 典型替换 |
| --- | --- | --- | --- |
| **协议类**（收发必须一致） | 训练序列、调制方式、帧结构 | 发端 + 收端 | 换成 m 序列、换成 16QAM、加循环前缀 |
| **物理类**（只影响传播） | 信道、噪声 | 仅信道端 | 换成实测冲激响应、加瑞利衰落与多普勒 |
| **接收算法类** | 定时、信道估计、均衡、判决 | 仅收端 | 换成 MMSE、RLS、判决反馈均衡、最大似然序列检测 |
| **评估类** | 指标、可视化 | 仅评估端 | 增加 PSNR、误差矢量幅度（EVM）、吞吐量 |

> 这张表回答了“我想研究 X 该从哪里下手”：先确认 X 属于哪一类，就知道要改一处还是两处。协议类必须两端同步修改，否则收发使用的假设不一致，链路直接失效；其余三类只改一端即可。
> 

**已经贯通的部分**：上述所有环节均有可用实现，且端到端验证通过（§7）。这意味着任何替换都是在**一个能跑通的基线**上做对照，而不是从零调试链路——这正是本平台与“零散实现几个算法”的区别。

---

## 2. 平台架构

### 2.1 分层

```mermaid
flowchart TB
    subgraph L1["① 离线设计 · probe_*.py / prime_and_m.py"]
        direction LR
        A1["长度可行性<br/>prime_and_m.py"] --> A2["序列选型<br/>probe_m / probe_zc / probe_random"] --> A3["七种候选对比<br/>probe_compare.py"]
    end
    subgraph L2["② 协议层 · 发端 · transform.py"]
        direction LR
        B1["文件 → 比特"] --> B2["QPSK 映射"] --> B3["组帧"]
    end
    subgraph L3["③ 物理层 · channel.py"]
        direction LR
        C1["多径卷积"] --> C2["AWGN"]
    end
    subgraph L4["④ 协议层 · 收端 · restore.py"]
        direction LR
        D1["定时"] --> D2["信道估计"] --> D3["均衡"] --> D4["判决"]
    end
    subgraph L5["⑤ 评估层 · evaluate.py"]
        direction LR
        E1["字节层"] --> E2["比特层"] --> E3["音频层"]
    end

    A3 -.->|"out/probe.json"| B3
    B3 -->|"out/tx.npy"| C1
    C2 -->|"out/rx.npy"| D1
    D4 -->|"还原文件"| E1
```

### 2.2 数据流

```mermaid
flowchart TD
    SRC["源文件<br/>48 kHz · stereo · 16-bit WAV"] -->|"transform.py"| TX["out/tx.npy<br/>[ 训练序列 Np=127 / QPSK 数据 ]"]
    TX -->|"channel.py"| RX["out/rx.npy<br/>zeros(37) ++ conv(tx, h) + AWGN"]
    RX -->|"restore.py"| REC["还原文件<br/>out/recovered.wav / recovered_no.wav"]
    REC -->|"evaluate.py"| EV["out/evaluate.json<br/>+ 图形窗口"]
    REC -->|"fix_wav_header.py<br/>仅当容器头损坏"| FIX["out/*_playable.wav"]
    FIX -.-> EV

    TX -.- CFG[("out/probe.json<br/>协议参数")]
    RX -.- TRU[("out/channel_truth.json<br/>真实抽头")]
    REC -.- EST[("out/channel_estimate*.json<br/>估计结果")]
```

### 2.3 模块清单

| 文件 | 角色 | 输入 | 输出 |
| --- | --- | --- | --- |
| `prime_and_m.py` | 求解长度的可行集 | — | 终端 |
| `probe_m.py` | m 序列最优配置搜索 | — | 终端 |
| `probe_zc.py` | ZC 根指数搜索 | — | 终端 |
| `probe_random.py` | 随机序列最优种子搜索 | — | 终端 |
| `probe_compare.py` | 七种候选对比并选优 | 三族最优配置 | `out/probe.json`、图形窗口 |
| `transform.py` | 调制与组帧 | 源文件、`out/probe.json` | `out/tx.npy`、`out/probe.json` |
| `channel.py` | **物理层**：多径 + 噪声 | `out/tx.npy` | `out/rx.npy`、`out/channel_truth.json` |
| `restore.py` | 接收机 | `out/rx.npy`、`out/probe.json` | 还原文件、`out/channel_estimate*.json` |
| `fix_wav_header.py` | 容器头重建 | 损坏的还原文件 | 可播放 WAV |
| `evaluate.py` | 评估与可视化 | 原始文件、还原文件 | `out/evaluate.json`、图形窗口 |

### 2.4 文件契约

接收机可见的信息被严格限制为两项：**接收信号**与**协议参数**。真实信道参数与原始文件对接收机不可见。

| 文件 | 写者 | 读者 | 内容 |
| --- | --- | --- | --- |
| `out/probe.json` | `probe_compare.py`（探针选择）`transform.py`（补帧参数） | `transform.py`、`restore.py`、`evaluate.py` | 探针类型/长度/根指数、源文件名、字节数、符号数 |
| `out/channel_truth.json` | `channel.py` | `evaluate.py` | 真实抽头（幅度/相位）、SNR、延迟、种子 |
| `out/channel_estimate.json` | `restore.py` | 研究员、`evaluate.py` | 定时、信道估计、均衡器参数 |
| `out/evaluate.json` | `evaluate.py` | 研究员 | 三层指标、弹窗清单 |

> **顺序约束**：`probe_compare.py` 写入的是全新字典，会覆盖帧参数，故必须 `probe_compare → transform`。若重跑了探针选型，`transform` 也要重跑。
> 

---

## 3. 信号模型

### 3.1 记号

| 符号 | 含义 |
| --- | --- |
| $N_p$ | 训练序列长度，取 127 |
| $L$ | 信道抽头数（时延扩展，单位：符号） |
| $M$ | 均衡器阶数，取 16 |
| $N_d$ | 数据符号数 |
| $s[m]$ | 第 $m$ 个 QPSK 数据符号 |
| $p[k]$ | 第 $k$ 个训练符号 |
| $h[l]$ | 信道第 $l$ 个抽头（复） |
| $n[k]$ | 复高斯噪声 |
| $r[k]$ | 接收符号 |
| $c[m]$ | 训练序列与接收信号的互相关 |
| $\hat\tau$ | 帧起点估计值 |
| $d$ | 均衡器固有延迟 |
| $\mathbf{w}$ | 均衡器权向量，长度 $M$ |
| $\mathbf{x}_n$ | 第 $n$ 个时刻的输入向量 $[r[n],\dots,r[n-M+1]]^{T}$ |

### 3.2 发端

帧由训练段与数据段拼接：

$$
x[k]=
\begin{cases}
p[k], & 0 \le k < N_p \\
s[k-N_p], & N_p \le k < N_p + N_d
\end{cases}
$$

QPSK 映射把每两个比特映为一个复符号：

$$
s[m]=\frac{1}{\sqrt2}\Big[(2b_{2m}-1)+j\,(2b_{2m+1}-1)\Big],
\qquad b_i\in\{0,1\}
$$

归一化因子 $1/\sqrt2$ 使符号模值为 1：

$$
\big|p[k]\big|=\big|s[m]\big|=1
$$

若数据符号幅度为 $\sqrt2$（未归一化的 QPSK），则用训练段求得的均衡器作用到数据段时会引入固定的 $1/\sqrt2$ 增益偏差，判决随之出错。

### 3.3 信道

多径为抽头延迟线，噪声为加性复高斯：

$$
y[k]=\sum_{l=0}^{L-1} h[l]\,x[k-l],
\qquad
r[k]=y[k]+n[k]
$$

实际送入接收端的是在帧前补齐零符号后的数组：

$$
r_{\text{arr}}=\big[\underbrace{0,\dots,0}_{\text{delay}=37},\; r[0],r[1],\dots\big]
$$

### 3.4 收端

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

各步的推导见 §5。

### 3.5 指标定义

**峰值旁瓣比Peak Sidelobe Ratio**（非周期自相关，评价训练序列的定时锐度）：

$$
R[m]=\sum_{k=0}^{N-1-m}p^{\ast}[k]\,p[k+m]
$$

$$
\mathrm{PSLR}=20\log_{10}\frac{\displaystyle\max_{m\neq 0}\big|R[m]\big|}{\big|R[0]\big|}\ \ \text{[dB]}
$$

**峰/次峰比**（评价本次定时的可靠性）：

$$
\mathrm{PeakRatio}=20\log_{10}\frac{\big|c[\hat\tau]\big|}{\displaystyle\max_{m\neq\hat\tau}\big|c[m]\big|}\ \ \text{[dB]}
$$

**信干噪比Signal-to-Interference-Plus-Noise Ratio**（均衡器延迟的选择准则，详见 §5.4）：

$$
\mathrm{SINR}=10\log_{10}\frac{\big|g[d]\big|^{2}}{\displaystyle\sum_{j\neq d}\big|g[j]\big|^{2}+\sigma^{2}\|\mathbf{w}\|^{2}},
\qquad g=h\ast\mathbf{w}^{\ast}
$$

**误比特率Bit Error Ratio**：

$$
\mathrm{BER}=\frac{N_{\text{err}}}{N_{\text{total}}}
$$

其中 $N_{\text{err}}$ 为判错的比特数，$N_{\text{total}}$ 为参与比较的总比特数。

**归一化均方误差Normalized Mean Square Error与重建信噪比Raconstruction Signal-to-Noise Ratio**（音频载荷的波形保真度）：

$$
\mathrm{NMSE}=\frac{\displaystyle\sum_{n}\big|y[n]-x[n]\big|^{2}}{\displaystyle\sum_{n}\big|x[n]\big|^{2}},
\qquad
\mathrm{SNR}_{\text{rec}}=-10\log_{10}\mathrm{NMSE}\ \ \text{[dB]}
$$

---

## 4. 协议规范

### 4.1 帧格式

```
┌──────────────────────┬────────────────────────────────────┐
│  training p[0..Np-1] │  data symbols                      │
│  ZC, u = 1, Np = 127 │  2 bit / symbol                    │
└──────────────────────┴────────────────────────────────────┘
```

不设长度字段。因为 $8\,\text{bit}=1\,\text{byte}$，比特数恒为 8 的倍数（必为偶数），QPSK 天然配对，接收端由

$$
N_{\text{bytes}}=\frac{N_{\text{symbols}}\times 2}{8}
$$

即可推知原始长度。负载信息由协议参数文件携带。

### 4.2 调制

**Quadrature Phase Shift Keying**， Gray 映射，四星座点位于 $(\pm 1\pm 1j)/\sqrt2$：

| $b_0$（I） | $b_1$（Q） | 符号 |
| --- | --- | --- |
| 0 | 0 | $(-1-1j)/\sqrt2$ |
| 0 | 1 | $(-1+1j)/\sqrt2$ |
| 1 | 0 | $(+1-1j)/\sqrt2$ |
| 1 | 1 | $(+1+1j)/\sqrt2$ |

判决即象限判断：

$$
b_0=\mathbf{1}\big[\Re\,\hat y>0\big],\qquad
b_1=\mathbf{1}\big[\Im\,\hat y>0\big]
$$

映射与反映射必须严格互逆，因此两者实现于同一模块（`transform.py`），接收端直接导入。

> 存储代价：符号以 `complex128` 存储（16 字节/符号），每字节对应 4 个符号，故 `.npy` 约为源文件的 $16\times 4=64$ 倍。
> 

### 4.3 训练序列的选型

长度取 $N_p=127$ 的依据是**控制变量**：它同时满足三类候选的长度约束——

- m 序列要求 $N=2^{m}-1$；
- Legendre 序列要求 $N$ 为奇素数；
- Zadoff-Chu 要求 $N$ 为奇数。

`prime_and_m.py` 在 $[100,1000]$ 内搜索，发现 127 是唯一同时满足三者之数，于是所有候选可在同一长度下直接比较。

**选型方法**：对每一族在其**完整设计空间**内搜索最优配置，再在同一指标 $\mathrm{PSLR}$ 下横向比较。七种序列的定义如下（$k=0,1,\dots,N-1$）：

| 序列 | 定义（$k=0,1,\dots,N-1$） | 长度约束 |
|---|---|---|
| 全 1 | $p[k]=1$ | 任意 $N$ |
| 单脉冲 | $p[k]=\delta[k]$ | 任意 $N$ |
| 随机 $\pm1$ | $p[k]\in\{-1,+1\}$，等概率 | 任意 $N$ |
| m 序列 | $s[n]=s[n-m]\oplus s[n-1]$，$p[k]=1-2s[k]$ | $N=2^{m}-1$ |
| 线性扫频 | $p[k]=\exp\left(j\pi k^{2}/N\right)$ | 任意 $N$ |
| Legendre | $p[k]=\left(\frac{k}{N}\right)$ | $N$ 为奇素数 |
| Zadoff-Chu | $p[k]=\exp\left(-j\pi u\,k(k+1)/N\right)$ | $N$ 为奇数，$\gcd(u,N)=1$ |

比较结果：

| 序列 | 搜索空间 | 最优 PSLR | 说明 |
| --- | --- | --- | --- |
| 单脉冲 | 1 | $-\infty$ | 旁瓣完美，但主峰仅 1，处理增益 0 dB，排除 |
| **Zadoff-Chu ($u=1$)** | 126 个根指数 | **−27.37 dB** | 选用 |
| 线性扫频 chirp | 1 | −27.37 dB | 与 ZC 等价（见下） |
| m 序列 | 2286 个（18 多项式 × 127 初态） | −24.01 dB | 分布 −17.99 ~ −24.01，$\sigma=0.85$ dB |
| 随机 $\pm1$ | 5000 个种子 | −19.80 dB | 分布 −7.59 ~ −19.80，$\sigma=1.51$ dB |
| Legendre | 1 | −16.50 dB | 旁瓣偏高 |
| 全 1 | 1 | −0.07 dB | 任何错位均可对齐，无法分辨 |

**ZC 与 chirp 的等价性**。二者满足

$$
p_{zc}[k]=p^{\ast}_{chirp}[k]\cdot e^{-j\pi k/N}
$$

即仅相差一个共轭与一个线性相位。考察这两个操作对自相关模值的影响：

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

两者均不改变模值，故非周期自相关逐点相同、$\mathrm{PSLR}$ 必然相等。本实验中二者可互换。

**关于“族内最优”的口径**。三族均取其设计空间内的最优配置，标准一致。需注意该口径对自由参数多的族有利——但随机序列即使在 20000 个种子中搜索也未突破 −20 dB，与 ZC 相差 7 dB 以上，属结构性差距而非搜索不足。

### 4.4 为什么首径必须最强

抽头生成时令 $h_0=1$ 且后续每条径取上一条的 $0.3\sim0.8$ 倍。若允许后径强于首径，则

$$
c[m]\approx\sum_l h[l]\,N_p\,\delta[m-l]
$$

的主峰可能出现在 $l\neq 0$ 处，$\hat\tau$ 将偏移数个符号，整帧解错。这是模型设定的约束，而非算法缺陷。

---

## 5. 接收机算法

### 5.1 定时

$$
c[m]=\sum_{t=0}^{N_p-1}p^{\ast}[t]\,r[m+t],
\qquad
\hat\tau=\arg\max_{m}\big|c[m]\big|
$$

$c$ 的峰值位置即训练序列的起始样点。可靠性以峰/次峰比衡量（见 §3.5）：

| Peak/Second | 含义 |
| --- | --- |
| $>20$ dB | 峰极尖锐，定时几乎不会错 |
| $10\sim20$ dB | 峰明显，基本可靠 |
| $<10$ dB | 峰不突出，可能定错位 |

### 5.2 信道估计

**推导**。接收信号为训练序列经信道的响应加噪声：

$$
r[k]=\sum_{l=0}^{L-1}h[l]\,p[k-l]+n[k]
$$

代入互相关定义：

$$
\begin{aligned}
c[m]
&=\sum_{t=0}^{N_p-1}p^{\ast}[t]\left(\sum_{l=0}^{L-1}h[l]\,p[m+t-l]+n[m+t]\right)\\
&=\sum_{l=0}^{L-1}h[l]\underbrace{\sum_{t=0}^{N_p-1}p^{\ast}[t]\,p[m+t-l]}_{R_p(m-l)}
+\underbrace{\sum_{t}p^{\ast}[t]\,n[m+t]}_{\text{noise term}}
\end{aligned}
$$

即

$$
c[m]=\sum_{l=0}^{L-1}h[l]\,R_p(m-l)+w[m]
$$

其中 $R_p(d)$ 为训练序列的自相关。理想训练序列满足

$$
R_p(d)=N_p\,\delta[d]
$$

代入得

$$
c[m]\approx N_p\,h[m]+w[m]
$$

在信噪比较大时可略去噪声项，计入帧起点 $\hat\tau$：

$$
c[m]\approx N_p\,h[m-\hat\tau]
\;\Longrightarrow\;
\hat h[l]=\frac{c[\hat\tau+l]}{N_p},\quad l=0,1,\dots,L-1
$$

**一次互相关同时给出定时与信道**，这是训练序列机制的核心优势。

### 5.3 均衡器

#### 5.3.1 Wiener 解（默认）

令 $\mathbf{x}_n=[r[n],r[n-1],\dots,r[n-M+1]]^{T}$，均衡器输出与误差为

$$
y[n]=\mathbf{w}^{H}\mathbf{x}_n=\sum_{k=0}^{M-1}w^{\ast}[k]\,r[n-k],
\qquad
e[n]=p[n-d]-y[n]
$$

目标是最小化均方误差：

$$
\mathbf{w}_{\text{opt}}=\arg\min_{\mathbf{w}}\ \mathbb{E}\Big[\big|p[n-d]-\mathbf{w}^{H}\mathbf{x}_n\big|^{2}\Big]
$$

对 $\mathbf{w}^{\ast}$ 求导并令其为零，得 Wiener–Hopf 正规方程

$$
\mathbf{R}\,\mathbf{w}=\mathbf{p},
\qquad
\mathbf{R}=\mathbb{E}\big[\mathbf{x}_n\mathbf{x}_n^{H}\big],\quad
\mathbf{p}=\mathbb{E}\big[\mathbf{x}_n\,d^{\ast}[n]\big]
$$

**实现方式**。设 $\mathbf{u}=\mathbf{w}^{\ast}$，则 $y[n]=\mathbf{x}_n^{T}\mathbf{u}$，问题等价于线性最小二乘

$$
\min_{\mathbf{u}}\ \big\|\mathbf{X}\mathbf{u}-\mathbf{d}\big\|^{2},
\qquad
\hat{\mathbf{u}}=\big(\mathbf{X}^{T}\mathbf{X}\big)^{-1}\mathbf{X}^{T}\mathbf{d},
\qquad
\hat{\mathbf{w}}=\hat{\mathbf{u}}^{\ast}
$$

其中 $\mathbf{X}$ 的第 $n$ 行为 $\mathbf{x}_n^{T}$，$\mathbf{d}$ 的第 $n$ 项为 $p[n-d]$。

实现上直接调用 `numpy.linalg.lstsq` 而不显式构造 $\mathbf{R}$：$\mathbf{R}$ 的元素究竟对应 $\mathbb{E}[x_ix_j^{\ast}]$ 还是 $\mathbb{E}[x_i^{\ast}x_j]$ 极易写反，交给最小二乘求解器可规避这一类错误。

**Tikhonov 正则化**（`reg`，默认 $10^{-3}$）。信道存在深零点、训练序列过短或噪声较强时 $\mathbf{X}^{T}\mathbf{X}$ 接近奇异，权重会爆炸。构造增广问题：

$$
\Big\|\mathbf{A}\mathbf{u}-\mathbf{b}\Big\|^{2}
=\left\|
\begin{bmatrix}\mathbf{X}\\ \sqrt{\lambda}\,\mathbf{I}\end{bmatrix}\mathbf{u}
-\begin{bmatrix}\mathbf{d}\\ \mathbf{0}\end{bmatrix}
\right\|^{2}
=\big\|\mathbf{X}\mathbf{u}-\mathbf{d}\big\|^{2}+\lambda\|\mathbf{u}\|^{2}
$$

其解即

$$
\hat{\mathbf{u}}=\arg\min_{\mathbf{u}}\ \big\|\mathbf{X}\mathbf{u}-\mathbf{d}\big\|^{2}+\lambda\|\mathbf{u}\|^{2}
$$

#### 5.3.2 LMS（可选）

- 输入向量：$\mathbf{x}_n=[r[n],r[n-1],\dots,r[n-M+1]]^{T}$
- 滤波器输出：$y[n]=\mathbf{w}^{H}\mathbf{x}_n$
- 瞬时误差：$e[n]=p[n-d]-y[n]$
- 权重更新：$\mathbf{w}\leftarrow\mathbf{w}+\mu\,e^{\ast}[n]\,\mathbf{x}_n$

$\mu$ 为步长。以训练序列为期望响应逐符号迭代。默认求解器为 Wiener；LMS 作为对照保留。

### 5.4 延迟选择

多径信道可能非最小相位，因果滤波器无法零延迟求逆，必须允许 $y[n]\approx p[n-d]$；但 $d$ 过大会引入更多噪声。`search_delay()` 遍历所有候选延迟，以信干噪比择优。

**合成响应与信干噪比**。把估计信道与均衡器卷积，得到从数据符号到均衡器输出的等效响应：

$$
g=h\ast\mathbf{w}^{\ast},
\qquad
g[j]=\sum_{l}h[l]\,w^{\ast}[j-l]
$$

理想情况下 $g$ 为冲激；实际存在残余码间干扰。令 $d$ 为目标抽头，则

$$
\mathrm{SINR}=10\log_{10}\frac{\big|g[d]\big|^{2}}{\displaystyle\sum_{j\neq d}\big|g[j]\big|^{2}+\sigma^{2}\|\mathbf{w}\|^{2}}
$$

分母第一项为残余 ISI，第二项为均衡器对噪声的放大。返回的是 $g$ 的**实际峰位**而非候选延迟本身——多径会使均衡后的最佳采样点偏移：

$$
d_{\text{ret}}=\arg\max_{j}\big|g[j]\big|
$$

**为什么不以训练 MSE 为准**。$N_p=127$、$M=16$ 时，训练误差主要由“拟合到这一次训练序列实现”决定。8 径、35 dB 下的实测结果：

| delay | 训练 MSE | BER |
| --- | --- | --- |
| 11 | 0.0353 | $\mathbf{0}$ |
| 12 | 0.0307 | $2.6\times10^{-7}$ |
| 13 | $\mathbf{0.0302}$（最低） | $4.2\times10^{-3}$ |

训练 MSE 仅差约 15%，BER 却相差四个数量级。此时

$$
\arg\min_{d}\ \mathrm{MSE}_{\text{train}}(d)=13,
\qquad
\arg\min_{d}\ \mathrm{BER}(d)=11
$$

若以训练 MSE 为准，会得到“信噪比越高、误码反而越多”的非单调结果。$\mathrm{SINR}$ 同时惩罚残余 ISI 与噪声放大，与 BER 走向一致。

### 5.5 判决与还原

$$
\hat s[n]=\mathrm{sgn}\!\big(\Re\,\hat y[n]\big)+j\,\mathrm{sgn}\!\big(\Im\,\hat y[n]\big)
$$

按 §4.2 的反映射取回比特：

$$
\hat b_{2m}=\mathbf{1}\big[\Re\,\hat s[m]>0\big],
\qquad
\hat b_{2m+1}=\mathbf{1}\big[\Im\,\hat s[m]>0\big]
$$

`np.packbits` 转字节，按协议参数截断至原始长度 $N_{\text{bytes}}$ 后写出。

---

## 6. 信道与噪声模型

### 6.1 抽头延迟线

$$
h_0=1,\quad
h_i=\Big(\prod_{k=1}^{i}u_k\Big)e^{j\varphi_i},
\quad
u_k\sim\mathcal{U}(0.3,\,0.8),\quad
\varphi_i\sim\mathcal{U}(0,\,2\pi)
$$

| 设定 | 理由 |
| --- | --- |
| $h_0=1$ | 提供参考电平；避免整条信号被随机数整体缩放 |
| 逐径递减 | 后到的是反射，能量更小；并保证首径最强（见 §4.4） |
| 相位均匀随机 | 避免多径碰巧同相叠加或相互抵消这两种退化情形 |

默认 $L=3$。`--paths 8` 可产生明显 ISI 的信道，用于演示均衡的必要性。

### 6.2 噪声标定

$$
P_{\text{sig}}=\mathbb{E}\big[|y|^{2}\big],
\quad
\mathrm{SNR}_{\text{dB}}=10\log_{10}\frac{P_{\text{sig}}}{\mathbb{E}\big[|n|^{2}\big]},
\quad
\sigma=\sqrt{P_{\text{sig}}\cdot10^{-\mathrm{SNR}_{\text{dB}}/10}}
$$

复噪声按

$$
n=\frac{\sigma}{\sqrt2}\big(n_{\text{re}}+j\,n_{\text{im}}\big),
\quad
n_{\text{re}},n_{\text{im}}\sim\mathcal{N}(0,1)
$$

构造，于是

$$
\mathbb{E}\big[|n|^{2}\big]
=\frac{\sigma^{2}}{2}\Big(\mathbb{E}\big[n_{\text{re}}^{2}\big]+\mathbb{E}\big[n_{\text{im}}^{2}\big]\Big)
=\frac{\sigma^{2}}{2}\cdot 2=\sigma^{2}
$$

与 $\mathrm{SNR}_{\text{dB}}$ 的定义自洽。

**漏乘 $\sqrt2$ 会使实测信噪比偏高 3 dB**。因此 `add_awgn()` 会回算实测 SNR：

$$
\mathrm{SNR}_{\text{meas}}=10\log_{10}\frac{P_{\text{sig}}}{\hat\sigma^{2}},
\qquad
\big|\mathrm{SNR}_{\text{meas}}-\mathrm{SNR}_{\text{dB}}\big|<0.1\ \text{dB}
$$

偏离即警告——这一自检是后续所有 BER 结论可信的前提。

### 6.3 判决余量：两类多径为何表现迥异

设第 $n$ 个接收符号为

$$
r_n=\underbrace{h_0 s_n}_{\text{signal}}+\underbrace{\sum_{l\ge1}h_l s_{n-l}}_{I_n\text{ (ISI)}}+\underbrace{n_n}_{\text{noise}},
\qquad h_0=1
$$

考察实部。QPSK 符号满足 $\Re\{s_n\}=\pm 1/\sqrt2$，故判错的条件是干扰与噪声之和把该分量推过零点：

$$
\Big|I_n+\Re\{n_n\}\Big|>\frac{1}{\sqrt2}
$$

且干扰的方向必须与信号相反。

定义**判决余量**

$$
\mu=\frac{1}{\sqrt2}-\max_{\text{realizable}}\big|I_n\big|
$$

$I_n$ 不是连续随机量，而是由 $s_{n-l}\in\{\pm1\pm1j\}/\sqrt2$ 的有限组合构成的**离散点阵**。于是：

| 情形 | $\mu$ | 主导因素 | BER 与 SNR 的关系 |
| --- | --- | --- | --- |
| 3 径（$L=3$） | $\mu>0$（实测约 $0.26$） | 噪声 | 无噪声时**恒为 0**；SNR 下降后才逐渐上升 |
| 8 径（$L=8$） | $\mu<0$ | 干扰 | 无论 SNR 多高都**触底**，约 $10^{-1}$ |

以实测信道 $h=\{1,\;0.62e^{j99^\circ},\;0.17e^{j9^\circ}\}$ 为例，遍历 16 种符号组合可得最坏情况

$$
I_n^{\max}\approx -0.445
\;\Longrightarrow\;
\mu\approx 0.707-0.445=0.262
$$

即无噪声时永不错判，只有噪声幅度接近 $0.262$ 时才开始越界。这解释了 §7.3 中“3 径在 40 dB 下即使不均衡也零误码”这一现象。

### 6.4 前置零符号

帧前插入 $\text{delay}=37$ 个零符号。若不加，则

$$
\hat\tau=\arg\max_m|c[m]|
$$

恒等于 0，无需搜索即得，定时环节无意义。

## 7. 扩展指南

本节按 §1.3 的四类逐项说明。每条都给出：改哪个函数、必须保持什么接口、以及漏改会怎样。

### 7.1 替换训练序列（协议类）

**改两处。**

- `transform.py::seq_zc(n, u)` —— 发端生成；
- `restore.py::main()` 中同一处调用（以及 `evaluate.py` 的可视化分支）—— 收端重建。

**必须保持的接口**：返回长度为 `n`、模值为 1 的 `complex128` 数组；长度写入 `out/probe.json` 的 `n` 字段，根指数写 `u`（或泛化为 `kind` + 参数字典）。

**漏改的后果**：两端生成不同序列，互相关没有峰，`τ̂` 落在噪底上，BER ≈ 0.5。这类错误不报异常、极难定位，因此**序列生成函数必须只有一份实现**，由收发两端导入。

**建议**：新增 `probes.py`，实现 `make(kind, n, **kw) -> ndarray`，把 ZC / m 序列 / chirp / Legendre / 随机统一到一个入口；`probe_compare.export_config` 写出的 `kind` 字段即用于此处分派。

### 7.2 替换调制方式（协议类）

**改两处。**

- `transform.py::bits_to_qpsk / qpsk_to_bits` —— 映射与反映射必须严格互逆，且保持在同一文件内；
- `restore.py` 与 `evaluate.py` 通过导入使用，无需改调用点。

**必须保持的接口**：`bits_to_qpsk` 接受 `uint8` 的 0/1 数组，返回 `complex128` 符号；符号平均功率须与训练序列一致（训练序列恒模为 1）。若换 16QAM，应将星座点归一化到单位平均功率，否则数据段与训练段能量不一致，均衡器权值会出现固定增益偏差。

**典型扩展**：16QAM、8PSK、π/4-QPSK，或加入差分编码以规避相位模糊。

### 7.3 替换信道模型（物理类）

**改三处，仅限 `channel.py`。**

1. `make_channel(n_paths, rng)` —— 返回新的抽头向量；
2. `main()` 中的那一行 `np.convolve(tx, h)` —— 若信道无法表示为线性卷积（时变、含频偏、非线性），换成相应的作用函数；
3. `main()` 末尾的 `truth` 字典 —— 保持 `Amplitude` / `Phase` 两个字段被写出，`evaluate.py` 的“真实 vs 估计”对比才可用。

**必须保持的接口**：输出 `out/rx.npy` 为 `complex128` 一维数组，长度 ≥ `delay + Np + N_data`；帧前保留 `delay` 个零符号。

**典型扩展**：实测房间冲激响应、电话线桥接抽头模型、瑞利衰落 + 多普勒、水声信道的稀疏多径。

### 7.4 替换噪声模型（物理类）

**改一处**：`channel.py::add_awgn(y, snr_db, rng)`。

**必须保持的接口**：返回四元组 `(y+noise, noise, sigma, measured_db)`。第四项 `measured_db` 用于自检——若实测信噪比与目标偏离超过 0.1 dB 即告警。这一自检是后续所有 BER 结论可信的前提，替换噪声模型时**不要删除**。

**典型扩展**：带限噪声（先滤波再加）、脉冲噪声、周期性窄带干扰、来自真实录音的环境噪声。

### 7.5 替换同步或信道估计算法（接收算法类）

**改一处，仅限 `restore.py`。**

| 环节 | 当前实现 | 替换方式 |
| --- | --- | --- |
| 定时 | `find_frame_start()`，互相关取峰 | 改为匹配滤波 + 门限检测、或基于循环前缀的定时 |
| 信道估计 | `estimate_channel()`，相关法 | 改为 LS（解 Toeplitz 方程）、MMSE、或频域 LS |

**必须保持的接口**：`find_frame_start(rx, probe)` 返回 `(tau, c)`，其中 `c` 用于绘图；`estimate_channel(c, tau, n_taps, np_len)` 返回长度 `n_taps` 的复抽头向量。后续均衡器只依赖这两者。

**注意**：`search_delay()` 以 `ĥ` 计算合成响应来评估 SINR，因此信道估计的准确性会直接影响延迟选择。若替换为更精确的估计器，延迟选择通常也会随之改善。

### 7.6 替换均衡器（接收算法类）

**改两处，仅限 `restore.py`。**

1. 新增 `solve_xxx(rx_probe, probe, m_taps, ...) -> (w, mse)`；
2. 在 `main()` 的 `--solver` 分派中增加一支。

**必须保持的接口**：返回与 `m_taps` 等长的复权向量 `w`，且满足 `y[n] = Σ_k conj(w[k])·rx[n−k]`。后续 `equalize()` 与判决无需改动。

**可选替换**：MMSE（需噪声方差）、RLS（收敛更快）、判决反馈均衡（DFE，对抗深衰落）、最大似然序列检测（MLSE，复杂度高但最优）。

> 注意：不同均衡器的固有延迟不同。`--eq-delay` 为 `None` 时由 `search_delay()` 自动搜索；若新算法有确定延迟，显式传入可省去搜索。
> 

### 7.7 扩展评估指标（评估类）

**改一处**：`evaluate.py::compare()` 与 `build_manifest()`。

新增指标只需在 `compare()` 的返回字典中加字段，并在 `build_manifest()` 中归入相应层。`main()` 无需改动——终端只输出清单路径与弹窗列表。

**典型扩展**：误差矢量幅度（EVM）、星座图收敛度、不同信噪比下的吞吐量、算法运行时间。

### 7.8 模块化重构建议

当前实现已做到“接口稳定”，但仍有若干耦合点值得拆开：

| 现状 | 问题 | 建议 |
| --- | --- | --- |
| 训练序列的类型在 `transform.py` 与 `restore.py` 中各写一份调用 | 换序列要改两处，易漏 | 抽出 `probes.py`，统一入口 |
| 信道只有 `make_channel()` 一个函数 | 多信道模型需并列实现 | 抽出 `channels.py`，以类或工厂函数组织 |
| 噪声只有 `add_awgn()` | 同上 | 抽出 `noise.py` |
| 均衡器通过 `--solver` 字符串分派 | 新增需改 `if/elif` 链 | 改为字典注册表 `{"wiener": solve_wiener, ...}` |

完成上述拆分后，“换一个环节”将从“改代码”降为“换配置项”，平台的实验效率会有实质提升。

---

## 8. 模块与函数参考

### 8.1 `prime_and_m.py`

在给定区间搜索同时满足“素数”与“`2^m − 1`”的整数，用于确定训练序列长度。

| 函数 | 签名 | 说明 |
| --- | --- | --- |
| `is_prime` | `is_prime(n) -> bool` | 试除法；跳过偶数，上界 `isqrt(n)` |
| `is_mersenne_number` | `is_mersenne_number(n) -> bool` | `n > 0 and (n & (n+1)) == 0` |

脚本在 `100 ~ 1000` 内求交集，输出 `[127]`。

### 8.2 `probe_m.py`

m 序列的最优配置搜索。`N = 127` 时空间为 18 个本原多项式 × 127 个非零初态 = **2286 个序列**。

| 函数 | 签名 | 说明 |
| --- | --- | --- |
| `lfsr_period` | `lfsr_period(taps, m) -> int` | 从 `1,0,…,0` 起运行 LFSR，返回回到初态的步数；最大长度配置返回 `2^m−1` |
| `run_lfsr` | `run_lfsr(taps, state, steps) -> ndarray` | 产生 `steps` 个 0/1 输出；`taps` 为参与异或的级号 |
| `aperiodic_pslr` | `aperiodic_pslr(p) -> float` | 非周期峰值旁瓣比（dB） |
| `find_polynomials` | `find_polynomials(m) -> list` | 枚举所有最大长度反馈配置 |
| `main` | `main() -> int` | 双重循环遍历“多项式 × 初态”，按 PSLR 排序输出 |

**结果**：最优 `taps = (7,1,2,3)`、初态全 1，PSLR = −24.01 dB；最差 −17.99 dB，均值 −20.75 ± 0.85 dB。`--m` 可推广到其他阶（`m = 8 → N = 255`）。

### 8.3 `probe_zc.py`

| 函数 | 签名 | 说明 |
| --- | --- | --- |
| `zc` | `zc(n, u) -> ndarray` | `p[k] = exp(−jπu·k(k+1)/n)`，单位模 |
| `aperiodic_pslr` | `aperiodic_pslr(p) -> float` | 非周期峰值旁瓣比 |
| `periodic_pslr` | `periodic_pslr(p) -> float` | 周期峰值旁瓣比；对所有 `u` 均应接近 0，作为对照 |
| `main` | `main() -> int` | 遍历 1..N−1 中与 N 互质的根指数 |

**结果**：`u = 1`（与 `u = 126` 并列）最优，PSLR = −27.37 dB；最差 `u = 125` 为 −9.94 dB，均值 −13.99 ± 3.93 dB。

> 非周期旁瓣强烈依赖根指数，而周期旁瓣对所有 `u` 均为零。帧同步使用非周期互相关，故**必须指定 `u`**。
> 

### 8.4 `probe_random.py`

| 函数 | 签名 | 说明 |
| --- | --- | --- |
| `aperiodic_pslr` | `aperiodic_pslr(p) -> float` | 同上 |
| `make_random` | `make_random(n, seed) -> ndarray` | `default_rng(seed).choice([-1, +1], n)` |
| `main` | `main() -> int` | 遍历 `base_seed .. base_seed + trials − 1` |

**结果**：5000 个种子中最优 `seed = 1739`，PSLR = −19.80 dB；最差 −7.59 dB，均值 −14.11 ± 1.51 dB。扩大至 20000 个未找到更优值，该族在 `N = 127` 时的下限约 −20 dB。

### 8.5 `probe_compare.py`

将三族最优配置与其余候选置于同一指标下比较，并导出胜者。

| 名称 | 说明 |
| --- | --- |
| `N = 127` | 统一长度（控制变量） |
| `FLOOR = −60.0` | 绘图下限，避免 `−inf` 撑破坐标轴 |
| `MSEQ_TAPS` / `MSEQ_STATE` / `MSEQ_SPACE` | m 序列最优配置与搜索空间 2286 |
| `ZC_U` / `ZC_SPACE` | ZC 最优根指数与搜索空间 126 |
| `RANDOM_SEED` / `RANDOM_SPACE` | 随机序列最优种子与搜索空间 5000 |

| 函数 | 签名 | 说明 |
| --- | --- | --- |
| `aperiodic_autocorr` | `aperiodic_autocorr(p) -> ndarray` | `R[m] = Σ_k conj(p[k])·p[k+m]`，用 `np.vdot` 保证共轭 |
| `to_db` | `to_db(R) -> ndarray` | 相对主峰的 dB 值，截断到 `FLOOR` |
| `seq_ones` / `seq_impulse` / `seq_chirp` / `seq_legendre` | `(n) -> ndarray` | 四种无自由参数的候选 |
| `seq_random` | `seq_random(n, seed) -> ndarray` | 随机 ±1 |
| `seq_mseq` | `seq_mseq(n, taps, state) -> ndarray` | 由反馈抽头与初态生成 m 序列，映射为 ±1 |
| `seq_zc` | `seq_zc(n, u) -> ndarray` | Zadoff-Chu |
| `choose_best` | `choose_best(rows) -> (dict, int)` | 按 PSLR 选优；排除无处理增益的单脉冲；并列时优先 `zc` |
| `export_config` | `export_config(winner) -> Path` | 写出协议配置，供 `transform.py` 读取 |
| `main` | `main() -> int` | 计算、排序、打印、导出、绘图 |

### 8.6 `transform.py`

| 函数 | 签名 | 说明 |
| --- | --- | --- |
| `seq_zc` | `seq_zc(n, u=ZC_U) -> ndarray` | 训练序列 |
| `bytes_to_bits` | `bytes_to_bits(raw) -> ndarray` | `np.unpackbits`，每字节 8 位、高位在前 |
| `bits_to_qpsk` | `bits_to_qpsk(bits) -> ndarray` | 每 2 bit 一个符号，`b0 → 实部`、`b1 → 虚部`，乘 `QPSK_SCALE = 1/√2` |
| `qpsk_to_bits` | `qpsk_to_bits(sym) -> ndarray` | 去归一化后按象限判决；与 `bits_to_qpsk` 严格互逆 |
| `bits_to_bytes` | `bits_to_bytes(bits) -> bytes` | `np.packbits` |
| `main` | `main() -> int` | 读配置 → 生成训练序列 → 组帧 → 存 `tx.npy` → 回写配置 |

`main` 流程：读取 `out/probe.json`（不存在则用默认 `ZC/127/1`）→ 读源文件字节 → 转比特 → QPSK 映射 → 前置训练序列 → `np.save` → 合并 `source_name / n_bytes / n_data_symbols / n_total_symbols` 回同一份配置。

### 8.7 `channel.py`

| 函数 | 签名 | 说明 |
| --- | --- | --- |
| `make_channel` | `make_channel(n_paths, rng) -> ndarray` | 抽头延迟线；首径 1，后续逐条乘 `U(0.3, 0.8)` 并附随机相位 |
| `add_awgn` | `add_awgn(y, snr_db, rng) -> (y+noise, noise, sigma, measured_db)` | 按 §6.2 生成复噪声，返回实测信噪比用于自检 |
| `main` | `main() -> int` | 卷积 → 加噪 → 前置零符号 → 存 `rx.npy` 与 `channel_truth.json` |

### 8.8 `restore.py`

接收机仅使用 `out/rx.npy` 与 `out/probe.json`。

| 函数 | 签名 | 说明 |
| --- | --- | --- |
| `find_frame_start` | `find_frame_start(rx, probe) -> (tau, c)` | 互相关并取峰值位置，同时返回相关序列供绘图 |
| `estimate_channel` | `estimate_channel(c, tau, n_taps, np_len) -> ndarray` | `ĥ[l] = c[τ+l] / Np` |
| `solve_wiener` | `solve_wiener(rx_probe, probe, m_taps, reg, delay) -> (w, mse)` | 构造 `X`、`d`，Tikhonov 增广后 `lstsq` 求解，返回 `conj(u)` 与训练 MSE |
| `search_delay` | `search_delay(rx_probe, probe, h_hat, m_taps, reg, noise_var) -> (delay, w, sinr, table)` | 遍历延迟，最大化合成响应的 SINR，返回实际峰位 |
| `lms_train` | `lms_train(rx_probe, probe, m_taps, mu, epochs, delay) -> (w, mse_hist)` | 逐符号 LMS，返回每轮 MSE |
| `equalize` | `equalize(rx, w) -> ndarray` | `np.convolve(rx, conj(w))` |
| `main` | `main() -> int` | 定时 → 估计 → 均衡 → 判决 → 写文件 → 写估计文件 |

`--no` 时跳过第 2、3 步（信道估计与均衡），直接对数据段判决；输出文件名追加 `_no`，估计文件写为 `channel_estimate_no.json`（仅含定时信息）。

估计文件与控制台输出一一对应：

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

`--no` 时仅保留 `Received signal`、`Protocol`、`Timing`、`Output` 四段。

### 8.9 `fix_wav_header.py`

WAV 的 44 字节头亦属载荷，误码会摧毁它（实测 11% 误码率下 44 字节中平均 21 字节出错），播放器将无法打开。

| 函数 | 签名 | 说明 |
| --- | --- | --- |
| `make_header` | `make_header(data_bytes, rate, channels, bits) -> bytes` | 生成标准 44 字节 PCM 头（RIFF / fmt / data） |
| `main` | `main() -> int` | 丢弃输入的前 `--data-offset` 字节，用参数重建头后拼接 |

合法性依据：容器格式是**公开约定**（16 位 PCM / 48 kHz / 立体声），接收端可自行重建，与“知道调制方式是 QPSK”属同类先验。**音频采样不修改一个字节**，故修复后的文件仍完整保留多径与噪声的影响——它只让文件能被播放器解析，不提供任何纠错。

### 8.10 `evaluate.py`

指标与绘图合一。不保存图片，结果以窗口显示；指标写入 `out/evaluate.json`，终端仅报告保存路径与弹窗清单。

| 函数 | 签名 | 说明 |
| --- | --- | --- |
| `bit_errors` | `bit_errors(ref, rec) -> (int, int)` | 逐比特比较，返回错误比特数与参与比较的比特数 |
| `byte_differences` | `byte_differences(ref, rec) -> int` | 不同字节数 |
| `first_difference` | `first_difference(ref, rec) -> int \| None` | 首个不同字节的下标 |
| `read_wav` | `read_wav(path) -> (ndarray \| None, int \| None)` | 16 位 PCM → 单声道浮点；非 WAV 返回 `(None, None)` |
| `audio_metrics` | `audio_metrics(x, y) -> dict` | 相关系数、归一化均方误差、重建信噪比、最大/均方根误差 |
| `_field` | `_field(t, *names)` | 不区分大小写地取字段 |
| `h_from_truth` | `h_from_truth(t) -> ndarray` | 由 `Amplitude`/`Phase`（兼容 `Magnitude`/`Phase`、`h_real`/`h_imag`）重建复数抽头 |
| `compare` | `compare(ref_path, rec_path) -> dict` | 汇总字节层与比特层，可能时附加音频层 |
| `stft_db` | `stft_db(x, n_fft=256, hop=128) -> ndarray` | 短时傅里叶变换，返回 dB 幅度谱 |
| `build_manifest` | `build_manifest(m, ref_path, rec_path, windows) -> dict` | 组织为可存档的评估清单 |
| `main` | `main() -> int` | 计算 → 弹窗 → 写清单 |

**三层指标**

| 层 | 字段 | 判读 |
| --- | --- | --- |
| 字节层 | `Different bytes`、`First difference` | 首个差异若落在 0~43 字节，说明容器头已毁、文件无法打开；若在数百字节之后，说明头完好、仅音频段有杂音 |
| 比特层 | `Erroneous bits`、`BER` | 链路最终性能 |
| 音频层 | `Correlation coefficient`、`Normalized MSE`、`Reconstruction SNR`、`Max absolute error`、`RMS error` | `Correlation coefficient` 衡量波形形状相似度；`Max absolute error` 接近 1.0 表示存在爆音 |

**评估清单**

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

**三张图**

| 窗口 | 内容 |
| --- | --- |
| Waveform fit | 局部波形、样本散点（`y = x` 参考线）、误差波形、分帧 RMS |
| Spectrum comparison | 原始 / 还原 / 差值 三张语谱图 |
| Signal level（需 `--rx`） | 互相关峰、真实 vs 估计信道、未均衡与均衡后星座图 |

---

## 9. 命令行参考

| 程序 | 参数 | 默认 | 说明 |
| --- | --- | --- | --- |
| `probe_m.py` | `--m` | 7 | LFSR 阶数，决定 `N = 2^m − 1` |
|  | `--top` | 10 | 打印前多少名 |
| `probe_zc.py` | `--n` | 127 | 序列长度 |
|  | `--top` | 10 | 同上 |
| `probe_random.py` | `--n` | 127 | 序列长度 |
|  | `--trials` | 1000 | 搜索的种子数 |
|  | `--base-seed` | 0 | 起始种子 |
|  | `--top` | 10 | 同上 |
| `probe_compare.py` | — | — | 无参数，配置以常量给出 |
| `transform.py` | `--file` | 必填 | 源文件路径 |
|  | `--np` | 127 | 训练序列长度（配置文件存在时以配置为准） |
|  | `--out` | `out/tx.npy` | 输出路径 |
| `channel.py` | `--tx` / `--out` | `out/tx.npy` / `out/rx.npy` | 输入 / 输出 |
|  | `--truth` | `out/channel_truth.json` | 真实参数输出 |
|  | `--snr` | 15.0 | 信噪比 dB |
|  | `--paths` | 3 | 径数 |
|  | `--delay` | 37 | 帧前插入的零符号数 |
|  | `--seed` | 0 | 随机种子（同时决定抽头与噪声） |
|  | `--no-truth` | 关 | 不写真实参数文件 |
| `restore.py` | `--rx` / `--meta` | `out/rx.npy` / `out/probe.json` | 输入 |
|  | `--out` | `out/recovered<ext>` | 输出路径 |
|  | `--l` | 8 | 信道估计抽头数（应 ≥ 真实径数） |
|  | `--m` | 16 | 均衡器阶数 |
|  | `--solver` | `wiener` | `wiener` 或 `lms` |
|  | `--reg` | 1e-3 | Tikhonov 正则化系数 |
|  | `--eq-delay` | 自动 | 均衡器固有延迟 |
|  | `--mu` / `--epochs` | 0.02 / 10 | LMS 步长与训练轮数 |
|  | `--no` | 关 | 跳过信道估计与均衡 |
| `fix_wav_header.py` | `--in` / `--out` | 必填 / `<in>_playable.wav` | 输入 / 输出 |
|  | `--rate` / `--channels` / `--bits` | 48000 / 2 / 16 | 头参数 |
|  | `--data-offset` | 44 | 音频数据起始偏移 |
| `evaluate.py` | `--original` / `--recovered` | 必填 | 对比文件 |
|  | `--rx` / `--meta` / `--truth` | — / `out/probe.json` / `out/channel_truth.json` | 信号层面绘图所需 |
|  | `--json` | `out/evaluate.json` | 评估清单路径 |

---

## 10. 数据产物

| 路径 | 类型 | 说明 |
| --- | --- | --- |
| `out/tx.npy` | `complex128` 一维数组 | 发送符号，长度 `Np + N_data` |
| `out/rx.npy` | `complex128` 一维数组 | 接收符号，长度 `delay + Np + N_data + L − 1` |
| `out/probe.json` | JSON | 协议参数（训练序列 + 帧长度） |
| `out/channel_truth.json` | JSON | 真实信道参数（仅评估用） |
| `out/channel_estimate.json` | JSON | 接收端估计结果 |
| `out/channel_estimate_no.json` | JSON | `--no` 时的估计结果（仅定时） |
| `out/evaluate.json` | JSON | 评估清单 |
| `out/recovered.wav` / `out/recovered_no.wav` | WAV | 还原文件 |

`.npy` 为 NumPy 二进制数组格式：128 字节头记录 `dtype`、`shape`、字节序，其后裸数据可直接映射为数组，读写几乎无解析开销。`complex128` 表示每个复数占 128 位（16 字节）。

---

## 11. 复杂度与规模

以 `N` 为帧长（符号数）、`Np` 为训练序列长度、`M` 为均衡器阶数：

| 环节 | 复杂度 | 说明 |
| --- | --- | --- |
| 组帧 | `O(N)` | 拼接 |
| 多径卷积 | `O(N·L)` | `np.convolve` |
| 加噪 | `O(N)` | 向量化 |
| 互相关（定时） | `O(N·Np)` | 实测 96 万符号约 0.03 s |
| 信道估计 | `O(Np·L)` | 除法 |
| Wiener 解 | `O(K·M² + M³)`，`K ≈ Np − M` | 每次延迟一次小规模 `lstsq` |
| 延迟搜索 | `O(M · 上式)` | 最多 `M` 次 |
| 均衡 | `O(N·M)` | 一次卷积 |
| 判决 | `O(N)` | 象限判断 |

典型规模：15 秒 / 48 kHz / 立体声 WAV → 11 528 000 数据符号 → `rx.npy` 约 176 MB；`transform + channel + restore` 全流程约 5 s（单核，纯 NumPy）。内存是主要限制，计算时间并非瓶颈。

---

## 12. 已知问题

| 问题 | 影响 | 处理 |
| --- | --- | --- |
| `probe_compare.py` 写出 `out/probe_config.json`，`transform.py` 读取 `out/probe.json` | 二者未接通，目前依赖默认值恰为 `ZC/127/1` | 将 `probe_compare.py` 的 `CONFIG_PATH` 改为 `out/probe.json` |
| `probe_compare.py` 在模块层 `import matplotlib` | 任何从它导入函数的程序会连带引入绘图依赖 | 从 `transform.py` 导入 `seq_zc` 即可 |
| 训练序列类型在 `transform.py` / `restore.py` 中硬编码为 ZC | 更换序列需改两处，易两端不一致 | 见 §8.5 模块化 |
| `--seed` 同时决定抽头与噪声 | 不同信噪比下噪声为同一实现按比例缩放，BER 曲线可能出现台阶 | 扫点时逐点更换种子，或多次实现取平均 |
| 单帧、静态信道 | 帧长超过信道相干时间时模型失效 | 分帧 + 帧间重新发送训练序列 |

---

## 13. 局限

1. **无同步算法**：仅用互相关定位，未实现载波频偏估计与定时跟踪。
2. **无纠错编码**：全部为裸比特，BER 即最终误码率。
3. **单载波**：未实现 OFDM 与频域均衡。
4. **符号级基带**：不涉及过采样、脉冲成形、匹配滤波。
5. **静态信道**：一帧内信道不变，未建模衰落与多普勒。
6. **纯软件**：未经真实线路、声卡或 SDR 验证。
7. **采样率与信道无关**：`48 kHz` 等参数仅决定载荷大小与可听带宽，与多径、噪声无物理对应。

---

## 14. 环境与复现

- Python 3.9+
- 依赖：`numpy`、`matplotlib`
- Windows 控制台默认 GBK，各脚本均调用 `ensure_utf8_console()` 将 stdout/stderr 重配置为 UTF-8
- 全部路径相对于工作目录，输出统一写入 `out/`，该目录需可写

### 复现顺序

```bash
# 0) 训练序列选型（仅需一次）
python probe_compare.py

# 1) 调制
python transform.py --file test_audio.wav

# 2) 信道
python channel.py

# 3) 还原
python restore.py                      # 均衡
python restore.py --no                 # 基线
python fix_wav_header.py --in out/recovered_no.wav

# 4) 评估
python evaluate.py --original test_audio.wav --recovered out/recovered.wav --rx out/rx.npy
```

### 附加实验

```bash
# 均衡必要性（同一接收信号，两种处理）
python restore.py --no --out out/noeq.wav
python fix_wav_header.py --in out/noeq.wav --out out/noeq_playable.wav

# 信噪比扫描
for snr in 20 25 30 35; do
  python channel.py --snr $snr --paths 8 --out out/rx_$snr.npy
  python restore.py --rx out/rx_$snr.npy --out out/rec_$snr.wav
  python evaluate.py --original test_audio.wav --recovered out/rec_$snr.wav --json out/eval_$snr.json
done

# 更换训练序列长度
python probe_m.py --m 8                # N = 255
python transform.py --file test_audio.wav --np 255
```

---

## 附录 A 一次完整运行记录

```
$ python transform.py --file test_audio.wav
Probe config  out/probe.json -> kind=zc, n=127, u=1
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
