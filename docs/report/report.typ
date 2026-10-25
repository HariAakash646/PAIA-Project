#set page(paper: "a4", margin: 1.9cm, numbering: "1")
#set text(font: "C059", size: 10pt)
#set par(justify: true, leading: 0.62em, spacing: 0.9em)
#set heading(numbering: "1.1.")
#show heading: it => block(above: 1.1em, below: 0.5em)[
  #set text(size: if it.level == 1 { 11.5pt } else { 10.5pt }, weight: "bold")
  #if it.numbering != none [#counter(heading).display(it.numbering) #h(0.45em)]#it.body
]
#show ref: it => {
  let target = it.element
  if target != none and target.func() == heading {
    link(it.target)[Section #numbering("1.1", ..counter(heading).at(it.target))]
  } else { it }
}
#set math.equation(numbering: "(1)")
#set figure(placement: auto)
#show table.cell.where(y: 0): strong
#show table: set par(justify: false)
#set table(stroke: (x, y) => (
  top: if y == 0 { 0.7pt } else if y == 1 { 0.4pt } else { 0pt },
  bottom: 0pt,
))
#show figure: set block(above: 1em, below: 1em)
#show figure.caption: set text(size: 9.5pt)
#show link: set text(fill: rgb("#0064E0"))
#show raw: set text(font: "Nimbus Mono PS", size: 9.6pt)
#show raw.where(block: false): box.with(
  fill: luma(242), inset: (x: 2.5pt), outset: (y: 2.5pt), radius: 2pt,
)
#show raw.where(block: true): block.with(
  width: 100%, fill: luma(245), inset: 8pt, radius: 3pt,
)

#let dec = $W_"dec"$
#let enc = $W_"enc"$

// Boxes and arrows for the forward-pass diagram. Pink boxes are B x n tensors that reach DRAM.
#let node(body, wide: false) = box(
  fill: if wide { rgb("#fbe3df") } else { luma(245) },
  stroke: 0.5pt + luma(150),
  inset: (x: 5pt, y: 4pt),
  radius: 2pt,
  text(size: 8.5pt, body),
)
#let next = $arrow.r$

#block(spacing: 0.7em)[#text(size: 16pt, weight: "bold")[Fused SAE Kernels]]
#block(spacing: 0.4em)[
  #text(size: 11pt)[Hari Aakash K #h(0.9em) Vedant Kulkarni #h(0.9em) Yajat Rangnekar]
]
#block(spacing: 1.4em)[#text(size: 10pt, fill: luma(80))[25 October 2026]]

#block(
  width: 100%,
  fill: luma(245),
  stroke: (left: 2pt + luma(185)),
  inset: (left: 12pt, right: 12pt, y: 10pt),
  spacing: 1.6em,
)[
  #set text(size: 9.5pt)
  *Abstract.* A top-k sparse autoencoder keeps only $k$ of its $n$ latents for each token,
  but a dense PyTorch training step computes and stores all $n$ of them. The work on zeros sets a
  limit of close to six times on the speedup of a sparse step. Three sparse operations are
  implemented here in PyTorch, Triton and CUDA, plugged into the training step of the `sae_lens`
  library, and checked against that library's dense step. A harness measures time, memory traffic,
  energy, GPU traces and the kernel time of each stage of the step. On an RTX 2080 Ti, the sparse
  step with the Triton operations is 1.19 to 3.12 times faster than the dense step and uses 1.30 to
  3.25 times less energy, and the published kernels of Gao et al. (2024) run within 19% of it. The
  dense step under `torch.compile` runs at most 6% faster than the plain dense step, and the
  sparse-tensor option of `sae_lens` fails in the backward pass. The `sparsify` library is 1.82 to
  3.62 times faster than the dense step, but with dead latents its loss skips part of the encoder
  gradient. The remaining time of the sparse step lies in the dense encoder product and the top-k
  selection, and with dead latents in the gradient accumulation, which are the targets of the
  planned fused kernels.
]

= Introduction <intro>

A language model represents more concepts than it has neurons. Each concept is a direction in the
space of the model's internal activations, and the directions overlap, so one neuron carries parts
of many concepts (#link("https://transformer-circuits.pub/2022/toy_model/index.html")[Elhage et al.,
2022]). A sparse autoencoder (SAE) recovers the separate directions. It is a two-layer network
trained on the activations of one layer of the model, and it learns a wide dictionary in which each
activation is the sum of a few dictionary entries. SAEs are trained in suites, one per layer and per
dictionary size. Gemma Scope trains SAEs on every layer and sub-layer of two Gemma 2 models, and its
authors name the cost of training such a suite as a limit on research outside industry
(#link("https://arxiv.org/abs/2408.05147")[Lieberum et al., 2024]). The total cost is the cost of
one training step multiplied by the number of steps and the number of SAEs.

A top-k SAE keeps only $k$ of its $n$ latents for each token, with $n$ in the tens of thousands and
$k$ near 32. A direct PyTorch implementation still builds all $n$ latents as a dense tensor, sets
the entries outside the top $k$ to zero, and runs dense matrix products on that tensor in the
forward and the backward pass. The multiplications by zero are wasted arithmetic, and the zeros
that move through GPU memory are wasted bandwidth. The encoder product cannot be made sparse,
because selecting the $k$ largest pre-activations requires all $n$ of them. Everything else can be
made sparse, because top-k passes gradient only to the $k$ selected latents. The cost model of
@cost puts the resulting limit on the speedup close to 6.

The code described here implements the three sparse operations that the step needs, in three
backends, and plugs them into the training step of `sae_lens`. The sparse step is checked against
the dense `sae_lens` step and measured against it for time, memory, energy and the sequence of GPU
kernels.

= Background <background>

== Sparse Autoencoders

At a chosen layer of a frozen language model, each token of the input text is an activation vector
$x in RR^d$, where $d$ is the model width. An SAE maps $x$ to $n$ latents, where $n$ is much larger
than $d$, and maps the latents back to an estimate $hat(x)$ of $x$. The encoder computes one
pre-activation per latent,
$ p = x enc + b_"enc", $ <encoder>
with $enc in RR^(d times n)$ and $b_"enc" in RR^n$. The decoder rebuilds the input from the latents
$z in RR^n$,
$ hat(x) = z dec + b_"dec" = sum_(i=1)^n z_i dec[i] + b_"dec", $ <decoder>
where $dec[i]$ is row $i$ of $dec in RR^(n times d)$. Each row is one dictionary entry, a direction
in the model's activation space. `sae_lens` subtracts $b_"dec"$ from the input before @encoder, so
$x$ in @encoder stands for that shifted input. Training minimizes the reconstruction error,
$ cal(L)_"mse" = norm(x - hat(x))_2^2, $ <mse>
averaged over a batch of $B$ tokens. The language model is not trained, so the training step is a
two-layer network applied to a stream of vectors, and every token is independent of every other
token.

The activation function that sets most latents to zero comes in four forms. The original form
applies a ReLU and adds a penalty on the sum of the latents to @mse, which lets the number of
nonzero latents vary per token. Top-k keeps the $k$ largest pre-activations of each token. BatchTopK
keeps the $B k$ largest pre-activations of the whole batch, so the count varies per token but is
fixed per batch. JumpReLU keeps every pre-activation above a learned threshold per latent, so the
count varies per token and per batch. The kernels here target top-k, where every tensor has the same
shape at every step.

== Top-k Selection

Let $S(x)$ be the set of the $k$ indices with the largest $p_i$. The top-k latents are
$ z_i = cases("ReLU"(p_i) & "if" i in S(x), 0 & "otherwise.") $ <topk>
Every token has at most $k$ nonzero latents, so @decoder needs only $k$ rows of $dec$ per token,
$ hat(x) = sum_(i in S(x)) z_i dec[i] + b_"dec". $ <sparse-decoder>

== AuxK Loss

A dead latent has not been among the top $k$ of any token for 1,000 training steps. It receives no
gradient from @mse, so it stays dead. The AuxK loss of #link("https://arxiv.org/abs/2406.04093")[Gao
et al. (2024)] gives dead latents a gradient. Let $cal(D)$ be the set of dead latents and
$e = x - hat(x)$ the reconstruction error. The AuxK loss takes the $k_"aux"$ dead latents with the
largest pre-activations, which form the set $S_"aux"$, and fits them to $e$,
$ hat(e) = sum_(i in S_"aux") p_i dec[i], quad k_"aux" = min(d slash 2, |cal(D)|), $
$ cal(L)_"aux" = norm(e - hat(e))_2^2. $
The training loss is
$ cal(L) = cal(L)_"mse" + alpha dot min(|cal(D)| / (d slash 2), 1) dot cal(L)_"aux", $ <loss>
where $alpha$ is a coefficient, 1 by default in `sae_lens`. The error $e$ is treated as a constant,
so the AuxK gradient flows only into the dead latents. With $d = 640$, the AuxK term selects up to
320 latents per token and runs the same operations as the main loss with $k = 320$.

== GPU Execution

_Kernels and launches._ A GPU program is a sequence of kernels, which are functions that run on the
GPU over many data elements in parallel. PyTorch issues at least one kernel launch per tensor
operation. The CPU chooses each kernel and places it in a queue that the GPU works through, and
each launch has a fixed CPU cost. When kernels are long, that cost overlaps with GPU work. When they
are short, the GPU empties the queue faster than the CPU fills it and then idles.

_Memory and the roofline._ A GPU holds weights and activations in a large main memory, called DRAM
here. A small, fast cache on the chip, the L2 cache, holds recently read data, and each
multiprocessor has a small shared memory that the threads of one block can read and write. A kernel
that does little arithmetic per byte it moves is memory-bound, and a large matrix product is
compute-bound. The operational intensity $I$ of a kernel is its floating-point operations per byte
moved to or from DRAM, and the roofline model bounds its performance by
$ P(I) = min(P_"max", beta I), $ <roofline>
where $P_"max"$ is the peak arithmetic rate and $beta$ the memory bandwidth. Kernels with $I$ below
the ridge point $P_"max" slash beta$ are memory-bound.

_Fusion._ Fusion replaces a chain of kernels with one kernel that computes the same result, so the
intermediate tensors are never written to DRAM and only one launch remains. Triton is a Python
language for writing such kernels, in which one function, called a program, computes one block of
the output, and a grid of programs covers the whole output.

_Automatic differentiation._ PyTorch records the operations of the forward pass and runs their
derivatives in reverse. Each tensor that the backward pass needs stays in DRAM until it runs, so a
dense latent tensor costs memory and bandwidth in both passes. A custom autograd function pairs a
forward computation with a hand-written backward computation, so it can keep only the $k$ selected
values.

_Scattered accumulation._ Two of the gradient computations add many small updates into scattered
rows of one large matrix. Atomic additions let every thread update any row without preparation, but
threads that update the same row wait for each other, and the order of the additions, and so the
last bits of the result, changes between runs. Sorting the updates by row and then summing each run
of equal rows gives the same result on every run, at the cost of the sort.

= Cost Model <cost>

== Cost of a Step

A training step runs six matrix products of the same size. The work is counted in units of
$U = d n$ multiplications per token, and $sigma = k slash n$ is the fraction of latents that are
active. A dense step computes all six products over every latent. A sparse step needs the full
encoder product, because top-k compares every pre-activation, but the other five products involve
only the $k$ selected latents.

#figure(
  table(
    columns: 4,
    align: (left, left, right, right),
    table.header[Pass][Product][Dense][Sparse],
    [Forward], [pre-activations $x enc$], [$1$], [$1$],
    [Forward], [reconstruction $z dec$], [$1$], [$sigma$],
    [Backward], [latent gradient $g dec^top$], [$1$], [$sigma$],
    [Backward], [decoder weight gradient $z^top g$], [$1$], [$sigma$],
    [Backward], [input gradient $h enc^top$], [$1$], [$sigma$],
    [Backward], [encoder weight gradient $x^top h$], [$1$], [$sigma$],
    [], [*Total*], [$bold(6)$], [$bold(1 + 5 sigma)$],
    table.hline(stroke: 0.7pt),
  ),
  caption: [Multiplications per token in one training step, in units of $U = d n$. Here $g$ is the
    gradient of the loss with respect to $hat(x)$, and $h$ is the gradient with respect to the
    selected pre-activations.],
) <cost-table>

The ratio of the two totals is the largest speedup a sparse step can reach,
$ S_"ideal" = 6 / (1 + 5 sigma). $ <ideal>
The limit is set by the encoder product and not by $k$, so lowering $k$ further gains little once it
is small. @shapes gives $S_"ideal"$ for the shapes used here.

== Dense Traffic

The dense step also writes or reads the $B times n$ latent tensor at least six times per step.

+ The encoder product writes the pre-activations.
+ The top-k operation reads them.
+ The masking step writes the latents with zeros outside the top $k$.
+ The decoder product reads those latents.
+ The decoder backward writes the latent gradient.
+ The encoder backward reads the latent gradient.

The encoder product does $2 B d n$ floating-point operations, and the six passes move $6 B n s$
bytes for $s$ bytes per value, so the operational intensity of the pair is
$ I = (2 B d n) / (6 B n s) = d / (3 s). $ <intensity>
The intensity depends only on the model width and the storage precision. Setting it equal to the
ridge point of @roofline gives the crossover width
$ d^* = 3 s dot P_"max" / beta, $ <crossover>
below which the dense step is memory-bound on a tensor that is almost all zeros. Neither the traffic
nor $d^*$ has been measured, because measuring them needs the hardware counters of @setup.

== Speedup Gap

The measured step time splits into
$ T_"step" = T_"enc" + T_"sel" + T_"sp" + T_"acc" + T_ell, $ <timing>
where $T_"enc"$ is the encoder product, $T_"sel"$ the top-k selection, $T_"sp"$ the five reduced
products, $T_"acc"$ the scattered accumulation into the two weight gradients, and $T_ell$ the launch
cost that GPU work does not hide. Four effects keep the measured speedup below @ideal. The selection
costs time, because top-k reads the same $B times n$ values the encoder product writes. The reduced
products are too narrow at $k = 32$ to use the GPU's matrix units, so they run as memory-bound
gathers. The two weight gradients each receive $B k$ updates, and in a trained SAE a few latents
fire far more often than the average, so the accumulation collides on those rows. The launch cost
takes a larger share once the arithmetic shrinks.

= Data <data>

One SAE is trained on the middle layer of each of the four base models in @shapes. With the layers
numbered from 0, these are layer 9 of Gemma 3 270M, layer 14 of Qwen3 0.6B, layer 13 of Gemma 3 1B
and layer 14 of Qwen3 1.7B. The text is
#link("https://huggingface.co/datasets/Salesforce/wikitext")[WikiText-103], a set of 28,475
Wikipedia articles that Wikipedia's editors rated as Good or Featured, with 103 million word tokens
in its training split (#link("https://arxiv.org/abs/1609.07843")[Merity et al., 2016]). The raw
version of the dataset is used, which keeps the original case and punctuation and does not replace
rare words with an unknown token, and its empty lines are removed. Each base model runs once over
1,048,576 tokens of the training split, and the activations of its middle layer are saved to disk
in 32-bit floats, so every implementation trains on the same activations and the base model does
not run during training. The evaluations during training run the base model on the validation
split, which training does not read. The benchmarks of @kernels and @step use random inputs in place
of model activations, so that the base model does not run during the measurements.

#figure(
  table(
    columns: 7,
    align: (left, left, right, right, right, right, right),
    table.header[Shape][Base model][$d$][$n$][$k$][$S_"ideal"$][Latent tensor],
    [`d640-n20k-k32`], [Gemma 3 270M], [640], [20,480], [32], [5.95], [320 MiB],
    [`d1024-n32k-k32`], [Qwen3 0.6B], [1024], [32,768], [32], [5.97], [512 MiB],
    [`d1152-n36k-k32`], [Gemma 3 1B], [1152], [36,864], [32], [5.97], [576 MiB],
    [`d2048-n32k-k64`], [Qwen3 1.7B], [2048], [32,768], [64], [5.94], [512 MiB],
    [`d640-n16k-k32`], [Gemma 3 270M], [640], [16,384], [32], [5.94], [256 MiB],
    [`d640-n16k-k64`], [Gemma 3 270M], [640], [16,384], [64], [5.89], [256 MiB],
    [`d640-n16k-k128`], [Gemma 3 270M], [640], [16,384], [128], [5.77], [256 MiB],
    [`d640-n64k-k64`], [Gemma 3 270M], [640], [65,536], [64], [5.97], [1,024 MiB],
    table.hline(stroke: 0.7pt),
  ),
  caption: [The four target configurations, one per base model width, and the four development
    shapes. Each name gives $d$, $n$ in units of 1024, and $k$. The latent tensor is the dense
    $B times n$ tensor at $B = 4096$ in 32-bit floats. The kernel benchmark uses the development
    shapes and `d640-n16k-k320`, which has the $k = 320$ of the AuxK term, and the step benchmarks
    use all eight.],
) <shapes>

= Setup <setup>

== Measurement

All measurements run on one RTX 2080 Ti, with a peak DRAM bandwidth of 616 GB/s and a 5.5 MiB L2
cache, and every result file records the GPU, the driver and the library versions listed in
@platform. Work on the GPU is timed with CUDA events, which are timestamps the GPU records itself.
Each measurement runs the work 3 times untimed and 10 times timed, and reports the median, the
interquartile range and the coefficient of variation, which is the standard deviation divided by the
mean. A measurement meets the protocol when its coefficient of variation is at most 3% for time and
at most 5% for energy.

_Memory traffic._ `sparse_decode` does little arithmetic per byte, so its speed depends on the bytes
it moves between DRAM and the chip. Timing alone cannot count those bytes, because the L2 cache
serves repeated reads of the same weight row, so two estimates are reported. With $s$ bytes per
index and $U$ distinct selected rows,
$ Q_"eff" = 4 B k d + B k (s + 4) + 4 B d, quad Q_"min" = 4 U d + B k (s + 4) + 4 B d. $
$Q_"eff"$ counts every selected row as read from DRAM, and $Q_"min"$ counts each distinct row once.
The bandwidths are $Q slash t$ for the median time $t$, and the bytes that reach DRAM lie between
$Q_"min"$ and $Q_"eff"$. Nsight Compute, NVIDIA's kernel profiler, can count those bytes from the
GPU's hardware counters, together with the L2 hit rate and the occupancy, which is the share of the
GPU's thread slots in use. The counters need a permission that the cluster does not grant, so these
counts are not available yet.

_Energy._ Energy is read from NVML, the library behind `nvidia-smi`. GPUs of the Volta generation
and newer keep a counter of the energy used since the driver loaded, which is read before and after
the work. Older GPUs report only their power draw $P$, which is read every 0.1 s and integrated,
$ E approx sum_m (t_(m+1) - t_m) (P_m + P_(m+1)) / 2. $
One kernel call is too short to measure alone, so the work repeats for about one second, and the
energy is divided by the number of calls $N$. Each measurement takes the median of three such
windows. The dynamic energy is the part above the energy of the idle GPU over the same time,
$ E_"dyn" = E / N - P_"idle" t. $

_Traces._ Nsight Systems, NVIDIA's timeline profiler, records every kernel and memory operation on
the GPU with its start time and duration. From 10 recorded training steps, the number of kernel
launches per step, the busy time, which is the sum of all durations, and the span, from the first
start to the last end, are computed, with
$ "idle fraction" = 1 - "busy" / "span". $
The idle time includes the gaps between kernels while the CPU launches the next one.

== Baselines

@baselines lists the systems that the planned kernels are compared against, with the same weights,
precision, data order, seeds, optimizer and hyperparameters. B0 to B4 and B7 have been measured. B1
runs in the `max-autotune` mode of `torch.compile`, which times several kernels for each matrix
product and keeps the fastest, and which records each step as CUDA graphs, so that a step replays
its kernels with one launch. B7 stores the top-k activations as a sparse tensor and decodes them with
`torch.sparse.mm`. Its backward pass calls `view` on a sparse tensor, which has no CUDA kernel in
PyTorch 2.14, so B7 cannot train on the GPU. The `triton` backend implements the three general
operations of @kernels and not the fused design of B6.

B2 runs the Triton kernels that #link("https://github.com/openai/sparse_autoencoder")[Gao et al.
(2024)] released, unchanged, as a backend of the sparse step of @step. Their own training script
computes the encoder product densely, selects with `torch.topk` and runs the decoder and both weight
gradients with the kernels, which is the structure of the sparse step, so B2 differs from the
`triton` backend only in the kernels. B3 is the training step of
#link("https://github.com/EleutherAI/sparsify")[EleutherAI's `sparsify`] library at version 1.3.3,
unchanged. Its encoder is one autograd function that computes the dense product, the ReLU and
`torch.topk`, and whose backward pass works on the $k$ selected latents with `embedding_bag` and
`index_add_`. Its decoder is a Triton embedding bag whose backward pass groups the updates by latent
before it adds them. The B3 step computes the fraction of variance unexplained in place of
@mse and the AuxK loss with $alpha = 1$, followed by the same gradient clipping and Adam update as
the other steps. `sparsify` runs its forward pass under a bfloat16 autocast on every GPU that
PyTorch reports as supporting bfloat16, and B3 bypasses the autocast so that it runs in 32-bit floats
like the other steps.

#figure(
  table(
    columns: (17%, 50%, 23%),
    align: (left, left, left),
    table.header[System][Description][Implemented],
    [B0 dense], [the top-k SAE of `sae_lens` with a dense latent tensor and automatic
      differentiation], [yes, as `dense`],
    [B1 compiled], [B0 under `torch.compile` with CUDA graphs], [yes, as `compiled`],
    [B2 published], [the sparse decoder kernels of Gao et al. (2024), with a dense encoder and a
      separate selection], [yes, as `openai`],
    [B3 library], [the training step of EleutherAI's `sparsify` library], [yes, as `sparsify`],
    [B4 gather], [the same sparse math in plain PyTorch with gathers and `index_add_`],
      [yes, as `torch`, eager only],
    [B5 Prof-K], [a dense encoder product followed by a sampled-threshold selection], [no],
    [B6 Triton], [the fused encoder and the decoder backward written in Triton],
      [partly, as `triton`],
    [B7 sparse library], [`sae_lens` with `use_sparse_activations`, which decodes with
      `torch.sparse.mm`], [yes, as `torchsparse`, fails in the backward pass],
    table.hline(stroke: 0.7pt),
  ),
  caption: [Baselines.],
) <baselines>

= Kernels <kernels>

== Method

All products of @cost-table except the first reduce to three operations. Each operation takes the
selected indices $i in {1, dots, n}^(B times k)$, where $i_(t j)$ is the $j$-th selected latent of
token $t$, and a weight matrix $W$ with one row per latent and $d$ columns. `sparse_decode` sums the
selected rows of each token, scaled by values $v in RR^(B times k)$,
$ y_t = sum_(j=1)^k v_(t j) W[i_(t j)]. $ <op-decode>
`sparse_dot` takes the dot product of each token's input row with each of its selected rows,
$ o_(t j) = ⟨ x_t, W[i_(t j)] ⟩. $ <op-dot>
`scatter_add` adds each token's input row into every row it selected, scaled by its values,
$ G[r] = sum_((t, j) : i_(t j) = r) v_(t j) x_t. $ <op-scatter>
Each operation costs $B k d$ multiplications, which is $sigma$ in the units of @cost-table. Each has
up to four implementations, called backends.

_Gather backend._ The gather backend, `torch`, is plain PyTorch. It gathers the selected rows into a
tensor $W[i]$ of shape $B times k times d$ and computes `sparse_decode` and `sparse_dot` as batched
matrix products on it. `scatter_add` builds all $B k$ scaled rows $v_(t j) x_t$ and adds them into a
zero matrix with `index_add_`. The gathered tensor holds 671 MB at $B = 4096$, $k = 64$ and
$d = 640$, so this backend is the gather baseline B4 and is not used for training.

_OpenAI backend._ The `openai` backend calls the kernels of B2. Its `sparse_decode` runs one program
per token, which loads all $d$ columns of one selected row at a time, padded to the next power of two,
and skips rows whose value is zero. Its `sparse_dot` computes the product of the inputs with the
transposed weight matrix at the selected columns only. Its `scatter_add` first sorts the $B k$ selections by latent with `torch.sort`. Each program
then takes 128 consecutive selections and adds each run of equal latents into the output with one
atomic row addition. The kernels take only 64-bit indices. For more than 512 selected latents per
token, `sparse_dot` computes the full dense product and gathers the selected entries from it.

_Triton backend._ Each Triton kernel runs one program per token and works in blocks of 16 selected
latents and 128 columns. Every load is masked, so the parts of a block past the end of $k$ or $d$
read zeros and add nothing, and row numbers are converted to 64-bit integers before they are
multiplied by $d$, so the addresses cannot overflow. In `sparse_decode`, a program owns 128 columns
of one token's output and keeps 128 running sums. Each loop step loads 16 indices, 16 values and the
$16 times 128$ block of the selected rows, scales each row by its value, and adds the block's
columns into the sums. Each program writes only its own outputs, so the kernel needs no atomic
additions and two runs give the same bits. In `sparse_dot`, a program owns 16 selected latents of
one token, and each loop step adds the products of 128 input entries with the $16 times 128$ block
into 16 running dot products. In `scatter_add`, a program loads 128 entries of one token's input row
once, and each loop step adds the scaled $16 times 128$ block into the 16 selected rows of the output
with atomic additions, because two tokens can select the same row.

_CUDA backend._ The CUDA backend implements the three operations in CUDA C++, compiled the first
time one of them is called. In `sparse_decode`, the grid has one row of blocks per token and enough
blocks across to cover $d$, with 128 threads per block, and each thread computes one output element. Neighbouring threads read
neighbouring columns of the same weight row, so the 128 loads of one loop step fall in one 512-byte
stretch of DRAM, which the GPU reads in a few wide transactions. All threads of a block need the
same indices and values, so the block copies them into shared memory 128 entries at a time. Each
thread copies one entry, the block waits at a barrier until the copy is complete, every thread then
reads the entries from shared memory, and the block waits again before the next copy. Threads whose
column lies past $d$ still copy and wait, but they do not compute.

In `sparse_dot`, one warp of 32 threads computes each output element. The lanes of the warp walk
the $d$ columns together, so neighbouring lanes read neighbouring columns of the input row and of
the weight row, and a warp shuffle, which passes registers between the lanes of a warp, adds the 32
partial sums. A block holds 4 warps, which take 4 consecutive selected latents of one token and so
read the same input row. `scatter_add` groups the $B k$ selections by latent before it adds them,
in place of atomic additions. A radix sort from CUB, NVIDIA's CUDA library of parallel primitives,
orders the selections by latent, and a binary search finds where the run of each latent starts. The
grid then has one row of blocks per latent and enough blocks across to cover $d$. Each thread sums
the scaled input entries of its latent's selections in one column and writes that output element
once. The sort is stable, so the selections of a latent are added in the same order on every run.
In all three CUDA kernels no two threads write the same output, so each result is the same on every
run. Triton needs a GPU of the Volta generation or newer, so only the gather and CUDA backends run
on the GTX 1080 Ti.

_Tests._ Every kernel output is compared with the same computation in 64-bit floats. A 32-bit
`sparse_decode` adds $k$ products, and whatever the order of the additions, rounding keeps its
result within
$ |hat(y) - y| <= (k + 1) u sum_(j=1)^k |v_j w_j|, quad u = 2^(-24), $ <bound>
of the exact sum, where $u$ is the rounding unit of 32-bit floats. The bound of `sparse_dot` has $d$
in place of $k$, because each of its outputs sums $d$ products, and the bound of row $r$ of
`scatter_add` has the number of selections of $r$ in place of $k$. A kernel that drops or repeats a
term lies far outside this bound. The tests check `sparse_decode` and `scatter_add` on every
backend, and `sparse_dot` on the CUDA backend, on shapes that include empty inputs, the
$k_"aux" = 320$ of the AuxK term and sizes that are not multiples of the block size, with 32-bit
and 64-bit indices. They also check that repeated indices are summed, that `scatter_add` is correct
when every token selects the same row, that the OpenAI, Triton and CUDA `sparse_decode` and the
CUDA `sparse_dot` and `scatter_add` give the same bits on every run, and that the CUDA kernels
reject invalid inputs.

== Results

#figure(
  image("../figures/kernel_time.pdf", width: 100%),
  caption: [Median time of one `sparse_decode` call, on a log scale. The whiskers mark the
    interquartile range.],
) <fig-kernel-time>

#figure(
  image("../figures/kernel_bandwidth.pdf", width: 100%),
  caption: [Effective bandwidth $Q_"eff" slash t$ of `sparse_decode`. The black marks are the
    compulsory bandwidth $Q_"min" slash t$, and the dashed line is the DRAM peak.],
) <fig-bandwidth>

#figure(
  image("../figures/kernel_energy.pdf", width: 100%),
  caption: [Energy of one `sparse_decode` call.],
) <fig-kernel-energy>

The times of `sparse_decode` can be seen in @fig-kernel-time. The three GPU backends are faster than
the gather backend on every shape, because the gather backend writes the gathered
$B times k times d$ tensor to DRAM and reads it back, while the other three accumulate each selected
row as they load it. The `triton` kernel is the fastest on every shape except `d640-n64k-k64`, where
the OpenAI kernel is the fastest. The CUDA kernel is slower than
both Triton kernels on every shape. The CUDA and `triton` kernels differ in how much one loop step
loads, one element per thread in CUDA against a $16 times 128$ block per program in Triton, which is
an untested explanation for the difference.

The benchmark draws the values as standard normal samples after a ReLU, so about half of them are
zero. The OpenAI kernel skips the rows whose value is zero and loads about half of the rows that the
other kernels load. It is 3% to 28% slower than the `triton` kernel on the four 16k shapes, and it
takes 0.61 times the time of the `triton` kernel at `d640-n64k-k64`. The selected values
of a trained SAE are almost all positive, so on them the OpenAI kernel would load every row, and its
times here are a lower bound. Its times on such values were not measured.

The bandwidths can be seen in @fig-bandwidth. On the 16k shapes the `triton` bars exceed the DRAM
peak, so a large share of the weight rows comes from the L2 cache. An untested explanation is the
order of the Triton programs. The grid runs every token on one block of 128 columns before it moves
to the next block, and that block of the 16k-row weight matrix holds 8 MiB, close to the size of the
L2 cache, so a row that a later token selects is often still cached. For the 64k-row matrix the
block holds 32 MiB, and the `triton` bar falls to 640 GB/s, 4% above the peak. The OpenAI bars also count every
selected row, although the kernel loads only about half of them, so they overstate its bandwidth by
about a factor of two. The compulsory marks lie far below the peak, and only the counts of Nsight
Compute would place the DRAM traffic between the two.

The energy per call can be seen in @fig-kernel-energy. On every shape, the four backends have the
same order by energy as by time.

= Training Step <step>

== Method

`SparseTopKTrainingSAE` is the top-k SAE of
#link("https://github.com/decoderesearch/SAELens")[`sae_lens`] with its training step moved onto a
backend. It has the same weights and file format, so a trained SAE loads as a normal `sae_lens` SAE.
@mapping lists every quantity of the step, the operation that computes it, and the function that
calls it. The encoder weights enter the operations as $enc^top$, because the operations read one
row per latent and `sae_lens` stores $enc$ with one column per latent. The gradient $h$ is the
latent gradient after the ReLU, $h_(t j) = (partial cal(L) slash partial v_(t j)) dot
bold(1)[v_(t j) > 0]$.

#figure(
  table(
    columns: (19%, 37%, 17%, 22%),
    align: (left, left, left, left),
    table.header[Quantity][Formula][Operation][Called from],
    [pre-activations], [$p = x enc + b_"enc"$], [dense product, `topk`], [`training_forward_pass`],
    [selected values], [$v_(t j) = ⟨ x_t, enc^top [i_(t j)] ⟩ + b_"enc" [i_(t j)]$], [`sparse_dot`],
      [`SparseEncode.forward`],
    [reconstruction], [$hat(x)_t = sum_j v_(t j) dec[i_(t j)] + b_"dec"$], [`sparse_decode`],
      [`SparseDecode.forward`],
    [latent gradient], [$partial cal(L) slash partial v_(t j) = ⟨ g_t, dec[i_(t j)] ⟩$],
      [`sparse_dot`], [`SparseDecode.backward`],
    [decoder weight gradient], [$partial cal(L) slash partial dec[r] = sum_(i_(t j) = r) v_(t j) g_t$],
      [`scatter_add`], [`SparseDecode.backward`],
    [input gradient], [$partial cal(L) slash partial x_t = sum_j h_(t j) enc^top [i_(t j)]$],
      [`sparse_decode`], [`SparseEncode.backward`],
    [encoder weight gradient], [$partial cal(L) slash partial enc^top [r] = sum_(i_(t j) = r) h_(t j) x_t$],
      [`scatter_add`], [`SparseEncode.backward`],
    [encoder bias gradient], [$partial cal(L) slash partial b_"enc" [r] = sum_(i_(t j) = r) h_(t j)$],
      [`index_add_`], [`SparseEncode.backward`],
    table.hline(stroke: 0.7pt),
  ),
  caption: [The quantities of one training step and the operations that compute them.],
) <mapping>

The step first computes the pre-activations of @encoder with a dense matrix product, without
gradient tracking, and selects the indices with `torch.topk`. `SparseEncode` then recomputes the
selected pre-activations with `sparse_dot`, so that gradients can flow through them, and the ReLU is
applied. `SparseDecode` computes @sparse-decoder with `sparse_decode`. In the backward pass, PyTorch
calls the two backward functions in reverse order. The input gradient is needed although the
language model is not trained, because $x$ is the input minus $b_"dec"$, so the gradient of
$b_"dec"$ flows through it. The AuxK loss selects the dead latents from the same dense
pre-activations and runs both functions again with $S_"aux"$.

#figure(
  grid(
    columns: (auto, auto),
    column-gutter: 8pt,
    row-gutter: 10pt,
    align: (right + horizon, left + horizon),
    text(size: 8.5pt, style: "italic")[dense],
    [#node[$x$] #next #node[encoder product] #next #node(wide: true)[$p$, $B times n$] #next
      #node[top-k] #next #node(wide: true)[$z$, $B times n$] #next #node[decoder product] #next
      #node[$hat(x)$]],
    text(size: 8.5pt, style: "italic")[current],
    [#node[$x$] #next #node[encoder product] #next #node(wide: true)[$p$, $B times n$] #next
      #node[top-k, `sparse_dot`] #next #node[$v$, $B times k$] #next #node[`sparse_decode`] #next
      #node[$hat(x)$]],
    text(size: 8.5pt, style: "italic")[planned],
    [#node[$x$] #next #node[fused encoder and top-k] #next #node[$v$, $B times k$] #next
      #node[sparse decoder] #next #node[$hat(x)$]],
  ),
  kind: image,
  caption: [Forward pass of the dense step, the current sparse step and the planned step. Pink
    boxes are $B times n$ tensors written to DRAM. The current step also writes $z$ for the latent
    statistics of `sae_lens`.],
) <fig-forward>

The forward passes of the three steps are compared in @fig-forward. The current step keeps no
$B times n$ tensor for the backward pass, but it still creates two in the forward pass. The first
is the dense pre-activation tensor $p$, which top-k selects from. The second is the dense latent
tensor $z$, which `sae_lens` reads after the step to count the active and dead latents. With dead
latents present, the AuxK loss also writes a copy of $p$ with the live latents masked out and
selects from it. The step copies $enc$ into $enc^top$ once per step, and it costs $1 + 6 sigma$ in
the units of @cost-table, because the selected values are recomputed with one more `sparse_dot`.

_Check against `sae_lens`._ A sparse SAE and a `sae_lens` SAE with the same weights each run one step
on the same inputs, and the losses and gradients are compared. For each parameter, the largest
difference between the two gradients, divided by the largest gradient entry, must be below
$10^(-4)$. Matrix products run in full 32-bit precision during the check, because the reduced TF32
precision can change which latents top-k selects. The check runs with and without dead latents, so
it covers the AuxK loss, and it passes for the gather, OpenAI and Triton backends. A training run
with a sparse backend starts only after this check passes. B3 is not part of this check, because its
loss is the fraction of variance unexplained and not @mse.

== Results

#figure(
  image("../figures/step_speedup.pdf", width: 100%),
  caption: [Speedup over the dense `sae_lens` step. The black line in each group is $S_"ideal"$. The
    compiled step ran out of memory at `d640-n64k-k64`, and the gather step with AuxK on the three
    largest target configurations, so their bars are missing. The `torchsparse` step fails on every
    shape.],
) <fig-speedup>

#figure(
  image("../figures/step_energy.pdf", width: 100%),
  caption: [Energy of one training step.],
) <fig-step-energy>

#figure(
  table(
    columns: 6,
    align: (left, right, left, right, right, left),
    table.header[Shape][Dead][Step][Launches][Busy ms][Largest kernel],
    [`d640-n16k-k32`], [0], [dense], [104], [57.5], [dense matrix product],
    [`d640-n16k-k32`], [0], [compiled], [87], [59.1], [dense matrix product],
    [`d640-n16k-k32`], [0], [sparsify], [95], [22.6], [dense matrix product],
    [`d640-n16k-k32`], [0], [openai], [158], [23.8], [dense matrix product],
    [`d640-n16k-k32`], [0], [triton], [122], [23.8], [dense matrix product],
    [`d640-n16k-k32`], [0.3], [dense], [163], [90.4], [dense matrix product],
    [`d640-n16k-k32`], [0.3], [compiled], [120], [89.4], [dense matrix product],
    [`d640-n16k-k32`], [0.3], [sparsify], [146], [34.4], [dense matrix product],
    [`d640-n16k-k32`], [0.3], [openai], [274], [55.3], [OpenAI `scatter_add`],
    [`d640-n16k-k32`], [0.3], [triton], [202], [53.5], [`scatter_add`],
    [`d2048-n32k-k64`], [0], [dense], [149], [308.9], [dense matrix product],
    [`d2048-n32k-k64`], [0], [compiled], [139], [304.3], [dense matrix product],
    [`d2048-n32k-k64`], [0], [sparsify], [140], [103.5], [dense matrix product],
    [`d2048-n32k-k64`], [0], [openai], [203], [110.4], [dense matrix product],
    [`d2048-n32k-k64`], [0], [triton], [167], [115.2], [dense matrix product],
    [`d2048-n32k-k64`], [0.3], [dense], [208], [463.5], [dense matrix product],
    [`d2048-n32k-k64`], [0.3], [compiled], [168], [453.3], [dense matrix product],
    [`d2048-n32k-k64`], [0.3], [sparsify], [191], [184.0], [`sparsify` decoder backward],
    [`d2048-n32k-k64`], [0.3], [openai], [319], [421.5], [OpenAI `scatter_add`],
    [`d2048-n32k-k64`], [0.3], [triton], [247], [389.2], [`scatter_add`],
    table.hline(stroke: 0.7pt),
  ),
  caption: [Nsight Systems traces, per training step, for the smallest development shape and the
    largest target configuration. The launches of the compiled step include the kernels that its
    CUDA graphs replay.],
) <traces>

#figure(
  {
  set text(size: 8.5pt)
  show raw: set text(size: 8pt)
  table(
    columns: (19%, 6%, 8%, 9%, 8%, 10%, 8%, 12%, 10%, 8%),
    align: (left, right, left, right, right, right, right, right, right, right),
    table.header[Shape][Dead][Step][Encoder][Top-k][Other products][Sparse][Elementwise][Optimizer][Total],
    [`d640-n16k-k32`], [0], [dense], [6.6], [3.3], [32.9], [0.0], [12.4], [4.9], [58.7],
    [`d640-n16k-k32`], [0], [sparsify], [6.3], [3.3], [0.0], [3.8], [2.9], [3.6], [19.9],
    [`d640-n16k-k32`], [0], [triton], [6.1], [3.2], [0.0], [3.6], [4.7], [3.5], [21.1],
    [`d640-n16k-k32`], [0.3], [dense], [6.3], [7.0], [51.1], [0.0], [23.1], [3.5], [90.9],
    [`d640-n16k-k32`], [0.3], [sparsify], [6.3], [7.0], [0.0], [8.4], [5.8], [3.5], [31.1],
    [`d640-n16k-k32`], [0.3], [triton], [6.1], [6.8], [0.0], [24.6], [9.9], [3.5], [50.8],
    [`d2048-n32k-k64`], [0], [dense], [42.5], [7.1], [217.3], [0.0], [31.6], [21.8], [320.3],
    [`d2048-n32k-k64`], [0], [sparsify], [40.6], [7.3], [0.0], [25.9], [10.4], [21.8], [106.0],
    [`d2048-n32k-k64`], [0], [triton], [42.1], [7.2], [0.0], [29.8], [17.4], [21.7], [118.2],
    [`d2048-n32k-k64`], [0.3], [dense], [42.8], [14.7], [345.0], [0.0], [58.4], [21.7], [482.6],
    [`d2048-n32k-k64`], [0.3], [sparsify], [39.8], [15.9], [0.0], [93.9], [17.3], [21.8], [188.5],
    [`d2048-n32k-k64`], [0.3], [triton], [40.4], [16.2], [0.0], [293.3], [32.6], [21.8], [404.3],
    table.hline(stroke: 0.7pt),
  )
  },
  caption: [GPU kernel time per training step in milliseconds, by stage. The other products are the
    five dense products of @cost-table after the encoder product. The sparse operations are the
    kernels that work on the selected latents. The optimizer column includes the gradient
    clipping.],
) <stages>

The speedups can be seen in @fig-speedup. Without dead latents, the `triton` step is 1.92 to 3.12
times faster than the dense step, which is 0.33 to 0.52 of $S_"ideal"$. With AuxK it is 1.19 to
2.58 times faster, because the AuxK term runs the sparse operations again with $k_"aux" = d slash
2$. The OpenAI step takes 0.96 to 1.19 times the time of the `triton` step. With AuxK at
`d1152-n36k-k32` and `d2048-n32k-k64`, $k_"aux"$ exceeds 512, and the OpenAI `sparse_dot` then
computes the full dense product and gathers from it. The gather step is slower than the dense step
with AuxK on four shapes, because the AuxK term gathers a $B times k_"aux" times d$ tensor, which
takes 8.6 GB at `d1024-n32k-k32`. It runs out of memory with AuxK on the three largest target
configurations.

The `sparsify` step is the fastest step with AuxK on every shape, at 2.08 to 3.62 times the dense
step. Its AuxK loss selects from the pre-activations that its encoder returns, and the encoder's
backward pass discards the gradient of those pre-activations, so the AuxK loss trains only the
decoder rows of the dead latents. The `sae_lens` step and the sparse step also run the encoder
backward for the $k_"aux"$ selected dead latents. With AuxK, the `sparsify` step therefore does less
work than the other steps, and its speedup is not comparable with theirs. Without dead latents, the
`sparsify` step is faster than the `triton` step on the five shapes with the most latents and up to
9% slower on the three 16k shapes. On the larger shapes, @stages places most of its lead in the
elementwise kernels, where the `triton` step still writes the dense latent tensor $z$ of
@fig-forward and the `sparsify` step does not.

The compiled step runs at 0.96 to 1.06 times the speed of the dense step on every shape where it
fits in memory. @traces shows that compilation fuses enough small operations to cut the launches
per step without AuxK from 104 to 87 at `d640-n16k-k32`, but the largest kernel of the compiled
step is the same dense matrix product from the cuBLAS library as in the dense step. Fusing the
operations around the matrix products therefore changes the step time little, because the products
and the selection take most of it. The compiled step reports a lower peak memory than the dense
step, but it runs out of memory at `d640-n64k-k64`, where the dense step fits, so the allocator's
peak does not include the memory that its CUDA graphs and its autotuning hold.

The `triton` step has 0.39 to 0.73 times the peak memory of the dense step, because it keeps no
$B times n$ tensor for the backward pass. The ratio grows with $d$, because the weights, their
gradients and the two Adam moments take $32 d n$ bytes in both steps, which is 2 GiB at
`d2048-n32k-k64`, while the tensors that the sparse step removes grow with $B n$. The peak memory of
the `sparsify` step grows with $k$, because its encoder backward builds all $B k$ scaled input rows
before it adds them with `index_add_`, which takes 1.25 GiB at `d640-n16k-k128`. The energy per step
can be seen in @fig-step-energy. It falls with the time, and 74% to 78% of each step measurement
lies above the idle power.

@stages places the kernel time of the `triton` step in the terms of @timing. Without AuxK, the
encoder product and the selection take 31% to 48% of it on every shape, and the sparse operations
11% to 40%. With AuxK, the sparse operations take 29% to 73%, and `scatter_add` is the largest
sparse kernel on every shape. At `d2048-n32k-k64` with AuxK it takes 193 ms of the 404 ms. The GPU
is idle for at most 4.0% of a `triton` step, so the launch cost $T_ell$ is small at these shapes.
The planned fused encoder targets $T_"enc"$ and $T_"sel"$, and the planned accumulation strategies
target `scatter_add`, which is $T_"acc"$.

= Findings and Next Steps <next>

== Findings

The sparse step with the gather, OpenAI and Triton backends matches the dense `sae_lens` step to
the gradient bound of @step. With the OpenAI or Triton backend, it is faster and uses less energy
than both the dense and the compiled step on every shape, and it has a lower peak memory than the
dense step. The OpenAI and Triton kernels give step times within 19% of each other. Compilation
speeds up the dense step by at most 6%, and the sparse-tensor option of `sae_lens` cannot train on
the GPU. The `sparsify` step is the fastest step on most shapes, and with dead latents it skips the
encoder half of the AuxK gradient. Of the 111 completed measurements, 102 meet the time limit of
@setup, with the largest variation at 6.7% for the OpenAI `sparse_decode` on `d640-n16k-k32`, and 66
meet the energy limit, with the largest at 7.6% for the `sparsify` step on `d640-n64k-k64` with dead
latents.

== Limitations

The kernel benchmark draws the indices uniformly at random, and the step benchmark selects latents
with an untrained SAE. A trained SAE fires a few latents far more often than the rest, which would
raise the cache reuse of `sparse_decode` and the number of atomic additions to the same row in
the Triton `scatter_add`, so the kernel times hold for uniform indices only. Each energy measurement takes the
median of three windows of one second each, and 45 measurements vary by more than the 5% limit. The
energy code does not record the GPU's temperature or throttling state, so a throttled run cannot be
detected. All benchmarks ran on one RTX 2080 Ti node. Two runs of the kernel benchmark on that
node, one after the other, agree within 5% on 19 of the 20 measurements. Three earlier runs on two
other nodes measured the OpenAI `sparse_decode` on `d640-n64k-k64` at 0.64 ms, 0.64 ms and
1.05 ms, so a single run does not separate kernels whose times lie close together. An earlier run of
the step benchmark on a second node agrees with the reported run within 5% on 44 of the 45
measurements that both runs contain. An earlier run on a third node agrees within 5% on 54 of 91,
and its dense step at `d1152-n36k-k32` with dead latents takes 1.18 times as long as in the reported
run. The memory traffic is a range and not a measurement. All results come from one GPU model, so none covers the GTX 1080 Ti.
No SAE has been trained with any of the steps, so the quality of a trained SAE, such as its fraction
of variance explained, its number of dead latents and the increase in the loss of the base model,
has not been measured.

== Next Steps

The current step leaves the encoder product, the top-k selection and the two dense tensors of
@step in PyTorch, and runs each sparse product as a separate launch. Four CUDA kernels are planned
in their place, and @planned lists the current calls each one replaces. They are written in CUDA
because Triton does not run on the GTX 1080 Ti, because the fused encoder selects from values held
in registers, which needs unrolled comparisons that Triton does not express, and because the sorted
accumulation uses CUB. A second version of the fused encoder and the decoder
backward is planned in Triton, to compare the two languages on the same design.

#figure(
  table(
    columns: (22%, 46%, 22%),
    align: (left, left, left),
    table.header[Planned kernel][Replaces][Exists now],
    [fused encoder and top-k], [dense product, `torch.topk`, `sparse_dot` in `SparseEncode.forward`],
      [no],
    [sparse decoder], [`sparse_decode` in `SparseDecode.forward`], [a simpler version],
    [decoder backward], [`sparse_dot` and `scatter_add` in `SparseDecode.backward`],
      [Triton and CUDA, as separate operations],
    [encoder backward], [`sparse_decode`, `scatter_add` and `index_add_` in `SparseEncode.backward`],
      [Triton and CUDA, as separate operations],
    table.hline(stroke: 0.7pt),
  ),
  caption: [Planned kernels and the current calls they replace.],
) <planned>

=== Fused Encoder and Top-k

This kernel computes @encoder and the top-k selection in one launch and writes only $k$ values and
$k$ indices per token, so $p$ never reaches DRAM. A fast matrix product splits the $n$ columns of a
row across many thread blocks, while top-k needs the whole row, and giving one block the whole row
would make every block read all of $enc$. The planned design keeps a threshold $tau$ from the
previous step, because the weights change little between steps, so the $k$-th largest
pre-activation of a token changes little too. In the first stage, each block computes its tile of
pre-activations in registers and appends the values above $tau$, with their indices, to a buffer
of capacity $c$ per token, using an atomic counter for the position. In the second stage, a top-k
runs over the at most $c$ candidates of each token.

The result equals a dense top-k whenever a token has between $k$ and $c$ candidates, because every
value above $tau$ reaches the buffer, and the true top $k$ are all above $tau$ when at least $k$
values are. Fewer than $k$ candidates means $tau$ was too high, more than $c$ means the buffer
overflowed, and either case triggers a dense recomputation of that token's row. After the step,
$tau$ is updated from the selected values. The selection then reads at most $B c$ values instead of
$B n$, which is 128 times fewer at $c = 4 k$, $k = 32$ and $n = 16,384$. An alternative design lets
each block keep its own top few values and merges the lists in the second stage. It needs no
threshold, but it finds the true top $k$ only when no block holds more than its share of them.

=== Sparse Decoder

This kernel computes @sparse-decoder. Each block takes a tile of tokens and gathers the weight rows
they select into shared memory before it accumulates, so a row that more than one token of the tile
selects is read from DRAM once. Sorting each token's indices before the gather places rows that
more than one token selects next to each other.

=== Decoder Backward

This kernel computes both decoder gradients of @mapping in one launch, because both read the same
indices and the same gradient rows $g_t$. The decoder weight gradient adds $B k$ scaled rows into
$n$ rows, and three strategies are planned for it. Atomic additions, which the Triton
`scatter_add` uses, need no preparation. Sorting the $B k$ pairs by latent index with a radix sort
from CUB and then summing each run of equal indices, which the CUDA `scatter_add` does, gives the
same result on every run, and the average run holds $B k slash n$ updates, which is 8 at
$B = 4096$, $k = 32$ and $n = 16,384$. Assigning each block a range of latent rows and summing their
updates in shared memory suits a few latents that fire very often. The fastest strategy depends on
how often each latent fires, so all three are measured.

=== Encoder Backward

This kernel computes the input gradient and the encoder weight gradient of @mapping in one launch,
because both walk the same index array, and the weight gradient uses the strategies of the decoder
backward. A later step extends all kernels to BatchTopK, whose count per batch is fixed, and to
JumpReLU, whose count varies, using buffers of fixed capacity.

#heading(numbering: none)[Appendix]

#figure(
  placement: none,
  table(
    columns: (18%, 70%),
    align: (left, left),
    table.header[Component][Version or model],
    [Primary GPU], [RTX 2080 Ti, Turing, compute capability 7.5, 11 GB, 616 GB/s peak, 5.5 MiB L2],
    [Second GPU], [GTX 1080 Ti, Pascal, compute capability 6.1],
    [Software], [driver 570.211.01, CUDA 12.6, Python 3.12, PyTorch 2.14.1, Triton 3.8.0,
      `sae_lens` 6.54.5],
    [Baselines], [`sparsify` 1.3.3 at commit `42c0645`, and the OpenAI kernels at commit `4965b94`,
      both unchanged],
    [Profilers], [Nsight Systems and Nsight Compute from the CUDA 12.6 toolkit],
    [Energy], [NVML through the `nvidia-ml-py` package],
    [Base models], [Gemma 3 270M, Qwen3 0.6B, Gemma 3 1B and Qwen3 1.7B, at the middle layer],
    [Text], [WikiText-103, raw version],
    table.hline(stroke: 0.7pt),
  ),
  caption: [Hardware and software.],
) <platform>

#heading(numbering: none)[References]

#set par(justify: false)
Elhage, N., et al. (2022). Toy Models of Superposition. Transformer Circuits Thread.
#link("https://transformer-circuits.pub/2022/toy_model/index.html")

Gao, L., la Tour, T. D., et al. (2024). Scaling and evaluating sparse autoencoders.
#link("https://arxiv.org/abs/2406.04093")[arXiv:2406.04093]

Lieberum, T., Rajamanoharan, S., et al. (2024). Gemma Scope: Open Sparse Autoencoders Everywhere All
At Once on Gemma 2. #link("https://arxiv.org/abs/2408.05147")[arXiv:2408.05147]

Merity, S., Xiong, C., Bradbury, J., and Socher, R. (2016). Pointer Sentinel Mixture Models.
#link("https://arxiv.org/abs/1609.07843")[arXiv:1609.07843]
