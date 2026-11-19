// The fused encoder, encode_candidates, computes the encoder pre-activations of a tile of tokens
// and keeps only the ones above a threshold, so the tokens x latents pre-activation matrix never
// reaches memory.
//
//   preactivation[t, i] = (sum over c of inputs[t, c] * weights[c, i] + bias[i]) * scales[i]
//
// inputs    (tokens, width)     float32   one row per token, so width = d_in
// weights   (width, latents)    float32   sae_lens's W_enc, one column per latent
// bias      (latents)           float32   sae_lens's b_enc
// scales    (latents)           float32   the decoder row norms when sae_lens rescales by them, else 1
// values    (tokens, capacity)  float32   output, the kept pre-activations, -inf in unused slots
// indices   (tokens, capacity)  int32     output, the latent of each kept pre-activation
// counts    (tokens)            int32     output, how many pre-activations of the token passed
//
// The AuxK loss of a TopK SAE needs the largest pre-activations of the dead latents of each token,
// which come from the same product. If a mask of dead latents is given, the kernel also keeps the
// pre-activations of dead latents above a second threshold, in a second buffer with its own
// capacity and counts. Gao et al. (2024, appendix A.2) share the encoder product between the two
// losses in the same way. Without it, the step multiplies the inputs by the encoder columns of the
// dead latents a second time.
//
// dead                (latents)                     bool     the dead latents, or empty
// auxiliary_values    (tokens, auxiliary_capacity)  float32  output, as values, for dead latents
// auxiliary_indices   (tokens, auxiliary_capacity)  int32    output, as indices
// auxiliary_counts    (tokens)                      int32    output, as counts
//
// A token's count can exceed the capacity. Then only `capacity` of its pre-activations are kept, and
// the caller recomputes that token densely. The caller also recomputes a token whose count is below
// k. For every other token, the k largest kept values are the k largest pre-activations, because each
// of those lies above the threshold whenever k of them do.
//
// The matrix product is CUTLASS's FP32 SIMT GEMM. Each block computes a 128 x 128 tile of the product
// with 8 warps of 32 x 64, in steps of eight columns of the inputs. Before the RTX 30 series (sm_80) the
// main loop double-buffers its tiles through registers and shared memory. From sm_80 on it uses
// three stages of asynchronous copies. The epilogue is CUTLASS's SIMT epilogue, which moves the
// accumulators through shared memory in row groups, with the output iterator replaced by
// CandidateIterator. Where CUTLASS's iterator stores each value of the tile, CandidateIterator adds
// the bias, multiplies by the scale, and keeps the value if it lies above the threshold. A kept value
// takes the next slot of its token with an atomic addition on the token's count. Only kept values
// take an atomic addition, so a token has as many atomic additions as candidates, not as latents.
//
// Neighbouring blocks take neighbouring row tiles of the same column tile, so the weight tiles of size
// 8 x 128 that they read at the same time are shared through the L2 cache.
//
// encode_tiles is the fused encoder without a threshold. On a trained SAE the k-th largest
// pre-activation varies widely between tokens, so a single threshold leaves many tokens with fewer
// than k values or more than the capacity, and encode_candidates recomputes those tokens densely.
// encode_tiles keeps the `keep` largest pre-activations of each token in each tile of 128 latents
// instead, which is a fixed number of candidates per token whatever the spread of its
// pre-activations.
//
// values     (tokens, tiles * keep)  float32  output, sorted from largest within each tile
// indices    (tokens, tiles * keep)  int32    output, the latent of each value
//
// The k largest candidates of a token are its k largest pre-activations unless a tile held more
// than `keep` of them. The caller detects that case, because the tile's last kept value is then at
// least the token's k-th largest value, and recomputes the token densely. With a mask of dead
// latents, the kernel also keeps the `auxiliary_keep` largest pre-activations of dead latents of each
// token in each tile, for the AuxK loss, in a second pair of outputs.
//
// The main loop is the same CUTLASS GEMM. After it, each warp stores its 32 x 64 accumulators into a
// 128 x 128 tile in shared memory, which reuses the main loop's shared memory. Warp w then handles
// rows w, w + 8 and so on. A Pascal block can have only 48 KiB of shared memory, so on such GPUs the
// tile goes through shared memory in two passes of 64 rows. Each lane holds 4 of the row's 128
// values, and the warp finds the largest value `keep` times with shuffles and removes it each time.
// Ties go to the smaller latent.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cutlass/cutlass.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/epilogue/threadblock/default_epilogue_simt.h>
#include <cutlass/gemm/threadblock/default_mma.h>

#include <algorithm>
#include <limits>

namespace {

// The parameters of CandidateIterator, which are the same for every block.
struct CandidateParams {
  const float* bias;
  const float* scales;
  float* values;
  int* indices;
  int* counts;
  float threshold;
  int capacity;
  // The AuxK candidates. `dead` is null if the caller gave no mask.
  const bool* dead;
  float* auxiliary_values;
  int* auxiliary_indices;
  int* auxiliary_counts;
  float auxiliary_threshold;
  int auxiliary_capacity;
};

// An output iterator for CUTLASS's epilogue that keeps the values above a threshold. It follows the
// row and column bookkeeping of cutlass::epilogue::threadblock::PredicatedTileIterator, and replaces
// its stores to a dense matrix.
template <typename ThreadMap_>
class CandidateIterator {
 public:
  using ThreadMap = ThreadMap_;
  using Shape = typename ThreadMap::Shape;
  using Element = float;
  using Layout = cutlass::layout::RowMajor;
  using TensorRef = cutlass::TensorRef<Element, Layout>;
  using ConstTensorRef = typename TensorRef::ConstTensorRef;
  using TensorCoord = cutlass::MatrixCoord;
  using Params = CandidateParams;

  static int const kElementsPerAccess = ThreadMap::kElementsPerAccess;
  static int const kThreads = ThreadMap::kThreads;
  static int const kIterations = ThreadMap::Count::kTile;

  using Fragment = cutlass::Array<Element, ThreadMap::Iterations::kColumn * ThreadMap::Iterations::kRow *
                                               ThreadMap::Iterations::kGroup *
                                               ThreadMap::Iterations::kCluster * kElementsPerAccess>;

  CUTLASS_DEVICE
  CandidateIterator(Params const& params, TensorCoord extent, int thread, TensorCoord block_offset)
      : params_(params), rows_(extent.row()), columns_(extent.column()) {
    TensorCoord offset = ThreadMap::initial_offset(thread) + block_offset;
    start_row_ = offset.row();
    start_column_ = offset.column();
    state_[0] = state_[1] = state_[2] = 0;
  }

  // Keeps the values of one fragment that lie above the threshold.
  CUTLASS_DEVICE
  void store(Fragment const& fragment) const {
    CUTLASS_PRAGMA_UNROLL
    for (int cluster = 0; cluster < ThreadMap::Iterations::kCluster; ++cluster) {
      CUTLASS_PRAGMA_UNROLL
      for (int group = 0; group < ThreadMap::Iterations::kGroup; ++group) {
        CUTLASS_PRAGMA_UNROLL
        for (int row = 0; row < ThreadMap::Iterations::kRow; ++row) {
          const int fragment_row =
              row + ThreadMap::Iterations::kRow * (group + ThreadMap::Iterations::kGroup * cluster);
          const int token = start_row_ + row * ThreadMap::Delta::kRow +
                            group * ThreadMap::Delta::kGroup + cluster * ThreadMap::Delta::kCluster;
          if (token >= rows_)
            continue;
          CUTLASS_PRAGMA_UNROLL
          for (int column = 0; column < ThreadMap::Iterations::kColumn; ++column) {
            CUTLASS_PRAGMA_UNROLL
            for (int element = 0; element < kElementsPerAccess; ++element) {
              const int latent = start_column_ + column * ThreadMap::Delta::kColumn + element;
              if (latent >= columns_)
                continue;
              const float sum =
                  fragment[(fragment_row * ThreadMap::Iterations::kColumn + column) * kElementsPerAccess +
                           element];
              const float value = (sum + params_.bias[latent]) * params_.scales[latent];
              if (value > params_.threshold) {
                const int slot = atomicAdd(&params_.counts[token], 1);
                if (slot < params_.capacity) {
                  const int64_t position = int64_t(token) * params_.capacity + slot;
                  params_.values[position] = value;
                  params_.indices[position] = latent;
                }
              }
              if (params_.dead != nullptr && value > params_.auxiliary_threshold && params_.dead[latent]) {
                const int slot = atomicAdd(&params_.auxiliary_counts[token], 1);
                if (slot < params_.auxiliary_capacity) {
                  const int64_t position = int64_t(token) * params_.auxiliary_capacity + slot;
                  params_.auxiliary_values[position] = value;
                  params_.auxiliary_indices[position] = latent;
                }
              }
            }
          }
        }
      }
    }
  }

  // Moves to the next row group of the tile, as PredicatedTileIterator::operator++ does.
  CUTLASS_DEVICE
  CandidateIterator& operator++() {
    ++state_[0];
    start_row_ += ThreadMap::Shape::kRow;
    if (state_[0] == ThreadMap::Count::kRow) {
      state_[0] = 0;
      ++state_[1];
      start_row_ += (ThreadMap::Shape::kGroup - 1) * ThreadMap::Shape::kRow * ThreadMap::Count::kRow;
      if (state_[1] == ThreadMap::Count::kGroup) {
        state_[1] = 0;
        ++state_[2];
        start_row_ += ThreadMap::Count::kGroup * ThreadMap::Shape::kGroup * ThreadMap::Count::kRow *
                      ThreadMap::Shape::kRow;
        if (state_[2] == ThreadMap::Count::kCluster) {
          state_[2] = 0;
          start_row_ += ThreadMap::Shape::kGroup * ThreadMap::Shape::kRow * ThreadMap::Shape::kCluster *
                        ThreadMap::Shape::kTile;
        }
      }
    }
    return *this;
  }

 private:
  Params params_;
  int rows_;
  int columns_;
  int start_row_;
  int start_column_;
  int state_[3];
};

// The main loop and the epilogue of one GEMM configuration. Arch is the oldest architecture that the
// main loop is tuned for, and Stages the number of tiles in flight.
template <typename Arch, int Stages>
struct Candidates {
  using BlockShape = cutlass::gemm::GemmShape<128, 128, 8>;
  using WarpShape = cutlass::gemm::GemmShape<32, 64, 8>;
  using InstructionShape = cutlass::gemm::GemmShape<1, 1, 1>;
  using RowMajor = cutlass::layout::RowMajor;

  // Alignment 1 lets the product take any width and any number of latents.
  using Mma = typename cutlass::gemm::threadblock::DefaultMma<
      float, RowMajor, 1, float, RowMajor, 1, float, RowMajor, cutlass::arch::OpClassSimt, Arch, BlockShape,
      WarpShape, InstructionShape, Stages, cutlass::arch::OpMultiplyAdd>::ThreadblockMma;

  // The output operation passes the accumulators through. CandidateIterator applies bias and scale,
  // because they depend on the column.
  using OutputOp =
      cutlass::epilogue::thread::LinearCombination<float, 1, float, float,
                                                   cutlass::epilogue::thread::ScaleType::Nothing>;
  using Default =
      cutlass::epilogue::threadblock::DefaultEpilogueSimt<BlockShape, typename Mma::Operator, OutputOp, 1>;
  using Iterator = CandidateIterator<typename Default::OutputTileThreadMap>;
  using Epilogue = cutlass::epilogue::threadblock::Epilogue<
      BlockShape, typename Mma::Operator, Default::kPartitionsK, Iterator,
      typename Default::AccumulatorFragmentIterator, typename Default::WarpTileIterator,
      typename Default::SharedLoadIterator, OutputOp, typename Default::Padding>;

  union SharedStorage {
    typename Mma::SharedStorage main_loop;
    typename Epilogue::SharedStorage epilogue;
  };

  static constexpr int kThreads = 32 * Mma::WarpCount::kCount;
};

template <typename Configuration>
__global__ void __launch_bounds__(Configuration::kThreads)
    encode_candidates_kernel(typename Configuration::Mma::IteratorA::Params inputs_params, const float* inputs,
                             typename Configuration::Mma::IteratorB::Params weights_params,
                             const float* weights, CandidateParams candidates, int tokens, int width,
                             int latents) {
  using Mma = typename Configuration::Mma;
  using Epilogue = typename Configuration::Epilogue;
  extern __shared__ __align__(16) unsigned char shared_memory[];
  auto& shared = *reinterpret_cast<typename Configuration::SharedStorage*>(shared_memory);

  const int thread = threadIdx.x;
  const int warp = cutlass::canonical_warp_idx_sync();
  const int lane = thread % 32;
  const int row = blockIdx.x * Configuration::BlockShape::kM;
  const int column = blockIdx.y * Configuration::BlockShape::kN;

  typename Mma::IteratorA inputs_iterator(inputs_params, const_cast<float*>(inputs), {tokens, width}, thread,
                                          {row, 0});
  typename Mma::IteratorB weights_iterator(weights_params, const_cast<float*>(weights), {width, latents},
                                           thread, {0, column});
  Mma mma(shared.main_loop, thread, warp, lane);
  typename Mma::FragmentC accumulators;
  accumulators.clear();
  const int steps = (width + Configuration::BlockShape::kK - 1) / Configuration::BlockShape::kK;
  mma(steps, accumulators, inputs_iterator, weights_iterator, accumulators);

  typename Configuration::Iterator output(candidates, {tokens, latents}, thread, {row, column});
  Epilogue epilogue(shared.epilogue, thread, warp, lane);
  epilogue(typename Configuration::OutputOp(typename Configuration::OutputOp::Params()), output, accumulators);
}

template <typename Configuration>
void launch(const float* inputs, const float* weights, CandidateParams candidates, int tokens, int width,
            int latents, cudaStream_t stream) {
  auto kernel = encode_candidates_kernel<Configuration>;
  const int bytes = sizeof(typename Configuration::SharedStorage);
  if (bytes > 48 * 1024)
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  const dim3 grid((tokens + Configuration::BlockShape::kM - 1) / Configuration::BlockShape::kM,
                  (latents + Configuration::BlockShape::kN - 1) / Configuration::BlockShape::kN);
  kernel<<<grid, Configuration::kThreads, bytes, stream>>>(
      typename Configuration::Mma::IteratorA::Params(cutlass::layout::RowMajor(width)), inputs,
      typename Configuration::Mma::IteratorB::Params(cutlass::layout::RowMajor(latents)), weights,
      candidates, tokens, width, latents);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// The parameters of encode_tiles_kernel. `dead` is null if the caller gave no mask.
struct TileParams {
  const float* bias;
  const float* scales;
  float* values;
  int* indices;
  int keep;
  const bool* dead;
  float* auxiliary_values;
  int* auxiliary_indices;
  int auxiliary_keep;
};

// A tile holds kTileColumns latents, which is the block width of the GEMM.
constexpr int kTileColumns = 128;
constexpr int kColumnsPerLane = kTileColumns / 32;
constexpr unsigned kFullMask = 0xffffffff;

// Writes the `keep` largest of the 128 values that the warp's lanes hold, 4 per lane, to `values` and
// `indices`, largest first. It removes each value from `row` after writing it.
__device__ __forceinline__ void write_largest(float (&row)[kColumnsPerLane], const int (&latents)[kColumnsPerLane],
                                              int keep, int last_latent, float* values, int* indices) {
  const int lane = threadIdx.x % 32;
  for (int slot = 0; slot < keep; ++slot) {
    float value = row[0];
    int latent = latents[0];
#pragma unroll
    for (int i = 1; i < kColumnsPerLane; ++i) {
      if (row[i] > value) {
        value = row[i];
        latent = latents[i];
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
      const float other_value = __shfl_xor_sync(kFullMask, value, offset);
      const int other_latent = __shfl_xor_sync(kFullMask, latent, offset);
      if (other_value > value || (other_value == value && other_latent < latent)) {
        value = other_value;
        latent = other_latent;
      }
    }
    if (lane == 0) {
      values[slot] = value;
      // A column past the last latent holds -inf and is never selected while finite values remain.
      indices[slot] = min(latent, last_latent);
    }
#pragma unroll
    for (int i = 0; i < kColumnsPerLane; ++i) {
      if (latents[i] == latent)
        row[i] = -INFINITY;
    }
  }
}

// The configuration of encode_tiles_kernel. The epilogue moves the block's 128 x 128 pre-activations
// through shared memory in Passes passes of 128 / Passes rows, so the tile takes 64 KiB / Passes of
// shared memory, which the main loop's shared memory shares. One pass needs more than the 48 KiB that
// a block of a Pascal GPU can have, so Pascal GPUs take two.
template <typename Arch, int Stages, int Passes>
struct Tiles : Candidates<Arch, Stages> {
  using Base = Candidates<Arch, Stages>;
  static_assert(Base::BlockShape::kN == kTileColumns, "a tile must be as wide as the block");
  static_assert(Base::Mma::WarpCount::kM % Passes == 0, "each pass must hold whole warp rows");
  static constexpr int kPasses = Passes;
  static constexpr int kTileRows = Base::BlockShape::kM / Passes;
  union SharedStorage {
    typename Base::Mma::SharedStorage main_loop;
    float tile[kTileRows * Base::BlockShape::kN];
  };
};

template <typename Configuration>
__global__ void __launch_bounds__(Configuration::kThreads)
    encode_tiles_kernel(typename Configuration::Mma::IteratorA::Params inputs_params, const float* inputs,
                        typename Configuration::Mma::IteratorB::Params weights_params, const float* weights,
                        TileParams params, int tokens, int width, int latents) {
  using Mma = typename Configuration::Mma;
  using BlockShape = typename Configuration::BlockShape;
  extern __shared__ __align__(16) unsigned char shared_memory[];
  auto& shared = *reinterpret_cast<typename Configuration::SharedStorage*>(shared_memory);

  const int thread = threadIdx.x;
  const int warp = cutlass::canonical_warp_idx_sync();
  const int lane = thread % 32;
  const int row = blockIdx.x * BlockShape::kM;
  const int column = blockIdx.y * BlockShape::kN;

  typename Mma::IteratorA inputs_iterator(inputs_params, const_cast<float*>(inputs), {tokens, width}, thread,
                                          {row, 0});
  typename Mma::IteratorB weights_iterator(weights_params, const_cast<float*>(weights), {width, latents},
                                           thread, {0, column});
  Mma mma(shared.main_loop, thread, warp, lane);
  typename Mma::FragmentC accumulators;
  accumulators.clear();
  const int steps = (width + BlockShape::kK - 1) / BlockShape::kK;
  mma(steps, accumulators, inputs_iterator, weights_iterator, accumulators);

  // Each lane holds the same 4 columns of every row, so it loads their bias, scale and mask once.
  int column_latents[kColumnsPerLane];
  float bias[kColumnsPerLane];
  float scale[kColumnsPerLane];
  bool dead[kColumnsPerLane];
#pragma unroll
  for (int i = 0; i < kColumnsPerLane; ++i) {
    const int latent = column + lane + 32 * i;
    const bool valid = latent < latents;
    column_latents[i] = latent;
    bias[i] = valid ? params.bias[latent] : 0.0f;
    scale[i] = valid ? params.scales[latent] : 0.0f;
    dead[i] = valid && params.dead != nullptr && params.dead[latent];
  }
  const int64_t stride = int64_t(gridDim.y) * params.keep;
  const int64_t auxiliary_stride = int64_t(gridDim.y) * params.auxiliary_keep;
  constexpr int kWarps = Configuration::kThreads / 32;
  constexpr int kTileRows = Configuration::kTileRows;
  // CUTLASS's threadblock MMA places warp w at row w % WarpCount::kM and column w / WarpCount::kM of
  // the warp grid. In pass p, the warps of warp rows [p * kWarpRows, (p + 1) * kWarpRows) store
  // their accumulators.
  using WarpCount = typename Mma::WarpCount;
  constexpr int kWarpRows = WarpCount::kM / Configuration::kPasses;
  const int warp_row = warp % WarpCount::kM;

  for (int pass = 0; pass < Configuration::kPasses; ++pass) {
    // The first pass waits until every warp has left the main loop, which shares the memory, and a
    // later pass waits until every warp has read the previous pass's tile.
    __syncthreads();
    if (warp_row / kWarpRows == pass) {
      typename Mma::Operator::IteratorC tile_iterator(
          typename Mma::Operator::IteratorC::TensorRef(shared.tile, cutlass::layout::RowMajor(BlockShape::kN)),
          lane);
      tile_iterator.add_tile_offset({warp_row % kWarpRows, warp / WarpCount::kM});
      tile_iterator.store(accumulators);
    }
    __syncthreads();

    for (int tile_row = warp; tile_row < kTileRows; tile_row += kWarps) {
      const int token = row + pass * kTileRows + tile_row;
      if (token >= tokens)
        break;
      float values[kColumnsPerLane];
      float auxiliary[kColumnsPerLane];
#pragma unroll
      for (int i = 0; i < kColumnsPerLane; ++i) {
        const float sum = shared.tile[tile_row * BlockShape::kN + lane + 32 * i];
        values[i] = column_latents[i] < latents ? (sum + bias[i]) * scale[i] : -INFINITY;
        auxiliary[i] = dead[i] ? values[i] : -INFINITY;
      }
      write_largest(values, column_latents, params.keep, latents - 1,
                    params.values + token * stride + int64_t(blockIdx.y) * params.keep,
                    params.indices + token * stride + int64_t(blockIdx.y) * params.keep);
      if (params.dead != nullptr) {
        write_largest(auxiliary, column_latents, params.auxiliary_keep, latents - 1,
                      params.auxiliary_values + token * auxiliary_stride + int64_t(blockIdx.y) * params.auxiliary_keep,
                      params.auxiliary_indices + token * auxiliary_stride + int64_t(blockIdx.y) * params.auxiliary_keep);
      }
    }
  }
}

template <typename Configuration>
void launch_tiles(const float* inputs, const float* weights, TileParams params, int tokens, int width,
                  int latents, cudaStream_t stream) {
  auto kernel = encode_tiles_kernel<Configuration>;
  const int bytes = sizeof(typename Configuration::SharedStorage);
  if (bytes > 48 * 1024)
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  const dim3 grid((tokens + Configuration::BlockShape::kM - 1) / Configuration::BlockShape::kM,
                  (latents + Configuration::BlockShape::kN - 1) / Configuration::BlockShape::kN);
  kernel<<<grid, Configuration::kThreads, bytes, stream>>>(
      typename Configuration::Mma::IteratorA::Params(cutlass::layout::RowMajor(width)), inputs,
      typename Configuration::Mma::IteratorB::Params(cutlass::layout::RowMajor(latents)), weights, params,
      tokens, width, latents);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

std::vector<torch::Tensor> encode_candidates(torch::Tensor inputs, torch::Tensor weights,
                                             torch::Tensor bias, torch::Tensor scales,
                                             double threshold, int64_t capacity, torch::Tensor dead,
                                             double auxiliary_threshold, int64_t auxiliary_capacity) {
  TORCH_CHECK(inputs.is_cuda() && weights.is_cuda() && bias.is_cuda() && scales.is_cuda(),
              "encode_candidates: all inputs must be CUDA tensors");
  TORCH_CHECK(inputs.device() == weights.device() && inputs.device() == bias.device() &&
                  inputs.device() == scales.device(),
              "encode_candidates: inputs are on different devices");
  TORCH_CHECK(inputs.dim() == 2 && weights.dim() == 2 && bias.dim() == 1,
              "encode_candidates: inputs and weights must be 2-D and bias 1-D");
  TORCH_CHECK(inputs.size(1) == weights.size(0),
              "encode_candidates: inputs have ", inputs.size(1), " columns but weights have ",
              weights.size(0), " rows");
  TORCH_CHECK(bias.size(0) == weights.size(1) && scales.dim() == 1 &&
                  scales.size(0) == weights.size(1),
              "encode_candidates: bias and scales must have one entry per latent");
  TORCH_CHECK(inputs.scalar_type() == torch::kFloat32 &&
                  weights.scalar_type() == torch::kFloat32 &&
                  bias.scalar_type() == torch::kFloat32 && scales.scalar_type() == torch::kFloat32,
              "encode_candidates: inputs, weights, bias and scales must be float32");
  TORCH_CHECK(inputs.is_contiguous() && weights.is_contiguous() && bias.is_contiguous() &&
                  scales.is_contiguous(),
              "encode_candidates: inputs must be contiguous");
  TORCH_CHECK(capacity > 0, "encode_candidates: capacity must be positive");
  TORCH_CHECK(inputs.size(0) * capacity < (int64_t{1} << 31) &&
                  weights.size(1) < (int64_t{1} << 31) && inputs.size(1) < (int64_t{1} << 31),
              "encode_candidates: too many tokens, latents or columns");

  const int64_t tokens = inputs.size(0);
  const int64_t latents = weights.size(1);
  const bool auxiliary = dead.numel() > 0;
  if (auxiliary) {
    TORCH_CHECK(dead.is_cuda() && dead.device() == inputs.device() && dead.dim() == 1 &&
                    dead.size(0) == latents && dead.scalar_type() == torch::kBool && dead.is_contiguous(),
                "encode_candidates: dead must be a contiguous bool tensor with one entry per latent");
    TORCH_CHECK(auxiliary_capacity > 0 && tokens * auxiliary_capacity < (int64_t{1} << 31),
                "encode_candidates: the auxiliary capacity must be positive and fit in int32 positions");
  }
  const int64_t auxiliary_slots = auxiliary ? auxiliary_capacity : 0;
  auto values = torch::full({tokens, capacity}, -std::numeric_limits<float>::infinity(),
                            inputs.options());
  auto indices = torch::zeros({tokens, capacity}, inputs.options().dtype(torch::kInt32));
  auto counts = torch::zeros({tokens}, inputs.options().dtype(torch::kInt32));
  auto auxiliary_values = torch::full({tokens, auxiliary_slots},
                                      -std::numeric_limits<float>::infinity(), inputs.options());
  auto auxiliary_indices = torch::zeros({tokens, auxiliary_slots}, inputs.options().dtype(torch::kInt32));
  auto auxiliary_counts = torch::zeros({auxiliary ? tokens : 0}, inputs.options().dtype(torch::kInt32));
  if (tokens == 0 || latents == 0)
    return {values, indices, counts, auxiliary_values, auxiliary_indices, auxiliary_counts};

  const c10::cuda::CUDAGuard guard(inputs.device());
  const CandidateParams candidates{
      bias.data_ptr<float>(),
      scales.data_ptr<float>(),
      values.data_ptr<float>(),
      indices.data_ptr<int>(),
      counts.data_ptr<int>(),
      static_cast<float>(threshold),
      static_cast<int>(capacity),
      auxiliary ? dead.data_ptr<bool>() : nullptr,
      auxiliary ? auxiliary_values.data_ptr<float>() : nullptr,
      auxiliary ? auxiliary_indices.data_ptr<int>() : nullptr,
      auxiliary ? auxiliary_counts.data_ptr<int>() : nullptr,
      static_cast<float>(auxiliary_threshold),
      static_cast<int>(auxiliary_slots)};
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int major = at::cuda::getCurrentDeviceProperties()->major;
  const auto launcher = major >= 8 ? launch<Candidates<cutlass::arch::Sm80, 3>>
                                   : launch<Candidates<cutlass::arch::Sm50, 2>>;
  launcher(inputs.data_ptr<float>(), weights.data_ptr<float>(), candidates, static_cast<int>(tokens),
           static_cast<int>(inputs.size(1)), static_cast<int>(latents), stream);
  return {values, indices, counts, auxiliary_values, auxiliary_indices, auxiliary_counts};
}

std::vector<torch::Tensor> encode_tiles(torch::Tensor inputs, torch::Tensor weights, torch::Tensor bias,
                                        torch::Tensor scales, int64_t keep, torch::Tensor dead,
                                        int64_t auxiliary_keep) {
  TORCH_CHECK(inputs.is_cuda() && weights.is_cuda() && bias.is_cuda() && scales.is_cuda(),
              "encode_tiles: all inputs must be CUDA tensors");
  TORCH_CHECK(inputs.device() == weights.device() && inputs.device() == bias.device() &&
                  inputs.device() == scales.device(),
              "encode_tiles: inputs are on different devices");
  TORCH_CHECK(inputs.dim() == 2 && weights.dim() == 2 && bias.dim() == 1 && scales.dim() == 1,
              "encode_tiles: inputs and weights must be 2-D, and bias and scales 1-D");
  TORCH_CHECK(inputs.size(1) == weights.size(0) && bias.size(0) == weights.size(1) &&
                  scales.size(0) == weights.size(1),
              "encode_tiles: the shapes of inputs, weights, bias and scales do not match");
  TORCH_CHECK(inputs.scalar_type() == torch::kFloat32 && weights.scalar_type() == torch::kFloat32 &&
                  bias.scalar_type() == torch::kFloat32 && scales.scalar_type() == torch::kFloat32,
              "encode_tiles: inputs, weights, bias and scales must be float32");
  TORCH_CHECK(inputs.is_contiguous() && weights.is_contiguous() && bias.is_contiguous() &&
                  scales.is_contiguous(),
              "encode_tiles: inputs must be contiguous");
  TORCH_CHECK(keep > 0 && keep <= kTileColumns, "encode_tiles: keep must lie between 1 and ", kTileColumns);
  const int64_t tokens = inputs.size(0);
  const int64_t latents = weights.size(1);
  const int64_t tiles = (latents + kTileColumns - 1) / kTileColumns;
  const bool auxiliary = dead.numel() > 0;
  if (auxiliary) {
    TORCH_CHECK(dead.is_cuda() && dead.device() == inputs.device() && dead.dim() == 1 &&
                    dead.size(0) == latents && dead.scalar_type() == torch::kBool && dead.is_contiguous(),
                "encode_tiles: dead must be a contiguous bool tensor with one entry per latent");
    TORCH_CHECK(auxiliary_keep > 0 && auxiliary_keep <= kTileColumns,
                "encode_tiles: auxiliary_keep must lie between 1 and ", kTileColumns);
  }
  const int64_t auxiliary_slots = auxiliary ? auxiliary_keep : 0;
  TORCH_CHECK(tokens * tiles * std::max(keep, auxiliary_slots) < (int64_t{1} << 31),
              "encode_tiles: too many tokens or latents");
  auto values = torch::empty({tokens, tiles * keep}, inputs.options());
  auto indices = torch::empty({tokens, tiles * keep}, inputs.options().dtype(torch::kInt32));
  auto auxiliary_values = torch::empty({tokens, tiles * auxiliary_slots}, inputs.options());
  auto auxiliary_indices = torch::empty({tokens, tiles * auxiliary_slots}, inputs.options().dtype(torch::kInt32));
  if (tokens == 0 || latents == 0)
    return {values, indices, auxiliary_values, auxiliary_indices};

  const c10::cuda::CUDAGuard guard(inputs.device());
  const TileParams params{bias.data_ptr<float>(),
                          scales.data_ptr<float>(),
                          values.data_ptr<float>(),
                          indices.data_ptr<int>(),
                          static_cast<int>(keep),
                          auxiliary ? dead.data_ptr<bool>() : nullptr,
                          auxiliary ? auxiliary_values.data_ptr<float>() : nullptr,
                          auxiliary ? auxiliary_indices.data_ptr<int>() : nullptr,
                          static_cast<int>(auxiliary_slots)};
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int major = at::cuda::getCurrentDeviceProperties()->major;
  // One pass needs the whole 64 KiB tile in one block's shared memory.
  const bool one_pass = at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin >=
                        sizeof(Tiles<cutlass::arch::Sm50, 2, 1>::SharedStorage);
  const auto launcher = major >= 8  ? launch_tiles<Tiles<cutlass::arch::Sm80, 3, 1>>
                        : one_pass ? launch_tiles<Tiles<cutlass::arch::Sm50, 2, 1>>
                                   : launch_tiles<Tiles<cutlass::arch::Sm50, 2, 2>>;
  launcher(inputs.data_ptr<float>(), weights.data_ptr<float>(), params, static_cast<int>(tokens),
           static_cast<int>(inputs.size(1)), static_cast<int>(latents), stream);
  return {values, indices, auxiliary_values, auxiliary_indices};
}
