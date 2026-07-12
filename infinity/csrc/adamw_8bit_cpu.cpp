#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

#include <ATen/Parallel.h>

namespace {

template <typename scalar_t>
float scalar_to_float(scalar_t value) {
  return static_cast<float>(value);
}

template <typename scalar_t>
void float_to_scalar(scalar_t* ptr, int64_t idx, float value) {
  ptr[idx] = static_cast<scalar_t>(value);
}

template <typename scalar_t>
void adamw8bit_step_impl(
    scalar_t* param,
    const scalar_t* grad,
    int8_t* exp_avg_q,
    float* exp_avg_scale,
    uint8_t* exp_avg_sq_q,
    float* exp_avg_sq_scale,
    int64_t numel,
    int64_t block_size,
    int64_t step,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double weight_decay) {
  const int64_t num_blocks = (numel + block_size - 1) / block_size;
  const bool first_step = step == 1;
  const float one_minus_beta1 = static_cast<float>(1.0 - beta1);
  const float one_minus_beta2 = static_cast<float>(1.0 - beta2);
  const float beta1_f = static_cast<float>(beta1);
  const float beta2_f = static_cast<float>(beta2);
  const float step_size = static_cast<float>(lr / (1.0 - std::pow(beta1, step)));
  const float sqrt_bias_correction2 =
      static_cast<float>(std::sqrt(1.0 - std::pow(beta2, step)));
  const float eps_f = static_cast<float>(eps);
  const float wd_factor = static_cast<float>(1.0 - lr * weight_decay);
  const bool use_weight_decay = weight_decay != 0.0;

  at::parallel_for(0, num_blocks, 1, [&](int64_t begin, int64_t end) {
    std::vector<float> exp_avg_buffer(static_cast<size_t>(block_size));
    std::vector<float> exp_avg_sq_buffer(static_cast<size_t>(block_size));
    for (int64_t block = begin; block < end; ++block) {
      const int64_t block_start = block * block_size;
      const int64_t block_end = std::min(block_start + block_size, numel);
      const float old_exp_avg_scale = first_step ? 1.0f : exp_avg_scale[block];
      const float old_exp_avg_sq_scale = first_step ? 1.0f : exp_avg_sq_scale[block];

      float max_exp_avg = 0.0f;
      float max_exp_avg_sq = 0.0f;

      for (int64_t i = block_start; i < block_end; ++i) {
        const int64_t local_idx = i - block_start;
        const float g = scalar_to_float(grad[i]);
        float exp_avg;
        float exp_avg_sq;
        if (first_step) {
          exp_avg = one_minus_beta1 * g;
          exp_avg_sq = one_minus_beta2 * g * g;
        } else {
          exp_avg = static_cast<float>(exp_avg_q[i]) * old_exp_avg_scale;
          exp_avg_sq = static_cast<float>(exp_avg_sq_q[i]) * old_exp_avg_sq_scale;
          exp_avg = exp_avg * beta1_f + one_minus_beta1 * g;
          exp_avg_sq = exp_avg_sq * beta2_f + one_minus_beta2 * g * g;
        }
        exp_avg_buffer[static_cast<size_t>(local_idx)] = exp_avg;
        exp_avg_sq_buffer[static_cast<size_t>(local_idx)] = exp_avg_sq;

        const float denom = std::sqrt(exp_avg_sq) / sqrt_bias_correction2 + eps_f;
        float p = scalar_to_float(param[i]);
        if (use_weight_decay) {
          p *= wd_factor;
        }
        p += -step_size * exp_avg / denom;
        float_to_scalar(param, i, p);

        max_exp_avg = std::max(max_exp_avg, std::fabs(exp_avg));
        max_exp_avg_sq = std::max(max_exp_avg_sq, exp_avg_sq);
      }

      const float new_exp_avg_scale = max_exp_avg > 0.0f ? max_exp_avg / 127.0f : 1.0f;
      const float new_exp_avg_sq_scale = max_exp_avg_sq > 0.0f ? max_exp_avg_sq / 255.0f : 1.0f;
      const float inv_exp_avg_scale = 1.0f / new_exp_avg_scale;
      const float inv_exp_avg_sq_scale = 1.0f / new_exp_avg_sq_scale;
      exp_avg_scale[block] = new_exp_avg_scale;
      exp_avg_sq_scale[block] = new_exp_avg_sq_scale;

      for (int64_t i = block_start; i < block_end; ++i) {
        const int64_t local_idx = i - block_start;
        const float exp_avg = exp_avg_buffer[static_cast<size_t>(local_idx)];
        const float exp_avg_sq = exp_avg_sq_buffer[static_cast<size_t>(local_idx)];

        const int q_avg = static_cast<int>(std::nearbyint(exp_avg * inv_exp_avg_scale));
        const int q_avg_sq = static_cast<int>(std::nearbyint(exp_avg_sq * inv_exp_avg_sq_scale));
        exp_avg_q[i] = static_cast<int8_t>(std::max(-127, std::min(127, q_avg)));
        exp_avg_sq_q[i] = static_cast<uint8_t>(std::max(0, std::min(255, q_avg_sq)));
      }
    }
  });
}

void check_cpu_contiguous(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.device().is_cpu(), name, " must be on CPU");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

template <typename scalar_t>
double tensor_sumsq_impl(const scalar_t* data, int64_t numel) {
  return at::parallel_reduce(
      0,
      numel,
      4096,
      0.0,
      [&](int64_t begin, int64_t end, double partial) {
        double local = partial;
        for (int64_t i = begin; i < end; ++i) {
          const double value = static_cast<double>(scalar_to_float(data[i]));
          local += value * value;
        }
        return local;
      },
      [](double left, double right) { return left + right; });
}

double tensor_sumsq(const torch::Tensor& tensor) {
  double result = 0.0;
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      tensor.scalar_type(),
      "tensor_sumsq",
      [&] {
        result = tensor_sumsq_impl<scalar_t>(tensor.data_ptr<scalar_t>(), tensor.numel());
      });
  return result;
}

template <typename scalar_t>
void scale_tensor_impl(scalar_t* data, int64_t numel, float scale) {
  at::parallel_for(0, numel, 4096, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const float value = scalar_to_float(data[i]) * scale;
      float_to_scalar(data, i, value);
    }
  });
}

void scale_tensor(torch::Tensor& tensor, float scale) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      tensor.scalar_type(),
      "scale_tensor",
      [&] { scale_tensor_impl<scalar_t>(tensor.data_ptr<scalar_t>(), tensor.numel(), scale); });
}

}  // namespace

void adamw8bit_step(
    torch::Tensor param,
    torch::Tensor grad,
    torch::Tensor exp_avg_q,
    torch::Tensor exp_avg_scale,
    torch::Tensor exp_avg_sq_q,
    torch::Tensor exp_avg_sq_scale,
    int64_t step,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double weight_decay,
    int64_t block_size) {
  check_cpu_contiguous(param, "param");
  check_cpu_contiguous(grad, "grad");
  check_cpu_contiguous(exp_avg_q, "exp_avg_q");
  check_cpu_contiguous(exp_avg_scale, "exp_avg_scale");
  check_cpu_contiguous(exp_avg_sq_q, "exp_avg_sq_q");
  check_cpu_contiguous(exp_avg_sq_scale, "exp_avg_sq_scale");

  TORCH_CHECK(param.scalar_type() == grad.scalar_type(), "param and grad dtype must match");
  TORCH_CHECK(exp_avg_q.scalar_type() == torch::kInt8, "exp_avg_q must be int8");
  TORCH_CHECK(exp_avg_scale.scalar_type() == torch::kFloat32, "exp_avg_scale must be float32");
  TORCH_CHECK(exp_avg_sq_q.scalar_type() == torch::kUInt8, "exp_avg_sq_q must be uint8");
  TORCH_CHECK(exp_avg_sq_scale.scalar_type() == torch::kFloat32, "exp_avg_sq_scale must be float32");
  TORCH_CHECK(block_size > 0, "block_size must be positive");
  TORCH_CHECK(step > 0, "step must be positive");

  const int64_t numel = param.numel();
  const int64_t num_blocks = (numel + block_size - 1) / block_size;
  TORCH_CHECK(grad.numel() == numel, "grad numel must match param");
  TORCH_CHECK(exp_avg_q.numel() == numel, "exp_avg_q numel must match param");
  TORCH_CHECK(exp_avg_sq_q.numel() == numel, "exp_avg_sq_q numel must match param");
  TORCH_CHECK(exp_avg_scale.numel() == num_blocks, "exp_avg_scale numel must match blocks");
  TORCH_CHECK(exp_avg_sq_scale.numel() == num_blocks, "exp_avg_sq_scale numel must match blocks");

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      param.scalar_type(),
      "adamw8bit_step",
      [&] {
        adamw8bit_step_impl<scalar_t>(
            param.data_ptr<scalar_t>(),
            grad.data_ptr<scalar_t>(),
            exp_avg_q.data_ptr<int8_t>(),
            exp_avg_scale.data_ptr<float>(),
            exp_avg_sq_q.data_ptr<uint8_t>(),
            exp_avg_sq_scale.data_ptr<float>(),
            numel,
            block_size,
            step,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay);
      });
}

std::tuple<double, double, bool> clip_grad_norm_(
    std::vector<torch::Tensor> grads,
    double max_norm,
    double eps) {
  double total_sq_norm = 0.0;
  for (const auto& grad : grads) {
    check_cpu_contiguous(grad, "grad");
    TORCH_CHECK(
        grad.scalar_type() == torch::kFloat32 ||
            grad.scalar_type() == torch::kFloat16 ||
            grad.scalar_type() == torch::kBFloat16,
        "grad must be float32, float16, or bfloat16");
    total_sq_norm += tensor_sumsq(grad);
  }

  const double total_norm = std::sqrt(total_sq_norm);
  const bool is_finite = std::isfinite(total_norm);
  double clip_coef = 1.0;
  if (is_finite && max_norm > 0.0) {
    clip_coef = max_norm / (total_norm + eps);
    if (clip_coef < 1.0) {
      const float scale = static_cast<float>(clip_coef);
      for (auto& grad : grads) {
        scale_tensor(grad, scale);
      }
    }
  }
  return std::make_tuple(total_norm, clip_coef, is_finite);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("adamw8bit_step", &adamw8bit_step, "Fused CPU AdamW 8-bit optimizer step");
  m.def("clip_grad_norm_", &clip_grad_norm_, "Fused CPU multi-tensor grad norm and clipping");
}
