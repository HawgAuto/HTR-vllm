#include <torch/extension.h>
torch::Tensor hpf2_forward(torch::Tensor x, torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor ntpp, torch::Tensor w,
                           torch::Tensor qw, torch::Tensor qoff, torch::Tensor scales, torch::Tensor su, torch::Tensor sv, double cb,
                           int64_t K, int64_t pad, torch::Tensor A1, torch::Tensor Y1, torch::Tensor A2, torch::Tensor Y2,
                           torch::Tensor S, torch::Tensor inv, torch::Tensor nsat, int64_t stages);
torch::Tensor hpf3_forward(torch::Tensor x, torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor ntpp, torch::Tensor w,
                           torch::Tensor qw, torch::Tensor qoff, torch::Tensor scales, torch::Tensor su, torch::Tensor sv, double cb,
                           int64_t K, int64_t pad, torch::Tensor A1, torch::Tensor Y1, torch::Tensor A2, torch::Tensor Y2,
                           torch::Tensor S, torch::Tensor inv, torch::Tensor nsat, int64_t stages);
torch::Tensor hpf4_fused_forward(
    torch::Tensor x, torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor ntpp, torch::Tensor w,
    torch::Tensor qw, torch::Tensor qoff, torch::Tensor scales, torch::Tensor su, torch::Tensor sv, double cb,
    int64_t K, int64_t pad, torch::Tensor A1, torch::Tensor A2, torch::Tensor Y2,
    torch::Tensor S1, torch::Tensor S2, torch::Tensor inv, torch::Tensor nsat, int64_t stages);

torch::Tensor pack_hpf_gu_interleaved(torch::Tensor qw, torch::Tensor qoff, int64_t pad, int64_t E);
torch::Tensor hpf4_fused_inter_forward(
    torch::Tensor x, torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor ntpp, torch::Tensor w,
    torch::Tensor qw, torch::Tensor qgu, torch::Tensor qoff, torch::Tensor scales, torch::Tensor su, torch::Tensor sv, double cb,
    int64_t K, int64_t pad, torch::Tensor A1, torch::Tensor A2, torch::Tensor Y2,
    torch::Tensor S1, torch::Tensor S2, torch::Tensor inv, torch::Tensor nsat, int64_t stages);


torch::Tensor hpf4_fused_inter_shsu_forward(
    torch::Tensor x, torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor ntpp, torch::Tensor w,
    torch::Tensor qw, torch::Tensor qgu, torch::Tensor qoff, torch::Tensor scales, torch::Tensor su, torch::Tensor sv, double cb,
    int64_t K, int64_t pad, torch::Tensor A1_tok, torch::Tensor A2, torch::Tensor Y2,
    torch::Tensor S1_tok, torch::Tensor S2, torch::Tensor inv, torch::Tensor nsat, int64_t stages);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("hpf4_fused_inter_shsu_forward", &hpf4_fused_inter_shsu_forward);

  m.def("pack_hpf_gu_interleaved", &pack_hpf_gu_interleaved);
  m.def("hpf4_fused_inter_forward", &hpf4_fused_inter_forward);

  m.def("hpf2_forward", &hpf2_forward);
  m.def("hpf3_forward", &hpf3_forward);
  m.def("hpf4_fused_forward", &hpf4_fused_forward);
}
