// 404-dani: verify the MTP drafter's runner-up tokens as a tree (TreePlan16), as the R9700 path does, on sm_86 too.
// STRATA_RTX30_Q4_MTP_TREE=1 (with STRATA_RTX30_Q4=1).  Greedy requests only; the verifier decides every token, so the
// text is the verifier's own.  Include <cuda_runtime.h> first (rtx30_q4.hpp).
#pragma once
#include "strata/core/r9700_q4_draft.hpp"
#include "strata/core/rtx30_q4.hpp"

namespace strata::core {
inline bool rtx30_mtp_tree() {
#ifdef STRATA_RTX30_CUDA
    return rtx30_q4_feature_exact("STRATA_RTX30_Q4_MTP_TREE", false);
#else
    return false;
#endif
}
inline bool mtp_tree_on() { return r9700_q4_draft_part("STRATA_R9700_Q4_MTP_TREE", false) || rtx30_mtp_tree(); }
}  // namespace strata::core
