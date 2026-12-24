if(LBB_ROCM)
  lbb_implementation(qwen_sparse_attention_rocm.hip binding.cpp)
  lbb_rocm()
endif()
