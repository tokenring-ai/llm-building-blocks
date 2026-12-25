if(LBB_ROCM)
  lbb_implementation(pooled_latent_attention_rocm.hip binding.cpp)
  lbb_rocm()
endif()
