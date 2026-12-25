if(LBB_ROCM)
  lbb_implementation(attention_residuals_rocm.hip binding.cpp)
  lbb_rocm()
endif()
