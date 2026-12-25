if(LBB_ROCM)
  lbb_implementation(wide_residual_rocm.hip binding.cpp)
  lbb_rocm()
endif()
