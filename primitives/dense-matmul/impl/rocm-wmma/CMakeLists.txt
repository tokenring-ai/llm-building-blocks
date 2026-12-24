if(LBB_ROCM)
  lbb_implementation(dense_matmul_rocm.hip binding.cpp)
  lbb_rocm()
endif()
