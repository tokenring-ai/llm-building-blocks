if(LBB_ROCM)
  lbb_implementation(quantized_matmul_rocm.hip binding.cpp)
  lbb_rocm()
endif()
