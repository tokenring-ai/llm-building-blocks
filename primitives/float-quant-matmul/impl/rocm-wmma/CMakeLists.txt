if(LBB_ROCM)
  lbb_implementation(float_quant_matmul_rocm.hip binding.cpp)
  lbb_rocm()
endif()
