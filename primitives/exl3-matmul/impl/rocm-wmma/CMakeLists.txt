if(LBB_ROCM)
  lbb_implementation(exl3_matmul_rocm.hip binding.cpp)
  lbb_rocm()
endif()
