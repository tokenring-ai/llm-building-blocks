if(LBB_ROCM)
  lbb_implementation(integer_matmul_rocm.hip integer_strips.cpp binding.cpp)
  lbb_rocm()
endif()
