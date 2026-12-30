if(LBB_ROCM)
  lbb_implementation(bnb4_matmul_rocm.hip bnb4_strips.cpp binding.cpp)
  lbb_rocm()
endif()
