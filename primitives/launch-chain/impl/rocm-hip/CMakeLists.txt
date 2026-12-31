if(LBB_ROCM)
  lbb_implementation(chain.hip binding.cpp)
  lbb_rocm()
endif()
