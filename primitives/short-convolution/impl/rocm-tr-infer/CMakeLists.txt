if(LBB_ROCM)
  lbb_implementation(short_convolution_rocm.hip binding.cpp)
  lbb_rocm()
endif()
