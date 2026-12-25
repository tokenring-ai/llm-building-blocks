if(LBB_ROCM)
  lbb_implementation(scaled_convolution_rocm.hip binding.cpp)
  lbb_rocm()
endif()
