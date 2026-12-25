if(LBB_ROCM)
  lbb_implementation(conformer_convolution_rocm.hip binding.cpp)
  lbb_rocm()
endif()
