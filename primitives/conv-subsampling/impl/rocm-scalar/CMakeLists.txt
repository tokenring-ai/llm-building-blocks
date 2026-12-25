if(LBB_ROCM)
  lbb_implementation(conv_subsampling_rocm.hip binding.cpp)
  lbb_rocm()
endif()
