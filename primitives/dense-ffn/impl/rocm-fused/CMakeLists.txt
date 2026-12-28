if(LBB_ROCM)
  lbb_implementation(dense_ffn_rocm.hip binding.cpp)
  lbb_rocm()
endif()
