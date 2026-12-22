if(LBB_ROCM)
  lbb_implementation(sparse_index_rocm.hip binding.cpp)
  lbb_rocm()
endif()
