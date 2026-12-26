if(LBB_ROCM)
  lbb_implementation(ngram_memory_rocm.hip binding.cpp)
  lbb_rocm()
endif()
