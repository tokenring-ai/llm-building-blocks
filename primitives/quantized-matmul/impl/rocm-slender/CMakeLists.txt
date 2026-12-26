if(LBB_ROCM)
  lbb_implementation(quantized_rows_slender.hip binding.cpp)
  lbb_rocm()
endif()
