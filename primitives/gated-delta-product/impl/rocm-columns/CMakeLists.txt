if(LBB_ROCM)
  lbb_implementation(gated_delta_product.hip binding.cpp)
  lbb_rocm()
endif()
