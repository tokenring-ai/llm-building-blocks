if(LBB_ROCM)
  lbb_implementation(moe_experts_slender.hip binding.cpp)
  lbb_rocm()
endif()
