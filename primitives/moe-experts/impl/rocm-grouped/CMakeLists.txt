if(LBB_ROCM)
  lbb_implementation(moe_experts_rocm.hip binding.cpp)
  lbb_rocm()
endif()
