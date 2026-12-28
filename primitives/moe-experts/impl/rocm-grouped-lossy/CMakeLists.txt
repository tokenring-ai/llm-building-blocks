if(LBB_ROCM)
  lbb_implementation(moe_experts_lossy.hip binding.cpp)
  lbb_rocm()
endif()
