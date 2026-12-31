if(LBB_ROCM)
  lbb_implementation(moe_experts_one_launch.hip binding.cpp)
  lbb_rocm()
endif()
