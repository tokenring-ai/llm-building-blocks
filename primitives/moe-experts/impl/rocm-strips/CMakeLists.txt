if(LBB_ROCM)
  lbb_implementation(moe_experts_strips.hip strips.cpp binding.cpp)
  lbb_rocm()
endif()
