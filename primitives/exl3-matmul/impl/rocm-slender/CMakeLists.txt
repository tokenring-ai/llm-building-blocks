if(LBB_ROCM)
  lbb_implementation(exl3_experts_rocm.hip binding.cpp)
  lbb_rocm()
endif()
