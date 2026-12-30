if(LBB_ROCM)
  lbb_implementation(lora_add_rocm.hip binding.cpp)
  lbb_rocm()
endif()
