if(LBB_ROCM)
  lbb_implementation(attention_input_rocm.hip binding.cpp)
  lbb_rocm()
endif()
