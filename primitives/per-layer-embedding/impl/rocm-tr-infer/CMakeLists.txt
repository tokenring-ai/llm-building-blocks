if(LBB_ROCM)
  lbb_implementation(per_layer_embedding_rocm.hip binding.cpp)
  lbb_rocm()
endif()
