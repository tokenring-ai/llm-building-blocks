if(LBB_VULKAN)
  lbb_implementation(binding.cpp)
  lbb_vulkan_shader(delta gated_delta_product.comp)
endif()
