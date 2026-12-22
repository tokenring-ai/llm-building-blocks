if(LBB_VULKAN)
  lbb_implementation(binding.cpp)
  lbb_vulkan_shader(sinkhorn_post sinkhorn_post.comp)
endif()
