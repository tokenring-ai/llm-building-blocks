if(LBB_ROCM)
  lbb_implementation(gyro_matmul_rocm.hip binding.cpp)
  lbb_rocm()
endif()
