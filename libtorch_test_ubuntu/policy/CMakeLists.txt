add_library(policy SHARED
    "policy.cpp" 
    "policy.h"
)

# find_package(Torch REQUIRED)
# set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

# target_compile_features(policy PUBLIC cxx_range_for)
# target_link_libraries(policy ${TORCH_LIBRARIES})

# set_property(TARGET policy PROPERTY CXX_STANDARD 17)