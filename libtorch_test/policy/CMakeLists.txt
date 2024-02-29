add_library(policy SHARED 
	"policy.cpp" 
	"policy.h"
	"export.h"
)
target_compile_definitions(policy PRIVATE EXPORT)
target_include_directories(policy 
  PUBLIC 
	"D:/libtorch/include"
	"D:/libtorch/include/torch/csrc/api/include"
)

target_link_directories(policy PUBLIC "D:/libtorch/lib")
target_link_libraries(policy
c10.lib 
libprotobuf.lib 
torch.lib 
torch_cpu.lib
)