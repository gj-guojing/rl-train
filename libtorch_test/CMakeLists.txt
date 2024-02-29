cmake_minimum_required(VERSION 3.12)

project(libtorch_test)

set(CMAKE_CXX_STANDARD 17)

add_executable(main main.cpp)

target_include_directories(main 
  PUBLIC 
	"D:/libtorch/include"
	"D:/libtorch/include/torch/csrc/api/include"
  PRIVATE
    "policy"
)

add_subdirectory(policy)

target_link_directories(main PUBLIC "D:/libtorch/lib")
target_link_libraries(main
c10.lib 
libprotobuf.lib 
torch.lib 
torch_cpu.lib
policy
)

add_custom_command(TARGET main POST_BUILD 
               COMMAND ${CMAKE_COMMAND} -E copy_if_different
               $<TARGET_FILE:policy>              
               $<TARGET_FILE_DIR:main>)
