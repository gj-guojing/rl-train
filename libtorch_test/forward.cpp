auto device = torch::kCPU;
std::string model_path = "1204_25f_traced.pt";
auto module = torch::jit::load(model_path, device);

// 输入数据
torch::Tensor input = torch::rand({ 1, 12 });
std::cout << "Model Input: " << input << std::endl;

// 前向传播
at::Tensor output = module.forward({ input }).toTensor();

// 输出结果
std::cout << "Model Output: " << output << std::endl;
