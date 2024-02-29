#include "export.h"

#include "torch/torch.h"
#include "torch/script.h"

class POLICY_API Policy {
public:
    Policy(const std::string& model_path);
    torch::Tensor forward(torch::Tensor& state);

private:
    torch::jit::script::Module model;
    const int MAX_TORQUE = 10;
};
