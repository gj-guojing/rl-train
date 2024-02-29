#include "policy/policy.h"
#include <iostream>

int main() {
    // ����ģ��
    std::string model_path = "../../../022714_real_tip_[0,0.725]_traced.pt";
    Policy policy(model_path);

    // ��������: [j0p, j1p, j2p, j0v, j1v, j2v, x, y, q, vx, vy, wz, j1f, j2f]
    torch::Tensor state = torch::rand({ 1, 14 });
    std::cout << "state: " << state << std::endl;

    // ǰ�򴫲�
    torch::Tensor torque = policy.forward(state);

    // ������
    std::cout << "torque: " << torque << std::endl;
}