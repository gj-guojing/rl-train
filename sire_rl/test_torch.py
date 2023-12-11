import torch   
print(torch.__version__)
# '1.8.0'   
print(torch.cuda.is_available())  
# True   
print(torch.cuda.device(0))   
# <torch.cuda.device object at 0x0000014CCCDD4788>
print(torch.cuda.device_count()) 
# 1
print(torch.cuda.get_device_name(0))
# 'GeForce GTX 1650'  