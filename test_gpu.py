import torch

print("cuda_available:", torch.cuda.is_available())
device = "cuda" if torch.cuda.is_available() else "cpu"

x = torch.randn(1024, 1024, device=device)
y = torch.randn(1024, 1024, device=device)
z = x @ y
print("OK, device:", device, "result shape:", z.shape)
