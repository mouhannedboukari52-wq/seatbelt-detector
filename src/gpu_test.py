import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

x = torch.rand(1000, 1000, device=device)
y = torch.rand(1000, 1000, device=device)

result = x @ y

print("Result:", result.shape)
print("Successful GPU computation!")