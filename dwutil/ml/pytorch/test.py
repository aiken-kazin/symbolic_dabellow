#!/bin/python3
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {device}")

