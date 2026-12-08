import torch
exec(open('bench/kernels/mpp/try_mpp.py').read().split('lib = torch')[0])
lib = torch.mps.compile_shader(SRC)
M, K, N = 64, 32, 32
A = torch.zeros(M, K, device="mps", dtype=torch.half); W = torch.zeros(N, K, device="mps", dtype=torch.half)
A[0, 0] = 1; W[5, 0] = 1    # C[0,5] should be 1
C = torch.zeros(M, N, device="mps")
lib.mm_nt(A, W, C, [M, N, K], threads=(128, 1, 1), group_size=(128, 1, 1))
print(C.nonzero().tolist(), C[C != 0].tolist())
A.zero_(); W.zero_(); A[3, 7] = 1; W[9, 7] = 2   # C[3,9]=2
C.zero_(); lib.mm_nt(A, W, C, [M, N, K], threads=(128, 1, 1), group_size=(128, 1, 1)); print(C.nonzero().tolist(), C[C != 0].tolist())
A = torch.randn(M, K, device="mps", dtype=torch.half); W = torch.randn(N, K, device="mps", dtype=torch.half)
C.zero_(); lib.mm_nt(A, W, C, [M, N, K], threads=(128, 1, 1), group_size=(128, 1, 1))
print("rand err", (C - A.float() @ W.float().t()).abs().max().item())
