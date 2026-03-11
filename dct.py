#!/usr/bin/env python3
"""Discrete Cosine Transform (DCT-II/III) — zero dependencies."""
import math

def dct(signal):
    N = len(signal)
    return [sum(signal[n]*math.cos(math.pi*k*(2*n+1)/(2*N)) for n in range(N)) * (2/N)**0.5 * (1/2**0.5 if k==0 else 1) for k in range(N)]

def idct(coeffs):
    N = len(coeffs)
    return [sum(coeffs[k]*(1/2**0.5 if k==0 else 1)*math.cos(math.pi*k*(2*n+1)/(2*N)) for k in range(N)) * (2/N)**0.5 for n in range(N)]

def dct2d(matrix):
    rows = [dct(row) for row in matrix]
    cols = list(zip(*rows))
    return [list(x) for x in zip(*[dct(list(col)) for col in cols])]

def test():
    sig = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    coeffs = dct(sig)
    recovered = idct(coeffs)
    for a, b in zip(sig, recovered):
        assert abs(a-b) < 1e-10, f"{a} != {b}"
    # Energy compaction: first coeff should dominate
    assert abs(coeffs[0]) > abs(coeffs[-1])
    print(f"DCT coefficients: {[f'{c:.2f}' for c in coeffs]}")
    print(f"Roundtrip error: {max(abs(a-b) for a,b in zip(sig, recovered)):.2e}")
    print("All tests passed!")

if __name__ == "__main__": test()
