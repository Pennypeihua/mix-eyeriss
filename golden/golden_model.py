# golden_model.py
# Python reference for the reconfigurable INT8/FP16 MAC.
# Each hardware module in rtl/mac/ has a corresponding function here.

def mult_2x2(a: int, b: int) -> int:
    """2-bit unsigned × 2-bit unsigned, 4-bit result."""
    assert 0 <= a < 4 and 0 <= b < 4, f"out of range: a={a}, b={b}"
    return (a * b) & 0xF


def mult_int8_unsigned(a: int, b: int) -> int:
    """
    8-bit × 8-bit unsigned, 16-bit result.
    Decompose each operand into four 2-bit groups:
        A = A3·2^6 + A2·2^4 + A1·2^2 + A0
        B = B3·2^6 + B2·2^4 + B1·2^2 + B0
    Then
        A × B = Σ_{i,j} (A_i × B_j) · 2^(2(i+j))
    which is 16 partial products from mult_2x2, each 4-bit, shifted
    by 0, 2, 4, 6, 8, 10, 12 bits.
    """
    assert 0 <= a < 256 and 0 <= b < 256
    A = [(a >> (2 * i)) & 0x3 for i in range(4)]
    B = [(b >> (2 * j)) & 0x3 for j in range(4)]
    total = 0
    for i in range(4):
        for j in range(4):
            pp = mult_2x2(A[i], B[j])
            total += pp << (2 * (i + j))
    return total & 0xFFFF


def mult_int8_signed(a: int, b: int) -> int:
    """
    8-bit × 8-bit signed, 16-bit two's-complement result.
    Thin wrapper: convert to unsigned magnitude + sign, use the
    unsigned path, then re-apply sign.
    Alternative: full Baugh-Wooley directly on the 2×2 grid.
    For Day 5 we take the simple wrapper; revisit if Devic 2021
    specifies a different signed strategy.
    """
    assert -128 <= a < 128 and -128 <= b < 128
    sign = (a < 0) ^ (b < 0)
    mag = mult_int8_unsigned(abs(a), abs(b))
    val = -mag if sign else mag
    return val & 0xFFFF   # two's complement in 16 bits


if __name__ == "__main__":
    # smoke test: exhaustive 2x2
    for a in range(4):
        for b in range(4):
            assert mult_2x2(a, b) == a * b
    print("mult_2x2 exhaustive: PASS (16 cases)")

    # random INT8 unsigned
    import random
    random.seed(0)
    for _ in range(1000):
        a = random.randint(0, 255)
        b = random.randint(0, 255)
        assert mult_int8_unsigned(a, b) == a * b
    print("mult_int8_unsigned random: PASS (1000 cases)")

    # random INT8 signed
    for _ in range(1000):
        a = random.randint(-128, 127)
        b = random.randint(-128, 127)
        exp = (a * b) & 0xFFFF
        got = mult_int8_signed(a, b)
        assert got == exp, f"a={a} b={b} got={got:04x} exp={exp:04x}"
    print("mult_int8_signed random: PASS (1000 cases)")