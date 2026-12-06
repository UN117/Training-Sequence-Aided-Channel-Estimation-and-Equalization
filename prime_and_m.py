import math

def is_prime(n: int) -> bool:
    if n < 2:  # not smaller than 2
        return False
    if n == 2:  # not 2
        return True
    if n % 2 == 0:  # not even numbers
        return False
    for i in range(3, int(math.isqrt(n)) + 1, 2):
        if n % i == 0:
            return False
    return True

def is_mersenne_number(n: int) -> bool:
    """judge if n is form of 2^m - 1"""
    return n > 0 and (n & (n + 1)) == 0

# 100 ~ 1000
lower, upper = 100, 1000

mersenne_list = []
legendre_list = []

for n in range(lower, upper + 1):
    if is_mersenne_number(n):
        mersenne_list.append(n)
    if n % 2 == 1 and is_prime(n):
        legendre_list.append(n)

both = sorted(set(mersenne_list) & set(legendre_list))
print("\nNumbers which satisfy being prime and form of 2^m - 1:")
print(both)