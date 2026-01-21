from functools import lru_cache

@lru_cache(maxsize=None)
def bernoulli(i):
  return 1 - sum(binomial(i,k) * (bernoulli(k) / (i-k+1)) for k in range(i))

@lru_cache(maxsize=None)
def binomial(n,k):
  if (k == 0):
    return 1
  elif (n == 0):
    return 0
  return binomial(n-1,k-1) + binomial(n-1,k)
