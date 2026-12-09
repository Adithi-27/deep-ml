import math

def sigmoid(z: float) -> float:
    if z >= 0:
        result = 1/ (1+math.exp(-z))
    else:
        ez = math.exp(z)
        result = ez / (1 + ez)
    return round(result, 4)