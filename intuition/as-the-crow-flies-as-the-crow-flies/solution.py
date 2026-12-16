def distance(a, b):
    squared_sum = 0
    for x, y in zip(a,b):
        squared_sum += (x-y)**2
    return squared_sum**0.5
