def between(square, fx, fy):
    # For surrounding Pixels
    top_left = square[0][0]
    top_right = square[0][1]
    bottom_left = square[1][0]
    bottom_right = square[1][1]

    # Interpolate Horizontally
    T = (1-fx)*top_left + fx*top_right
    B = (1-fx)*bottom_left + fx*bottom_right

    # Interpolate Vertically
    result = (1-fy)*T + fy*B
    return result
