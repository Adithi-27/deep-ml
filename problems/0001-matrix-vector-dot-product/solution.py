def matrix_dot_vector(a: list[list[int|float]], b: list[int|float]) -> list[int|float]:
	# check if matrix columns match or not
	if len(a[0]) != len(b):
		return -1
	result = []

	# compare dot products for each row
	for row in a:
		dot_product = 0
		for i in range(len(b)):
			dot_product += row[i] *b[i]
		result.append(dot_product)
	return result
