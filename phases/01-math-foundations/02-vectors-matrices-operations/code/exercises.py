import random

import numpy as np


class Matrix:
    def __init__(self, data):
        if not data or not data[0]:
            raise ValueError("矩阵不能为空")

        column_count = len(data[0])

        if any(len(row) != column_count for row in data):
            raise ValueError("矩阵每一行的长度必须相同")

        self.data = [
            [float(value) for value in row]
            for row in data
        ]

        self.rows = len(self.data)
        self.cols = column_count
        self.shape = (self.rows, self.cols)

    def __repr__(self):
        lines = []

        for row in self.data:
            formatted = ", ".join(
                f"{value:10.6f}"
                for value in row
            )
            lines.append(f"[{formatted}]")

        return "\n".join(lines)

    def _check_same_shape(self, other):
        if self.shape != other.shape:
            raise ValueError(
                f"矩阵形状不同：{self.shape} 和 {other.shape}"
            )

    def __add__(self, other):
        self._check_same_shape(other)

        return Matrix([
            [
                self.data[i][j] + other.data[i][j]
                for j in range(self.cols)
            ]
            for i in range(self.rows)
        ])

    def __sub__(self, other):
        self._check_same_shape(other)

        return Matrix([
            [
                self.data[i][j] - other.data[i][j]
                for j in range(self.cols)
            ]
            for i in range(self.rows)
        ])

    def scalar_multiply(self, scalar):
        return Matrix([
            [
                self.data[i][j] * scalar
                for j in range(self.cols)
            ]
            for i in range(self.rows)
        ])

    def element_wise_multiply(self, other):
        self._check_same_shape(other)

        return Matrix([
            [
                self.data[i][j] * other.data[i][j]
                for j in range(self.cols)
            ]
            for i in range(self.rows)
        ])

    def matmul(self, other):
        if self.cols != other.rows:
            raise ValueError(
                "矩阵无法相乘："
                f"{self.shape} @ {other.shape}，"
                f"中间维度 {self.cols} != {other.rows}"
            )

        result = []

        for i in range(self.rows):
            result_row = []

            for j in range(other.cols):
                value = sum(
                    self.data[i][k] * other.data[k][j]
                    for k in range(self.cols)
                )
                result_row.append(value)

            result.append(result_row)

        return Matrix(result)

    def __matmul__(self, other):
        return self.matmul(other)

    def transpose(self):
        return Matrix([
            [
                self.data[row][column]
                for row in range(self.rows)
            ]
            for column in range(self.cols)
        ])

    def minor(self, excluded_row, excluded_column):
        """
        删除指定行和列，返回余子矩阵。
        """
        return Matrix([
            [
                self.data[row][column]
                for column in range(self.cols)
                if column != excluded_column
            ]
            for row in range(self.rows)
            if row != excluded_row
        ])

    def determinant(self):
        if self.rows != self.cols:
            raise ValueError("只有方阵才能计算行列式")

        if self.shape == (1, 1):
            return self.data[0][0]

        if self.shape == (2, 2):
            a, b = self.data[0]
            c, d = self.data[1]
            return a * d - b * c

        determinant_value = 0.0

        # 沿第一行进行拉普拉斯展开
        for column in range(self.cols):
            sign = (-1) ** column
            sub_determinant = self.minor(
                0,
                column,
            ).determinant()

            determinant_value += (
                sign
                * self.data[0][column]
                * sub_determinant
            )

        return determinant_value

    def cofactor_matrix(self):
        """
        计算代数余子式矩阵。
        """
        if self.rows != self.cols:
            raise ValueError("只有方阵才有代数余子式矩阵")

        result = []

        for row in range(self.rows):
            result_row = []

            for column in range(self.cols):
                sign = (-1) ** (row + column)
                minor_determinant = self.minor(
                    row,
                    column,
                ).determinant()

                result_row.append(
                    sign * minor_determinant
                )

            result.append(result_row)

        return Matrix(result)

    def inverse_2x2(self):
        if self.shape != (2, 2):
            raise ValueError("inverse_2x2 只支持二阶矩阵")

        determinant_value = self.determinant()

        if abs(determinant_value) < 1e-12:
            raise ValueError(
                "矩阵是奇异矩阵，行列式为零，不存在逆矩阵"
            )

        a, b = self.data[0]
        c, d = self.data[1]

        return Matrix([
            [
                d / determinant_value,
                -b / determinant_value,
            ],
            [
                -c / determinant_value,
                a / determinant_value,
            ],
        ])

    def inverse_3x3(self):
        """
        使用伴随矩阵法计算三阶逆矩阵：

        A^-1 = adj(A) / det(A)
        """
        if self.shape != (3, 3):
            raise ValueError("inverse_3x3 只支持三阶矩阵")

        determinant_value = self.determinant()

        if abs(determinant_value) < 1e-12:
            raise ValueError(
                "矩阵是奇异矩阵，行列式为零，不存在逆矩阵"
            )

        cofactor = self.cofactor_matrix()
        adjugate = cofactor.transpose()

        return adjugate.scalar_multiply(
            1.0 / determinant_value
        )

    @staticmethod
    def identity(size):
        return Matrix([
            [
                1.0 if row == column else 0.0
                for column in range(size)
            ]
            for row in range(size)
        ])


def maximum_error(actual, expected):
    """
    计算两个同形矩阵对应元素的最大绝对误差。
    """
    actual._check_same_shape(expected)

    return max(
        abs(
            actual.data[row][column]
            - expected.data[row][column]
        )
        for row in range(actual.rows)
        for column in range(actual.cols)
    )


def relu(matrix):
    return Matrix([
        [
            max(0.0, value)
            for value in row
        ]
        for row in matrix.data
    ])


def random_matrix(rows, columns):
    return Matrix([
        [
            random.uniform(-1.0, 1.0)
            for _ in range(columns)
        ]
        for _ in range(rows)
    ])


def exercise_1():
    print("\n" + "=" * 60)
    print("练习1：验证二阶逆矩阵")
    print("=" * 60)

    matrices = [
        Matrix([
            [1, 2],
            [3, 4],
        ]),
        Matrix([
            [4, 7],
            [2, 6],
        ]),
        Matrix([
            [2, 0],
            [0, 5],
        ]),
    ]

    identity = Matrix.identity(2)

    for index, matrix in enumerate(matrices, start=1):
        inverse = matrix.inverse_2x2()
        product = matrix @ inverse
        error = maximum_error(product, identity)

        print(f"\n矩阵 A{index}：")
        print(matrix)

        print(f"det(A{index}) = {matrix.determinant():.6f}")

        print(f"A{index} 的逆矩阵：")
        print(inverse)

        print(f"A{index} @ A{index}^-1：")
        print(product)

        print(f"与单位矩阵的最大误差：{error:.12f}")

    print("\n测试行列式为零的矩阵：")

    singular = Matrix([
        [1, 2],
        [2, 4],
    ])

    print(singular)
    print(f"det = {singular.determinant():.6f}")

    try:
        singular.inverse_2x2()
    except ValueError as error:
        print(f"正确捕获错误：{error}")


def exercise_2():
    print("\n" + "=" * 60)
    print("练习2：使用伴随矩阵法计算三阶逆矩阵")
    print("=" * 60)

    matrix = Matrix([
        [1, 2, 3],
        [0, 1, 4],
        [5, 6, 0],
    ])

    print("\n原矩阵 A：")
    print(matrix)

    determinant_value = matrix.determinant()
    print(f"\ndet(A) = {determinant_value:.6f}")

    cofactor = matrix.cofactor_matrix()
    print("\n代数余子式矩阵：")
    print(cofactor)

    adjugate = cofactor.transpose()
    print("\n伴随矩阵：")
    print(adjugate)

    inverse = matrix.inverse_3x3()
    print("\n手写算法得到的逆矩阵：")
    print(inverse)

    product = matrix @ inverse
    print("\nA @ A^-1：")
    print(product)

    identity = Matrix.identity(3)
    identity_error = maximum_error(product, identity)

    print(
        "\n与单位矩阵的最大误差："
        f"{identity_error:.12f}"
    )

    # 使用 NumPy 验证
    numpy_matrix = np.array(
        matrix.data,
        dtype=float,
    )

    numpy_inverse = np.linalg.inv(numpy_matrix)

    print("\nNumPy 得到的逆矩阵：")
    print(numpy_inverse)

    difference = np.max(
        np.abs(
            np.array(inverse.data)
            - numpy_inverse
        )
    )

    print(
        "\n手写结果与 NumPy 的最大误差："
        f"{difference:.12f}"
    )


def exercise_3():
    print("\n" + "=" * 60)
    print("练习3：构建两层神经网络")
    print("=" * 60)

    random.seed(42)

    # 输入：3个特征，使用列向量表示
    inputs = Matrix([
        [0.5],
        [0.8],
        [0.2],
    ])

    # 第一层：3个输入 -> 4个隐藏单元
    weights_1 = random_matrix(4, 3)
    bias_1 = random_matrix(4, 1)

    # 第二层：4个隐藏单元 -> 2个输出
    weights_2 = random_matrix(2, 4)
    bias_2 = random_matrix(2, 1)

    hidden_pre_activation = (
        weights_1 @ inputs
    ) + bias_1

    hidden = relu(hidden_pre_activation)

    output_pre_activation = (
        weights_2 @ hidden
    ) + bias_2

    output = relu(output_pre_activation)

    print("\n各个矩阵的形状：")
    print(f"输入 x：       {inputs.shape}")
    print(f"第一层权重 W1：{weights_1.shape}")
    print(f"第一层偏置 b1：{bias_1.shape}")
    print(f"隐藏层 h：     {hidden.shape}")
    print(f"第二层权重 W2：{weights_2.shape}")
    print(f"第二层偏置 b2：{bias_2.shape}")
    print(f"最终输出 y：   {output.shape}")

    print("\n输入：")
    print(inputs)

    print("\n隐藏层激活前：")
    print(hidden_pre_activation)

    print("\n隐藏层经过 ReLU 后：")
    print(hidden)

    print("\n输出层激活前：")
    print(output_pre_activation)

    print("\n最终输出：")
    print(output)

    assert inputs.shape == (3, 1)
    assert weights_1.shape == (4, 3)
    assert bias_1.shape == (4, 1)
    assert hidden.shape == (4, 1)
    assert weights_2.shape == (2, 4)
    assert bias_2.shape == (2, 1)
    assert output.shape == (2, 1)

    print("\n所有形状检查均已通过。")


def main():
    exercise_1()
    exercise_2()
    exercise_3()


if __name__ == "__main__":
    main()
