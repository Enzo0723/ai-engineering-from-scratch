import math
import random
from itertools import combinations


class Vector:
    def __init__(self, components):
        self.components = list(components)
        self.dim = len(self.components)

    def _check_dimension(self, other):
        if self.dim != other.dim:
            raise ValueError(
                f"向量维度不同：{self.dim} 和 {other.dim}"
            )

    def __add__(self, other):
        self._check_dimension(other)
        return Vector([
            a + b
            for a, b in zip(self.components, other.components)
        ])

    def __sub__(self, other):
        self._check_dimension(other)
        return Vector([
            a - b
            for a, b in zip(self.components, other.components)
        ])

    def dot(self, other):
        self._check_dimension(other)
        return sum(
            a * b
            for a, b in zip(self.components, other.components)
        )

    def magnitude(self):
        return math.sqrt(
            sum(x**2 for x in self.components)
        )

    def normalize(self):
        magnitude = self.magnitude()

        if magnitude < 1e-12:
            raise ValueError("零向量不能归一化")

        return Vector([
            x / magnitude
            for x in self.components
        ])

    def cosine_similarity(self, other):
        denominator = self.magnitude() * other.magnitude()

        if denominator < 1e-12:
            raise ValueError("不能计算零向量的余弦相似度")

        return self.dot(other) / denominator

    def angle_between(self, other):
        """
        返回两个向量之间的夹角，单位为度。
        """
        cosine = self.cosine_similarity(other)

        # 避免浮点误差导致 cosine 稍微超过 [-1, 1]
        cosine = max(-1.0, min(1.0, cosine))

        angle_radians = math.acos(cosine)
        return math.degrees(angle_radians)

    def __repr__(self):
        formatted = [
            round(x, 6)
            for x in self.components
        ]
        return f"Vector({formatted})"


class Matrix:
    def __init__(self, rows):
        if not rows or not rows[0]:
            raise ValueError("矩阵不能为空")

        column_count = len(rows[0])

        if any(len(row) != column_count for row in rows):
            raise ValueError("矩阵每一行的长度必须相同")

        self.rows = [
            list(row)
            for row in rows
        ]

        self.shape = (
            len(self.rows),
            column_count,
        )

    def __matmul__(self, other):
        """
        矩阵乘向量，或者矩阵乘矩阵。
        """
        if isinstance(other, Vector):
            if self.shape[1] != other.dim:
                raise ValueError(
                    f"无法相乘：矩阵形状 {self.shape}，"
                    f"向量维度 {other.dim}"
                )

            result = []

            for row in self.rows:
                value = sum(
                    row[j] * other.components[j]
                    for j in range(self.shape[1])
                )
                result.append(value)

            return Vector(result)

        if isinstance(other, Matrix):
            if self.shape[1] != other.shape[0]:
                raise ValueError(
                    f"矩阵形状不匹配："
                    f"{self.shape} 和 {other.shape}"
                )

            result_rows = []

            for i in range(self.shape[0]):
                result_row = []

                for j in range(other.shape[1]):
                    value = sum(
                        self.rows[i][k] * other.rows[k][j]
                        for k in range(self.shape[1])
                    )
                    result_row.append(value)

                result_rows.append(result_row)

            return Matrix(result_rows)

        raise TypeError("只支持矩阵乘向量或矩阵乘矩阵")

    def transpose(self):
        return Matrix([
            [
                self.rows[row][column]
                for row in range(self.shape[0])
            ]
            for column in range(self.shape[1])
        ])

    def rank(self, tolerance=1e-10):
        """
        使用高斯消元计算矩阵的秩。
        """
        matrix = [
            [float(value) for value in row]
            for row in self.rows
        ]

        row_count = self.shape[0]
        column_count = self.shape[1]
        pivot_row = 0
        rank = 0

        for column in range(column_count):
            # 从当前行开始寻找主元
            selected_row = None

            for row in range(pivot_row, row_count):
                if abs(matrix[row][column]) > tolerance:
                    selected_row = row
                    break

            if selected_row is None:
                continue

            # 将主元所在行交换到当前位置
            matrix[pivot_row], matrix[selected_row] = (
                matrix[selected_row],
                matrix[pivot_row],
            )

            # 主元归一化为 1
            pivot_value = matrix[pivot_row][column]

            matrix[pivot_row] = [
                value / pivot_value
                for value in matrix[pivot_row]
            ]

            # 消去其他行的当前列
            for row in range(row_count):
                if row == pivot_row:
                    continue

                factor = matrix[row][column]

                if abs(factor) <= tolerance:
                    continue

                matrix[row] = [
                    matrix[row][j]
                    - factor * matrix[pivot_row][j]
                    for j in range(column_count)
                ]

            pivot_row += 1
            rank += 1

            if pivot_row == row_count:
                break

        return rank

    def __repr__(self):
        return f"Matrix({self.rows})"


def project(vector_a, vector_b):
    """
    将向量 a 投影到向量 b 上。
    """
    denominator = vector_b.dot(vector_b)

    if abs(denominator) < 1e-12:
        raise ValueError("不能投影到零向量上")

    scalar = vector_a.dot(vector_b) / denominator

    return Vector([
        scalar * component
        for component in vector_b.components
    ])


def gram_schmidt(vectors):
    """
    将线性无关向量转换为标准正交向量。
    """
    orthonormal = []

    for vector in vectors:
        working_vector = Vector(vector.components)

        for unit_vector in orthonormal:
            projection = project(
                working_vector,
                unit_vector,
            )
            working_vector = working_vector - projection

        if working_vector.magnitude() < 1e-10:
            print(f"跳过线性相关向量：{vector}")
            continue

        orthonormal.append(
            working_vector.normalize()
        )

    return orthonormal


def exercise_1():
    print("\n=== 练习1：两个向量之间的夹角 ===")

    a = Vector([1, 0])
    b = Vector([0, 1])
    c = Vector([1, 1])

    print(f"a = {a}")
    print(f"b = {b}")
    print(f"a 与 b 的夹角：{a.angle_between(b):.2f}°")
    print(f"a 与 c 的夹角：{a.angle_between(c):.2f}°")


def exercise_2():
    print("\n=== 练习2：二维缩放矩阵 ===")

    scaling_matrix = Matrix([
        [2, 0],
        [0, 3],
    ])

    original = Vector([1, 1])
    scaled = scaling_matrix @ original

    print(f"缩放矩阵：{scaling_matrix}")
    print(f"原向量：{original}")
    print(f"缩放结果：{scaled}")


def exercise_3():
    print("\n=== 练习3：寻找最相似的单词向量 ===")

    random.seed(42)

    word_vectors = {
        f"word_{index}": Vector([
            random.gauss(0, 1)
            for _ in range(50)
        ])
        for index in range(5)
    }

    similarities = []

    for (name_a, vector_a), (name_b, vector_b) in combinations(
        word_vectors.items(),
        2,
    ):
        similarity = vector_a.cosine_similarity(vector_b)

        similarities.append((
            similarity,
            name_a,
            name_b,
        ))

        print(
            f"{name_a} 与 {name_b}："
            f"{similarity:.6f}"
        )

    best_similarity, best_a, best_b = max(
        similarities,
        key=lambda item: item[0],
    )

    print(
        f"\n最相似的一对：{best_a} 和 {best_b}"
    )
    print(
        f"余弦相似度：{best_similarity:.6f}"
    )


def exercise_4():
    print("\n=== 练习4：验证 Gram-Schmidt ===")

    input_vectors = [
        Vector([1, 0, 0]),
        Vector([1, 1, 0]),
        Vector([1, 1, 1]),
    ]

    basis = gram_schmidt(input_vectors)

    print("标准正交基：")

    for index, vector in enumerate(basis):
        print(
            f"u{index + 1} = {vector}, "
            f"长度 = {vector.magnitude():.10f}"
        )

    print("\n两两点积：")

    all_valid = True

    for i, j in combinations(range(len(basis)), 2):
        dot_product = basis[i].dot(basis[j])

        print(
            f"u{i + 1} · u{j + 1} = "
            f"{dot_product:.10f}"
        )

        if abs(dot_product) > 1e-10:
            all_valid = False

    for vector in basis:
        if abs(vector.magnitude() - 1.0) > 1e-10:
            all_valid = False

    print(f"\n是否标准正交：{all_valid}")


def exercise_5():
    print("\n=== 练习5：构造秩为2的3×3矩阵 ===")

    matrix = Matrix([
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 2],
    ])

    calculated_rank = matrix.rank()

    print(f"矩阵：{matrix}")
    print(f"矩阵形状：{matrix.shape}")
    print(f"矩阵的秩：{calculated_rank}")

    print(
        "第三列等于第一列加第二列，"
        "因此只有两个线性无关的列向量。"
    )
    print(
        "这些列向量在三维空间中张成一个平面："
        "z = x + y。"
    )


def exercise_6():
    print("\n=== 练习6：向量投影 ===")

    a = Vector([1, 2, 3])
    b = Vector([1, 1, 1])

    projection = project(a, b)
    residual = a - projection

    print(f"a = {a}")
    print(f"b = {b}")
    print(f"a 在 b 上的投影：{projection}")
    print(f"残差：{residual}")
    print(
        f"残差与 b 的点积："
        f"{residual.dot(b):.10f}"
    )

    print(
        "投影 [2, 2, 2] 是向量 a "
        "在直线 x = y = z 方向上的分量。"
    )


def main():
    exercise_1()
    exercise_2()
    exercise_3()
    exercise_4()
    exercise_5()
    exercise_6()


if __name__ == "__main__":
    main()
