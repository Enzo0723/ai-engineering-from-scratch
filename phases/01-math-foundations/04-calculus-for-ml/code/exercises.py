"""
阶段 1，第 4 课：面向机器学习的微积分练习

练习内容：

1. 使用 numerical_derivative 两次计算二阶导数；
2. 使用梯度下降寻找二维函数的最小值；
3. 为梯度下降加入动量，并比较收敛速度。
"""

import math


# ============================================================
# 通用数值求导函数
# ============================================================

def numerical_derivative(function, x, h=1e-4):
    """
    使用中心差分法计算函数在 x 处的一阶导数。

    数学公式：

                    f(x+h) - f(x-h)
        f'(x) ≈    -----------------
                           2h

    参数：
        function：需要求导的函数；
        x：求导位置；
        h：一个很小的数，用于近似无穷小变化量。

    为什么使用中心差分？

    也可以使用：

        (f(x+h) - f(x)) / h

    但中心差分同时使用 x 左右两侧的信息，
    通常拥有更小的近似误差。
    """

    value_plus = function(x + h)
    value_minus = function(x - h)

    return (
        value_plus - value_minus
    ) / (2.0 * h)


def numerical_second_derivative(function, x, h=1e-4):
    """
    使用 numerical_derivative 两次计算二阶导数。

    假设：

        g(x) = f'(x)

    那么：

        f''(x) = g'(x)

    这里先定义 first_derivative(value)，
    它使用 numerical_derivative 近似 f'(value)。

    然后再对 first_derivative 求一次数值导数，
    得到 f''(x)。
    """

    def first_derivative(value):
        return numerical_derivative(
            function,
            value,
            h,
        )

    return numerical_derivative(
        first_derivative,
        x,
        h,
    )


# ============================================================
# 练习1：二阶数值导数
# ============================================================

def exercise_1():
    """
    验证 x^3 在 x=2 处的二阶导数为12。

    原函数：

        f(x) = x^3

    一阶导数：

        f'(x) = 3x^2

    二阶导数：

        f''(x) = 6x

    当 x=2：

        f''(2) = 6×2 = 12
    """

    print("\n" + "=" * 70)
    print("练习1：使用两次数值求导计算二阶导数")
    print("=" * 70)

    def cubic(x):
        """三次函数 f(x)=x^3。"""
        return x**3

    x = 2.0

    # 数值计算一阶导数。
    numerical_first = numerical_derivative(
        cubic,
        x,
    )

    # 数值计算二阶导数。
    numerical_second = numerical_second_derivative(
        cubic,
        x,
    )

    # 解析导数，用于验证数值结果。
    analytical_first = 3 * x**2
    analytical_second = 6 * x

    first_error = abs(
        numerical_first - analytical_first
    )

    second_error = abs(
        numerical_second - analytical_second
    )

    print(f"\n函数：f(x) = x³")
    print(f"求导位置：x = {x}")

    print("\n一阶导数：")
    print(
        f"  数值结果：{numerical_first:.10f}"
    )
    print(
        f"  解析结果：{analytical_first:.10f}"
    )
    print(
        f"  绝对误差：{first_error:.10e}"
    )

    print("\n二阶导数：")
    print(
        f"  数值结果：{numerical_second:.10f}"
    )
    print(
        f"  解析结果：{analytical_second:.10f}"
    )
    print(
        f"  绝对误差：{second_error:.10e}"
    )

    # 数值微分存在浮点误差，因此不要求完全相等。
    assert second_error < 1e-4

    print("\n验证通过：x³ 在 x=2 处的二阶导数约等于12。")


# ============================================================
# 练习2：二维梯度下降
# ============================================================

def objective_2d(x, y):
    """
    需要最小化的二维函数：

        f(x,y) = (x-3)^2 + (y+1)^2

    这是一个碗形函数。

    它由两个平方项组成，因此函数值永远不会小于0。

    当：

        x-3 = 0
        y+1 = 0

    即：

        x = 3
        y = -1

    时函数取得最小值0。
    """

    return (x - 3.0) ** 2 + (y + 1.0) ** 2


def gradient_2d(x, y):
    """
    计算 objective_2d 的解析梯度。

    原函数：

        f(x,y) = (x-3)^2 + (y+1)^2

    对x求偏导：

        df/dx = 2(x-3)

    对y求偏导：

        df/dy = 2(y+1)

    梯度向量：

        grad f = [2(x-3), 2(y+1)]
    """

    derivative_x = 2.0 * (x - 3.0)
    derivative_y = 2.0 * (y + 1.0)

    return derivative_x, derivative_y


def numerical_gradient_2d(function, x, y, h=1e-4):
    """
    使用中心差分计算二维函数的数值梯度。

    对x的偏导：

        df/dx ≈
        [f(x+h,y)-f(x-h,y)] / (2h)

    对y的偏导：

        df/dy ≈
        [f(x,y+h)-f(x,y-h)] / (2h)

    这个函数用于验证解析梯度是否正确。
    """

    derivative_x = (
        function(x + h, y)
        - function(x - h, y)
    ) / (2.0 * h)

    derivative_y = (
        function(x, y + h)
        - function(x, y - h)
    ) / (2.0 * h)

    return derivative_x, derivative_y


def exercise_2():
    """
    从 (0,0) 开始，通过梯度下降寻找函数最小值。

    更新公式：

        x_new = x_old - learning_rate * df/dx
        y_new = y_old - learning_rate * df/dy
    """

    print("\n" + "=" * 70)
    print("练习2：使用梯度下降寻找二维函数的最小值")
    print("=" * 70)

    # 初始位置由题目指定为 (0,0)。
    x = 0.0
    y = 0.0

    # 学习率控制每次更新的步长。
    learning_rate = 0.1

    # 运行50次参数更新。
    number_of_steps = 50

    print("\n目标函数：")
    print("  f(x,y) = (x-3)² + (y+1)²")
    print("理论最小点：(3,-1)")
    print(f"初始点：({x},{y})")
    print(f"学习率：{learning_rate}")

    # 在初始点比较解析梯度和数值梯度。
    analytical_gradient = gradient_2d(x, y)

    numerical_gradient = numerical_gradient_2d(
        objective_2d,
        x,
        y,
    )

    print("\n初始点梯度检查：")
    print(
        "  解析梯度："
        f"({analytical_gradient[0]:.8f}, "
        f"{analytical_gradient[1]:.8f})"
    )
    print(
        "  数值梯度："
        f"({numerical_gradient[0]:.8f}, "
        f"{numerical_gradient[1]:.8f})"
    )

    print("\n迭代过程：")
    print(
        f"{'step':>5} "
        f"{'x':>12} "
        f"{'y':>12} "
        f"{'loss':>16}"
    )
    print("-" * 50)

    for step in range(number_of_steps):
        # 在当前位置计算梯度。
        derivative_x, derivative_y = gradient_2d(
            x,
            y,
        )

        # 沿负梯度方向更新x和y。
        x -= learning_rate * derivative_x
        y -= learning_rate * derivative_y

        # 计算更新后的损失。
        loss = objective_2d(x, y)

        # 每5步打印一次，最后一步也打印。
        if step % 5 == 0 or step == number_of_steps - 1:
            print(
                f"{step:5d} "
                f"{x:12.8f} "
                f"{y:12.8f} "
                f"{loss:16.10f}"
            )

    distance_to_minimum = math.sqrt(
        (x - 3.0) ** 2
        + (y + 1.0) ** 2
    )

    print("\n最终结果：")
    print(f"  x = {x:.10f}")
    print(f"  y = {y:.10f}")
    print(
        f"  损失 = {objective_2d(x, y):.12f}"
    )
    print(
        "  到理论最小点的距离 = "
        f"{distance_to_minimum:.12f}"
    )

    # 50步后应该已经非常接近 (3,-1)。
    assert abs(x - 3.0) < 1e-4
    assert abs(y + 1.0) < 1e-4

    print("\n验证通过：梯度下降收敛到约 (3,-1)。")


# ============================================================
# 练习3：普通梯度下降与动量法
# ============================================================

def objective_1d(x):
    """
    非凸函数：

        f(x) = x^4 - 3x^2

    它有一个局部最大值和两个最小值。
    """

    return x**4 - 3.0 * x**2


def objective_1d_derivative(x):
    """
    f(x)=x^4-3x^2 的解析导数：

        f'(x) = 4x^3 - 6x
    """

    return 4.0 * x**3 - 6.0 * x


def gradient_descent_without_momentum(
    initial_x,
    learning_rate,
    number_of_steps,
    target,
    tolerance,
):
    """
    普通梯度下降。

    更新规则：

        x = x - learning_rate * gradient

    返回：
        最终位置；
        迭代历史；
        第一次到达目标附近时的步数。
    """

    x = initial_x
    history = []
    first_reached_step = None

    for step in range(number_of_steps):
        gradient = objective_1d_derivative(x)

        x -= learning_rate * gradient

        loss = objective_1d(x)

        history.append({
            "step": step,
            "x": x,
            "loss": loss,
            "gradient": gradient,
        })

        # 记录第一次进入目标容差范围的步数。
        if (
            first_reached_step is None
            and abs(x - target) < tolerance
        ):
            first_reached_step = step

    return x, history, first_reached_step


def gradient_descent_with_momentum(
    initial_x,
    learning_rate,
    beta,
    number_of_steps,
    target,
    tolerance,
):
    """
    带动量的梯度下降。

    velocity 表示速度，累积过去的梯度。

    更新规则：

        velocity =
            beta * previous_velocity + current_gradient

        x =
            x - learning_rate * velocity

    beta 通常位于0到1之间。

    beta越大：
        过去梯度的影响保留得越久；
        惯性越强；
        但也可能在最低点附近振荡。
    """

    x = initial_x

    # 初始速度设为0。
    velocity = 0.0

    history = []
    first_reached_step = None

    for step in range(number_of_steps):
        gradient = objective_1d_derivative(x)

        # 当前速度同时包含：
        # 1. 过去速度的 beta 倍；
        # 2. 当前梯度。
        velocity = (
            beta * velocity
            + gradient
        )

        # 使用速度而不是单独使用当前梯度更新参数。
        x -= learning_rate * velocity

        loss = objective_1d(x)

        history.append({
            "step": step,
            "x": x,
            "loss": loss,
            "gradient": gradient,
            "velocity": velocity,
        })

        if (
            first_reached_step is None
            and abs(x - target) < tolerance
        ):
            first_reached_step = step

    return x, history, first_reached_step


def exercise_3():
    """
    比较普通梯度下降与动量梯度下降。

    函数：

        f(x)=x^4-3x^2

    临界点由 f'(x)=0 得到：

        4x^3-6x=0
        2x(2x^2-3)=0

    所以：

        x=0
        x=±sqrt(3/2)

    x=0 是局部最大值。

    两个最小值为：

        x=±sqrt(3/2)
          ≈±1.224744871
    """

    print("\n" + "=" * 70)
    print("练习3：比较普通梯度下降与动量梯度下降")
    print("=" * 70)

    initial_x = 2.0

    # 根据实验选择稳定的学习率。
    learning_rate = 0.008

    # 动量衰减系数。
    beta = 0.8

    number_of_steps = 150

    # 从正数2开始，通常会收敛到正的最小点。
    target = math.sqrt(3.0 / 2.0)

    # 进入目标点附近0.001以内即认为“到达”。
    tolerance = 1e-3

    (
        normal_final_x,
        normal_history,
        normal_reached_step,
    ) = gradient_descent_without_momentum(
        initial_x=initial_x,
        learning_rate=learning_rate,
        number_of_steps=number_of_steps,
        target=target,
        tolerance=tolerance,
    )

    (
        momentum_final_x,
        momentum_history,
        momentum_reached_step,
    ) = gradient_descent_with_momentum(
        initial_x=initial_x,
        learning_rate=learning_rate,
        beta=beta,
        number_of_steps=number_of_steps,
        target=target,
        tolerance=tolerance,
    )

    print("\n函数：f(x)=x⁴-3x²")
    print(f"初始位置：x={initial_x}")
    print(f"正方向理论最小点：x={target:.10f}")
    print(f"学习率：{learning_rate}")
    print(f"动量 beta：{beta}")

    print("\n收敛过程对比：")
    print(
        f"{'step':>5} "
        f"{'普通GD x':>14} "
        f"{'普通GD loss':>16} "
        f"{'Momentum x':>14} "
        f"{'Momentum loss':>16}"
    )
    print("-" * 75)

    # 每10步打印一次对比。
    for step in range(0, number_of_steps, 10):
        normal_state = normal_history[step]
        momentum_state = momentum_history[step]

        print(
            f"{step:5d} "
            f"{normal_state['x']:14.8f} "
            f"{normal_state['loss']:16.10f} "
            f"{momentum_state['x']:14.8f} "
            f"{momentum_state['loss']:16.10f}"
        )

    print("\n最终结果：")

    print(
        "  普通梯度下降："
        f"x={normal_final_x:.10f}, "
        f"loss={objective_1d(normal_final_x):.12f}"
    )

    print(
        "  动量梯度下降："
        f"x={momentum_final_x:.10f}, "
        f"loss={objective_1d(momentum_final_x):.12f}"
    )

    print("\n首次进入目标点±0.001范围的步数：")
    print(
        "  普通梯度下降："
        f"{normal_reached_step}"
    )
    print(
        "  动量梯度下降："
        f"{momentum_reached_step}"
    )

    normal_error = abs(
        normal_final_x - target
    )

    momentum_error = abs(
        momentum_final_x - target
    )

    print("\n最终位置误差：")
    print(
        f"  普通梯度下降：{normal_error:.12f}"
    )
    print(
        f"  动量梯度下降：{momentum_error:.12f}"
    )

    # 两种方法最终都应该接近最小点。
    assert normal_error < 1e-3
    assert momentum_error < 1e-3

    # 使用当前参数时，动量法应更早进入目标区域。
    assert momentum_reached_step is not None
    assert normal_reached_step is not None
    assert momentum_reached_step < normal_reached_step

    print("\n验证通过：动量法更早进入最小点附近。")


def main():
    """
    程序入口，依次运行三个练习。
    """

    exercise_1()
    exercise_2()
    exercise_3()

    print("\n" + "=" * 70)
    print("三道微积分练习全部完成。")
    print("=" * 70)


if __name__ == "__main__":
    main()
