import os
import time

from datasets import load_dataset


def inspect_mrpc():
    """练习1：加载 GLUE/MRPC 并查看前5条数据。"""
    print("\n=== GLUE / MRPC ===")

    dataset = load_dataset("nyu-mll/glue", "mrpc")
    print(dataset)

    for index, example in enumerate(dataset["train"].select(range(5))):
        print(f"\n样本 {index + 1}")
        print(example)


def stream_c4():
    """练习2：在10秒内流式读取C4数据。"""
    print("\n=== C4 streaming ===")

    dataset = load_dataset(
        "allenai/c4",
        "en",
        split="train",
        streaming=True,
    )

    start = time.perf_counter()
    count = 0

    for example in dataset:
        count += 1

        if count <= 3:
            print(example["text"][:200].replace("\n", " "))

        if time.perf_counter() - start >= 10:
            break

    elapsed = time.perf_counter() - start
    print(f"在 {elapsed:.2f} 秒内处理了 {count} 条数据")


def compare_formats():
    """练习3：比较CSV和Parquet文件大小。"""
    print("\n=== CSV 和 Parquet 对比 ===")

    dataset = load_dataset("nyu-mll/glue", "mrpc", split="train")

    os.makedirs("data", exist_ok=True)

    csv_path = "data/mrpc_train.csv"
    parquet_path = "data/mrpc_train.parquet"

    dataset.to_csv(csv_path)
    dataset.to_parquet(parquet_path)

    csv_size = os.path.getsize(csv_path)
    parquet_size = os.path.getsize(parquet_path)

    print(f"CSV:     {csv_size / 1024:.2f} KB")
    print(f"Parquet: {parquet_size / 1024:.2f} KB")
    print(f"Parquet/CSV: {parquet_size / csv_size:.2%}")


def create_split():
    """练习4：创建可复现的70/15/15数据集划分。"""
    print("\n=== 70/15/15 split ===")

    dataset = load_dataset("nyu-mll/glue", "mrpc", split="train")

    first_split = dataset.train_test_split(
        test_size=0.30,
        seed=42,
    )

    second_split = first_split["test"].train_test_split(
        test_size=0.50,
        seed=42,
    )

    train_dataset = first_split["train"]
    validation_dataset = second_split["train"]
    test_dataset = second_split["test"]

    total = (
        len(train_dataset)
        + len(validation_dataset)
        + len(test_dataset)
    )

    print(
        f"训练集: {len(train_dataset)} "
        f"({len(train_dataset) / total:.1%})"
    )
    print(
        f"验证集: {len(validation_dataset)} "
        f"({len(validation_dataset) / total:.1%})"
    )
    print(
        f"测试集: {len(test_dataset)} "
        f"({len(test_dataset) / total:.1%})"
    )

    assert total == len(dataset)


if __name__ == "__main__":
    inspect_mrpc()
    stream_c4()
    compare_formats()
    create_split()

