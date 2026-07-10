# NanoMLP

一个用 C++ 手搓的极简 MLP 项目，用来做 MNIST 手写数字识别。

目前仓库主线只保留两部分：

- `cpp/`：模型、矩阵运算、训练与测试代码
- `data/`：原始 MNIST 数据和合成数字测试数据

## 目录

```text
cpp/
data/
  raw/
  synthetic/
```

## 编译

在项目根目录执行：

```bash
g++ -O2 -std=c++17 cpp/main.cpp cpp/dense.cpp cpp/matrix.cpp -o NanoMLP.exe
```

## 运行

编译完成后直接运行：

```bash
./NanoMLP.exe
```

程序会读取 `data/raw/` 下的 MNIST 数据进行训练，并在 `data/synthetic/` 下的合成数字数据上测试。

## 说明

这个项目主要是为了从零理解：

- 全连接层
- ReLU
- softmax
- 交叉熵
- 反向传播

不依赖深度学习框架。
