# Lightweight Autograd Engine

## Overview
A custom, lightweight Automatic Differentiation (Autograd) engine built entirely from scratch in pure Python and NumPy. This project implements a dynamic computation graph (DAG) to perform reverse-mode automatic differentiation, mirroring the core system architecture of modern deep learning frameworks like PyTorch.

Rather than relying on black-box libraries, this engine explicitly defines the forward and backward passes for mathematical operations and activation functions, proving a foundational understanding of the multivariate calculus and chain-rule propagation that powers neural network training.

## Features
* **Dynamic Computation Graph:** Nodes automatically build a directed acyclic graph as operations are performed.
* **Topological Sort Backpropagation:** Implements a robust post-order traversal algorithm to ensure accurate gradient accumulation across complex, multi-branch computational graphs.
* **Primitive Operations:** Supports matrix multiplication, addition, and element-wise operations with custom analytical derivatives.
* **Piecewise & Non-Linear Activations:** Includes custom implementations of Tanh, Softplus, and LeakyReLU (utilizing define-by-run masking for piecewise differentiation).

## Technical Stack
* **Language:** Python
* **Mathematics:** NumPy (for vectorized matrix operations and localized gradient computations)

## Verification
The engine has been verified against complex composite functions to ensure the accumulated gradients perfectly match expected analytical results. For example, testing the derivative of $f(x,y) = (x \times y) + \tanh(x)$ correctly yields the exact gradient calculation across all leaf nodes.