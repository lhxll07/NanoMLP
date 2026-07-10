#ifndef DENSE_H
#define DENSE_H
#include "matrix.h"

class Dense{
    private:
    Matrix w;
    Matrix b;
    Matrix input;
    public:
    Dense(int in_dim, int out_dim): w(out_dim, in_dim), b(out_dim, 1), input(in_dim, 1) {
        w.randomize(-0.1, 0.1);
        b.fill(0);
    }
    Matrix forward(const Matrix& x);
    Matrix backward(const Matrix& dz, float lr);
    const Matrix& get_w() const;
    const Matrix& get_b() const;
};

class Relu{
    private:
    Matrix input;
    public:
    Relu() : input(1, 1) {}
    Matrix forward(const Matrix& a);
    Matrix backward(const Matrix& da);
};

#endif
